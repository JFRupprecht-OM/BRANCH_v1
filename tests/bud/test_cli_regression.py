"""Fence around the BUD CLI after adding optional progress/cancel hooks.

``predict_logits_tiled`` and ``detect_buds`` gained ``progress`` and
``should_cancel``. Both default to ``None`` and must leave the numerical path and
the CLI's output contract untouched.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from branch.bud.checkpoints import load_bud_checkpoint, save_bud_checkpoint
from branch.bud.config import BudConfig, ModelConfig, PostprocessingConfig, TilingConfig
from branch.bud.contracts import SequenceMetadata
from branch.bud.inference import detect_buds
from branch.bud.models import build_model

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _tiny_config(threshold=0.5, min_area=1):
    config = BudConfig(
        model=ModelConfig(base_channels=4, depth=2, group_norm_groups=2),
        tiling=TilingConfig(tile_size=16, overlap=4, batch_size=2),
        postprocessing=PostprocessingConfig(probability_threshold=threshold, min_area_px=min_area),
    )
    config.augmentation.enabled = False
    return config


def _tiny_checkpoint(path: Path, config) -> Path:
    import torch

    torch.manual_seed(0)
    model = build_model(config.model)
    return save_bud_checkpoint(model, path, config, epoch=1, step=1)


def _frames(count=4, shape=(32, 32)) -> np.ndarray:
    frames = np.zeros((count,) + shape, dtype=np.uint8)
    frames[1:, 12:18, 14:20] = 255
    return frames


def _write_movie(path: Path, frames: np.ndarray) -> None:
    """Write a grayscale stack that tifffile reports as ambiguous ``QYX``.

    Without an explicit photometric, tifffile stores a 3- or 4-plane uint8 stack
    as RGB with separate component planes and then reports ``SYX`` -- which the
    loader rejects for a different, also correct, reason. The packaged movies are
    ``QYX``, so that is what these tests need to reproduce.
    """
    tifffile.imwrite(str(path), frames, photometric="minisblack")


def _run_cli(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "branch.bud", *arguments],
        capture_output=True, text=True, cwd=str(REPOSITORY_ROOT),
    )


class CliInferenceTests(unittest.TestCase):
    def test_cli_writes_four_files_and_matches_the_library_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _tiny_config()
            checkpoint = _tiny_checkpoint(root / "ckpt" / "model.pth", config)
            frames = _frames()
            movie = root / "movie.tif"
            _write_movie(movie, frames)
            output = root / "out"
            completed = _run_cli(
                "infer", str(movie), "--checkpoint", str(checkpoint),
                "--axes", "TYX", "--output-dir", str(output), "--sequence-id", "regression",
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            names = sorted(path.name for path in output.iterdir())
            self.assertEqual(names, ["event_labels.tif", "events.json",
                                     "probability.tif", "run_manifest.json"])
            written = tifffile.imread(str(output / "probability.tif"))
            self.assertEqual(written.dtype, np.dtype("float32"))
            self.assertEqual(written.shape, (frames.shape[0] - 1, 32, 32))

            predictor = load_bud_checkpoint(checkpoint, device="cpu")
            metadata = SequenceMetadata(
                sequence_id="regression", frame_indices=list(range(frames.shape[0]))
            )
            expected = detect_buds(frames, predictor=predictor, metadata=metadata, config=config)
            np.testing.assert_array_equal(written, expected.probability)
            labels = tifffile.imread(str(output / "event_labels.tif"))
            np.testing.assert_array_equal(labels, expected.event_labels)

    def test_hooks_do_not_change_the_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = _tiny_config()
            checkpoint = _tiny_checkpoint(Path(directory) / "ckpt" / "model.pth", config)
            predictor = load_bud_checkpoint(checkpoint, device="cpu")
            frames = _frames()
            metadata = SequenceMetadata(
                sequence_id="hooks", frame_indices=list(range(frames.shape[0]))
            )
            plain = detect_buds(frames, predictor=predictor, metadata=metadata, config=config)
            seen = []
            hooked = detect_buds(
                frames, predictor=predictor, metadata=metadata, config=config,
                progress=lambda done, total: seen.append(done), should_cancel=lambda: False,
            )
        np.testing.assert_array_equal(plain.probability, hooked.probability)
        np.testing.assert_array_equal(plain.event_labels, hooked.event_labels)
        self.assertEqual(len(plain.events), len(hooked.events))
        self.assertTrue(seen, "the progress hook should have been called")

    def test_manifest_still_records_plane_transitions_and_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _tiny_config()
            checkpoint = _tiny_checkpoint(root / "ckpt" / "model.pth", config)
            frames = _frames()
            movie = root / "movie.tif"
            _write_movie(movie, frames)
            output = root / "out"
            completed = _run_cli(
                "infer", str(movie), "--checkpoint", str(checkpoint),
                "--axes", "TYX", "--output-dir", str(output),
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "branch.bud.run/v1")
        self.assertIn("config_sha256", manifest)
        self.assertEqual(len(manifest["plane_transitions"]), frames.shape[0] - 1)
        self.assertEqual(manifest["plane_transitions"][0], {
            "plane": 0, "previous_frame": 0, "onset_frame": 1,
        })
        self.assertIn("outputs", manifest)

    def test_ambiguous_axes_are_still_rejected_without_an_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _tiny_config()
            checkpoint = _tiny_checkpoint(root / "ckpt" / "model.pth", config)
            movie = root / "movie.tif"
            _write_movie(movie, _frames())
            completed = _run_cli("infer", str(movie), "--checkpoint", str(checkpoint),
                                 "--output-dir", str(root / "out"))
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("ambiguous", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)

    def test_explicit_tyx_bypasses_the_cli_axes_guard_but_not_the_plugin(self) -> None:
        """Documents the bare string comparison in ``load_tiff_sequence``.

        A naive 4-plane uint8 write becomes RGB with separate component planes,
        which tifffile then reports as ``SYX``. Passing ``--axes TYX`` makes the
        loader's check ``declared != "TYX" or ndim != 3`` false, so the sample
        stack sails straight through and inference *succeeds* on colour planes
        treated as time.

        This is existing CLI behaviour and is not changed here. It is the reason
        the plugin validates the array itself with ``validate_bud_input`` instead
        of trusting the declared axes string.
        """
        from branch_napari._core import validate_bud_input

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _tiny_config()
            checkpoint = _tiny_checkpoint(root / "ckpt" / "model.pth", config)
            movie = root / "movie.tif"
            tifffile.imwrite(str(movie), _frames())  # no photometric: becomes SYX
            with tifffile.TiffFile(str(movie)) as handle:
                axes = str(handle.series[0].axes).upper()
                shape = tuple(int(value) for value in handle.series[0].shape)
            self.assertEqual(axes, "SYX")
            completed = _run_cli("infer", str(movie), "--checkpoint", str(checkpoint),
                                 "--axes", "TYX", "--output-dir", str(root / "out"))

        self.assertEqual(completed.returncode, 0,
                         "the CLI's axes check is a bare string comparison and does not reject this")
        verdict = validate_bud_input(shape, axes)
        self.assertFalse(verdict.accepted, "the plugin must reject what the CLI accepts here")
        self.assertIn("colour", verdict.reason)

    def test_missing_threshold_config_still_fails_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _tiny_config()
            checkpoint = _tiny_checkpoint(root / "ckpt" / "model.pth", config)
            movie = root / "movie.tif"
            _write_movie(movie, _frames())
            override = root / "no_threshold.json"
            payload = config.to_dict()
            payload["postprocessing"]["probability_threshold"] = None
            override.write_text(json.dumps(payload), encoding="utf-8")
            completed = _run_cli(
                "infer", str(movie), "--checkpoint", str(checkpoint), "--axes", "TYX",
                "--config", str(override), "--output-dir", str(root / "out"),
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("probability_threshold", completed.stderr)


if __name__ == "__main__":
    unittest.main()
