"""Fence around the SEG CLI after promoting ``_inference_tensor`` and adding a cancel hook.

The plugin work moved SEG's axis coercion out of ``cli.py`` into
``branch.seg.data.inference_tensor`` and added an optional ``should_cancel`` to
``predict_tiled``. Both were meant to be behaviour-neutral. A "pure move" can
still change imports, error text, or shape handling, so this exercises the real
entry point and compares filenames, arrays, dtypes, and failure text.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile
import torch

from branch.seg.checkpoints import save_checkpoint
from branch.seg.data import inference_tensor, preprocess_pair
from branch.seg.inference import predict_tiled
from branch.seg.models import UNet

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _tiny_checkpoint(directory: Path) -> Path:
    torch.manual_seed(0)
    model = UNet(1, 1, True)
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(model, optimizer, directory, 1, [0.5], "unet")
    return directory / "states_dicts.pth"


def _run_cli(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "branch.seg", *arguments],
        capture_output=True, text=True, cwd=str(REPOSITORY_ROOT),
    )


class InferenceTensorTests(unittest.TestCase):
    """The promoted helper must behave exactly like the private original."""

    def test_two_dimensional_input_becomes_one_frame(self) -> None:
        array = (np.random.RandomState(0).rand(16, 12) * 255).astype(np.uint8)
        tensor = inference_tensor(array)
        self.assertEqual(tuple(tensor.shape), (1, 1, 16, 12))
        expected, _ = preprocess_pair(array)
        np.testing.assert_array_equal(tensor.numpy()[0], expected)

    def test_time_stack_normalizes_each_frame_independently(self) -> None:
        array = np.zeros((3, 8, 8), dtype=np.uint8)
        array[0] = 10
        array[1] = 200
        array[2] = 255
        tensor = inference_tensor(array).numpy()
        self.assertEqual(tensor.shape, (3, 1, 8, 8))
        for index in range(3):
            self.assertAlmostEqual(float(tensor[index].max()), 1.0, places=5,
                                   msg="each frame is scaled by its own maximum")

    def test_trailing_three_is_one_colour_image(self) -> None:
        array = (np.random.RandomState(1).rand(8, 8, 3) * 255).astype(np.uint8)
        self.assertEqual(tuple(inference_tensor(array).shape), (1, 3, 8, 8))

    def test_four_dimensional_input_raises_the_documented_message(self) -> None:
        with self.assertRaises(ValueError) as caught:
            inference_tensor(np.zeros((2, 2, 8, 8), dtype=np.uint8))
        self.assertIn("Inference TIFF must be H,W; T,H,W; or H,W,C", str(caught.exception))

    def test_private_alias_is_gone_from_the_cli(self) -> None:
        text = (REPOSITORY_ROOT / "src" / "branch" / "seg" / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn("_inference_tensor", text)
        self.assertIn("input_array = read_tiff(input_path)", text)
        self.assertIn("inference_tensor(input_array)", text)


class CliInferenceTests(unittest.TestCase):
    def test_cli_writes_the_expected_files_and_matches_the_library_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = _tiny_checkpoint(root / "model")
            array = (np.random.RandomState(2).rand(3, 48, 40) * 255).astype(np.uint8)
            movie = root / "movie.tif"
            tifffile.imwrite(str(movie), array, photometric="minisblack")
            output = root / "out"
            completed = _run_cli(
                "infer", str(movie), "--checkpoint", str(checkpoint),
                "--output-dir", str(output), "--patch-size", "32", "--margin", "8",
                "--batch-size", "2", "--threshold", "0.3", "--skeletonize",
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            names = sorted(path.name for path in output.iterdir())
            self.assertEqual(names, ["binary_mask.tif", "probability.tif", "skeleton.tif"])
            written = tifffile.imread(str(output / "probability.tif"))
            self.assertEqual(written.dtype, np.dtype("float32"))
            self.assertEqual(written.shape, (3, 48, 40))

            torch.manual_seed(0)
            model = UNet(1, 1, True)
            from branch.seg.checkpoints import load_checkpoint

            model, _, _, _, _ = load_checkpoint(checkpoint)
            expected = predict_tiled(
                model, inference_tensor(array), patch_size=(32, 32), margin=(8, 8),
                coefficient=(5.0, 5.0), batch_size=2,
            )[0].numpy()
            expected = expected[:, 0] if expected.shape[1] == 1 else expected
            np.testing.assert_array_equal(written, expected.astype(np.float32))

            binary = tifffile.imread(str(output / "binary_mask.tif"))
            self.assertEqual(binary.dtype, np.dtype("uint8"))
            np.testing.assert_array_equal(binary, (expected > 0.3).astype(np.uint8))

    def test_cli_still_rejects_both_checkpoint_and_model(self) -> None:
        completed = _run_cli("infer", "movie.tif", "--checkpoint", "a", "--model", "b")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("exactly one of --checkpoint or --model", completed.stderr)

    def test_cli_still_requires_a_threshold_for_skeletonize(self) -> None:
        completed = _run_cli("infer", "movie.tif", "--checkpoint", "a", "--skeletonize")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("--skeletonize requires an explicit --threshold", completed.stderr)

    def test_cli_reports_a_missing_input_without_a_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = _tiny_checkpoint(Path(directory) / "model")
            completed = _run_cli("infer", str(Path(directory) / "absent.tif"),
                                 "--checkpoint", str(checkpoint))
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Inference input was not found", completed.stderr)
        self.assertNotIn("Traceback", completed.stderr)


if __name__ == "__main__":
    unittest.main()
