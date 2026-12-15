"""Worker contracts: numerical equivalence, real cancellation, failure-safe saving.

These run without napari or Qt on purpose. The cancellation test drives the
library's own ``should_cancel`` hook rather than a stub, because a stub test can
pass while the real inference path has no cancellation point at all -- which is
exactly what was wrong with the design this replaced.
"""

from __future__ import annotations

import json
import inspect
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from branch.bud.config import BudConfig, ModelConfig, PostprocessingConfig, TilingConfig
from branch.bud.contracts import SequenceMetadata
from branch.bud.inference import BudInferenceCancelled, detect_buds, predict_logits_tiled, tile_unit_count
from branch.seg.inference import SegInferenceCancelled, predict_tiled
from branch_napari._core import ProgressRecord, sha256_file
from branch_napari._worker import (
    CancellationToken,
    StagedOutput,
    age_inference_steps,
    bud_inference_steps,
    load_bud_artifact_for_plugin,
    load_age_artifact_for_plugin,
    load_age_checkpoint_for_plugin,
    load_seg_artifact_for_plugin,
    load_seg_model_bundle_for_plugin,
    save_seg_run,
    seg_artifact_inference_steps,
    seg_inference_steps,
    seg_track_inference_steps,
    SegRunResult,
    SegTrackStageError,
    validate_seg_output_contract,
)


def _bud_config(tile=16, overlap=4, batch=2, threshold=0.5, min_area=1):
    config = BudConfig(
        model=ModelConfig(base_channels=4, depth=2, group_norm_groups=2),
        tiling=TilingConfig(tile_size=tile, overlap=overlap, batch_size=batch),
        postprocessing=PostprocessingConfig(probability_threshold=threshold, min_area_px=min_area),
    )
    config.augmentation.enabled = False
    return config


class _DifferenceModel(torch.nn.Module):
    """Deterministic stand-in for a trained BUD network."""

    def forward(self, inputs):
        return (inputs[:, 1:2] - inputs[:, 0:1]) * 20.0 - 5.0


def _bud_predictor(config):
    from branch.bud.checkpoints import BudPredictor

    return BudPredictor(_DifferenceModel(), "cpu", config, checkpoint_metadata={"schema_version": "test"})


def _bud_frames(count=4, shape=(32, 32)):
    frames = np.zeros((count,) + shape, dtype=np.uint8)
    frames[1:, 12:18, 14:20] = 255
    return frames


def _drain(generator):
    """Exhaust a generator and return its ``StopIteration`` value plus its yields."""
    records = []
    while True:
        try:
            records.append(next(generator))
        except StopIteration as stop:
            return stop.value, records


class ModelInstallRouteTests(unittest.TestCase):
    """A missing model is installed from the models ZIP of the Zenodo record.

    The docks print this route; it must name the published file exactly, on
    HTTPS at zenodo.org, the same file the install command reads, and the same
    file the Zenodo handoff and the README cite.
    """

    def test_the_route_names_one_published_zip_on_zenodo(self) -> None:
        from urllib.parse import urlsplit

        from branch_napari import _worker as worker

        name = worker.MODEL_SNAPSHOT_FILENAME
        self.assertRegex(name, r"^zenodo_branch_models_\d{8}_[0-9a-f]{8}\.zip$")
        url = urlsplit(worker.MODEL_SNAPSHOT_URL)
        self.assertEqual(url.scheme, "https")
        self.assertEqual(url.hostname, "zenodo.org")
        self.assertEqual(url.path, f"/records/23762033/files/{name}")
        self.assertEqual(url.query, "download=1")
        # The docks send people to their own button, not to a terminal; the one
        # command they still name is the route for a session without the plugin.
        self.assertEqual(worker.MODEL_INSTALL_COMMAND, "python -m branch.models download-snapshot")
        self.assertEqual(urlsplit(worker.MODEL_RECORD_URL).path, "/records/23762033")
        for text in (worker.MODEL_INSTALL_INSTRUCTION, worker.MODEL_INSTALL_INSTRUCTION_HTML,
                     worker.MODEL_INSTALL_STEPS):
            with self.subTest(text=text[:40]):
                self.assertIn(worker.GET_MODELS_BUTTON_TEXT, text)
                self.assertNotIn("branch.models fetch", text)
                self.assertNotIn("curl", text)
        self.assertIn(worker.MODEL_RECORD_URL, worker.MODEL_INSTALL_INSTRUCTION_HTML)
        self.assertIn(worker.MODEL_INSTALL_COMMAND, worker.MODEL_INSTALL_STEPS)

    def test_the_archive_is_the_one_the_downloader_pins(self) -> None:
        from branch.locations import MODEL_SNAPSHOT
        from branch_napari import _worker as worker

        self.assertEqual(worker.MODEL_SNAPSHOT_FILENAME, MODEL_SNAPSHOT.filename)
        self.assertEqual(worker.MODEL_SNAPSHOT_URL, MODEL_SNAPSHOT.url)
        self.assertEqual(worker.MODEL_RECORD_URL, MODEL_SNAPSHOT.record_url)

    def test_importing_the_worker_layer_does_not_import_pytorch(self) -> None:
        import subprocess
        import sys

        code = "import sys, branch_napari._worker; print('torch' in sys.modules, 'branch.models' in sys.modules)"
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "False False")

    def test_the_readme_names_the_same_archive(self) -> None:
        from branch_napari import _worker as worker

        root = Path(__file__).resolve().parents[2]
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn(worker.MODEL_SNAPSHOT_FILENAME, readme)

    def test_the_zip_is_the_one_the_zenodo_handoff_records(self) -> None:
        from branch_napari import _worker as worker

        handoff = Path(__file__).resolve().parents[2] / "docs" / "BRANCH_ZENODO_HANDOFF.md"
        if not handoff.is_file():
            self.skipTest("the Zenodo handoff is not part of this checkout")
        self.assertIn(f"`{worker.MODEL_SNAPSHOT_FILENAME}`", handoff.read_text(encoding="utf-8"))


class TileUnitCountTests(unittest.TestCase):
    def test_one_forward_per_batch_not_per_tile(self) -> None:
        """Overstating this by batch_size**2 would make a progress bar crawl and stall."""
        tiling = TilingConfig(tile_size=256, overlap=64, batch_size=16)
        self.assertEqual(tile_unit_count(10, 1464, 956, tiling), 30)

    def test_single_tile_image_is_one_unit_per_pair(self) -> None:
        tiling = TilingConfig(tile_size=256, overlap=64, batch_size=16)
        self.assertEqual(tile_unit_count(3, 256, 256, tiling), 3)

    def test_count_matches_the_callbacks_actually_emitted(self) -> None:
        config = _bud_config()
        pairs = np.random.RandomState(0).rand(3, 2, 32, 32).astype(np.float32)
        expected = tile_unit_count(3, 32, 32, config.tiling)
        seen = []
        predict_logits_tiled(
            _DifferenceModel(), pairs, config.tiling, "cpu",
            progress=lambda done, total: seen.append((done, total)),
        )
        self.assertEqual(len(seen), expected)
        self.assertEqual(seen[-1], (expected, expected))


class HooksAreInertTests(unittest.TestCase):
    def test_bud_progress_hook_does_not_change_output(self) -> None:
        config = _bud_config()
        pairs = np.random.RandomState(1).rand(2, 2, 32, 32).astype(np.float32)
        plain = predict_logits_tiled(_DifferenceModel(), pairs, config.tiling, "cpu")
        hooked = predict_logits_tiled(
            _DifferenceModel(), pairs, config.tiling, "cpu",
            progress=lambda *_: None, should_cancel=lambda: False,
        )
        np.testing.assert_array_equal(plain, hooked)

    def test_seg_cancel_hook_does_not_change_output(self) -> None:
        from branch.seg.models import UNet

        torch.manual_seed(0)
        model = UNet(1, 1, True)
        tensor = torch.rand((2, 1, 64, 64), dtype=torch.float32)
        plain = predict_tiled(model, tensor, patch_size=(32, 32), margin=(8, 8), batch_size=2)[0]
        hooked = predict_tiled(model, tensor, patch_size=(32, 32), margin=(8, 8), batch_size=2,
                               should_cancel=lambda: False)[0]
        self.assertTrue(torch.equal(plain, hooked))


class CancellationTests(unittest.TestCase):
    def test_bud_cancellation_raises_and_returns_nothing(self) -> None:
        config = _bud_config()
        pairs = np.random.RandomState(2).rand(4, 2, 32, 32).astype(np.float32)
        calls = {"n": 0}

        def should_cancel() -> bool:
            calls["n"] += 1
            return calls["n"] > 2

        with self.assertRaises(BudInferenceCancelled):
            predict_logits_tiled(
                _DifferenceModel(), pairs, config.tiling, "cpu", should_cancel=should_cancel
            )

    def test_bud_cancellation_propagates_through_detect_buds(self) -> None:
        config = _bud_config()
        frames = _bud_frames()
        metadata = SequenceMetadata(sequence_id="cancel", frame_indices=list(range(frames.shape[0])))
        with self.assertRaises(BudInferenceCancelled):
            detect_buds(
                frames, predictor=_bud_predictor(config), metadata=metadata, config=config,
                should_cancel=lambda: True,
            )

    def test_bud_worker_generator_surfaces_cancellation(self) -> None:
        config = _bud_config()
        frames = _bud_frames()
        metadata = SequenceMetadata(sequence_id="cancel", frame_indices=list(range(frames.shape[0])))
        token = CancellationToken()
        token.cancel()
        generator = bud_inference_steps(
            frames=frames, predictor=_bud_predictor(config), metadata=metadata,
            config=config, token=token,
        )
        with self.assertRaises(BudInferenceCancelled):
            _drain(generator)

    def test_seg_cancellation_raises_and_restores_training_mode(self) -> None:
        from branch.seg.models import UNet

        torch.manual_seed(0)
        model = UNet(1, 1, True)
        model.train()
        tensor = torch.rand((1, 1, 64, 64), dtype=torch.float32)
        with self.assertRaises(SegInferenceCancelled):
            predict_tiled(model, tensor, patch_size=(32, 32), margin=(8, 8), batch_size=1,
                          should_cancel=lambda: True)
        self.assertTrue(model.training, "cancellation must not leave the model in eval mode")

    def test_cancellation_token_is_callable_and_resettable(self) -> None:
        token = CancellationToken()
        self.assertFalse(token())
        token.cancel()
        self.assertTrue(token())
        self.assertTrue(token.cancelled)
        token.reset()
        self.assertFalse(token())


class SegEquivalenceTests(unittest.TestCase):
    def test_per_frame_loop_is_bit_identical_to_one_bulk_call(self) -> None:
        """The claim the whole SEG progress design rests on."""
        from branch.seg.data import inference_tensor
        from branch.seg.models import UNet

        torch.manual_seed(0)
        model = UNet(1, 1, True)
        array = (np.random.RandomState(3).rand(4, 48, 40) * 255).astype(np.uint8)
        tensor = inference_tensor(array)
        bulk = predict_tiled(model, tensor, patch_size=(32, 32), margin=(8, 8), batch_size=3)[0]
        generator = seg_inference_steps(
            array=array, model=model, patch_size=(32, 32), margin=(8, 8), batch_size=3,
        )
        result, records = _drain(generator)
        expected = bulk[:, 0].numpy() if bulk.shape[1] == 1 else bulk.numpy()
        np.testing.assert_array_equal(result.probability, expected)
        self.assertEqual(len(records), 4)
        self.assertEqual([record.completed for record in records], [1, 2, 3, 4])
        self.assertTrue(all(record.total == 4 for record in records))

    def test_threshold_and_skeleton_are_produced_when_requested(self) -> None:
        from branch.seg.models import UNet

        torch.manual_seed(0)
        model = UNet(1, 1, True)
        array = (np.random.RandomState(4).rand(2, 48, 40) * 255).astype(np.uint8)
        result, _ = _drain(seg_inference_steps(
            array=array, model=model, patch_size=(32, 32), margin=(8, 8), batch_size=2,
            threshold=0.3, skeletonize=True,
        ))
        self.assertIsNotNone(result.binary)
        self.assertIsNotNone(result.skeleton)
        self.assertEqual(result.binary.shape, result.probability.shape)

    def test_no_threshold_means_no_mask(self) -> None:
        from branch.seg.models import UNet

        torch.manual_seed(0)
        model = UNet(1, 1, True)
        array = (np.random.RandomState(5).rand(2, 48, 40) * 255).astype(np.uint8)
        result, _ = _drain(seg_inference_steps(
            array=array, model=model, patch_size=(32, 32), margin=(8, 8), batch_size=2,
        ))
        self.assertIsNone(result.binary)
        self.assertIsNone(result.skeleton)


class SegArtifactWorkerTests(unittest.TestCase):
    class _PointModel(torch.nn.Module):
        def forward(self, inputs):
            return [inputs[:, :1]]

    def _predictor(self):
        return SimpleNamespace(
            model=self._PointModel(),
            device="cpu",
            manifest={
                "artifact_id": "mep_20260727_seg_skeleton_resnet50_v1"
            },
        )

    def _soma_predictor(self):
        return SimpleNamespace(
            model=self._PointModel(),
            device="cpu",
            manifest={
                "artifact_id": "mep_20260727_seg_soma_2025_resnet50_v1"
            },
        )

    def test_portable_worker_divides_by_255_without_sample_maximum(self) -> None:
        array = np.array(
            [
                [[0, 64], [128, 32]],
                [[16, 32], [64, 128]],
            ],
            dtype=np.uint8,
        )
        result, records = _drain(
            seg_artifact_inference_steps(
                array=array,
                predictor=self._predictor(),
                device="cpu",
                threshold=0.3,
                skeletonize=False,
            )
        )
        np.testing.assert_array_equal(
            result.probability,
            (array / 255.0).astype(np.float32),
        )
        self.assertAlmostEqual(float(result.probability.max()), 128 / 255.0)
        self.assertNotEqual(float(result.probability.max()), 1.0)
        self.assertEqual([record.completed for record in records], [1, 2])
        self.assertIsNotNone(result.binary)

    def test_portable_worker_honors_cancellation_before_inference(self) -> None:
        token = CancellationToken()
        token.cancel()
        generator = seg_artifact_inference_steps(
            array=np.zeros((1, 2, 2), dtype=np.uint8),
            predictor=self._predictor(),
            token=token,
        )
        with self.assertRaises(SegInferenceCancelled):
            _drain(generator)

    def test_portable_worker_returns_aligned_membrane_and_soma_results(self) -> None:
        array = np.stack(
            (
                np.full((32, 40), 17, dtype=np.uint8),
                np.full((32, 40), 73, dtype=np.uint8),
            )
        )
        result, records = _drain(
            seg_artifact_inference_steps(
                array=array,
                predictor=self._predictor(),
                soma_predictor=self._soma_predictor(),
                device="cpu",
                threshold=0.3,
                skeletonize=False,
            )
        )
        self.assertEqual(result.probability.shape, array.shape)
        self.assertEqual(result.soma_probability.shape, array.shape)
        self.assertEqual(result.soma_mask.shape, array.shape)
        np.testing.assert_array_equal(
            result.soma_probability,
            np.ones_like(result.soma_probability),
        )
        np.testing.assert_array_equal(
            result.soma_mask,
            np.ones_like(result.soma_mask),
        )
        self.assertEqual([record.completed for record in records], [1, 2])
        self.assertTrue(all("membrane and soma" in record.message for record in records))

    def test_partial_soma_run_recovers_exact_prior_mask_state_lazily(self) -> None:
        selected = np.full((2, 8, 8), 1, dtype=np.uint8)
        history = np.full((1, 8, 8), 9, dtype=np.uint8)

        def soma_probability(image, *, predictor):
            del predictor
            values = np.asarray(image)
            fill = 1.0 if int(values.max()) == 9 else 0.0
            return np.full((1, 1, 8, 8), fill, dtype=np.float32)

        with patch(
            "branch.seg.portable.predict_historical_soma_probabilities",
            side_effect=soma_probability,
        ) as soma_inference:
            result, records = _drain(
                seg_artifact_inference_steps(
                    array=selected,
                    predictor=self._predictor(),
                    soma_predictor=self._soma_predictor(),
                    soma_history=history,
                    frame_offset=1,
                    device="cpu",
                    threshold=0.3,
                    skeletonize=False,
                )
            )
        np.testing.assert_array_equal(
            result.soma_probability,
            np.zeros((2, 8, 8), dtype=np.float32),
        )
        np.testing.assert_array_equal(
            result.soma_mask,
            np.ones((2, 8, 8), dtype=bool),
        )
        self.assertEqual(soma_inference.call_count, 3)
        self.assertEqual([record.completed for record in records], [1, 2, 2])
        self.assertIn("Recovering historical soma state", records[-1].message)

        with self.assertRaisesRegex(ValueError, "preceding membrane frames"):
            _drain(
                seg_artifact_inference_steps(
                    array=selected,
                    predictor=self._predictor(),
                    soma_predictor=self._soma_predictor(),
                    frame_offset=1,
                    skeletonize=False,
                )
            )

    def test_plugin_bundle_loader_uses_both_canonical_aliases(self) -> None:
        membrane = object()
        soma = object()
        with patch(
            "branch_napari._worker.load_seg_artifact_for_plugin",
            side_effect=(membrane, soma),
        ) as loader:
            loaded = load_seg_model_bundle_for_plugin(device="cpu")
        self.assertIs(loaded.membrane, membrane)
        self.assertIs(loaded.soma, soma)
        self.assertEqual(
            [call.args[0] for call in loader.call_args_list],
            ["seg-default", "seg-soma-default"],
        )

    def test_plugin_loader_resolves_only_the_shared_canonical_interfaces(self) -> None:
        entry = SimpleNamespace(
            artifact_id="mep_20260727_seg_skeleton_resnet50_v1",
            artifact_version="1.0.0",
            sha256="a" * 64,
            manifest_sha256="b" * 64,
            production_alias="seg-default",
            role="skeleton_segmentation",
        )
        record = {
            "canonical": {"decision": "promote_with_documented_provenance_outliers"},
            "inference_contract": {
                "preprocessing_profile": "legacy_divide_255_v1",
                "normalization_divisor": 255,
                "sample_max_normalization": False,
                "threshold": 0.3,
            },
            "functional_gate": {
                "case_count": 34,
                "passing_case_count": 34,
                "provenance_outliers": {"count": 19},
            },
            "historical_float_parity": {"achieved": False},
            "publication": {"remote_publication": "owner_blocked"},
        }
        promotion = SimpleNamespace(entry=entry, record=record, sha256="c" * 64)
        predictor = self._predictor()
        predictor.artifact_path = Path("cache/model.safetensors")
        predictor.artifact_sha256 = entry.sha256
        predictor.manifest_sha256 = entry.manifest_sha256
        with patch(
            "branch.models.load_promotion_record", return_value=promotion
        ) as promotion_loader, patch(
            "branch.seg.load_seg_artifact", return_value=predictor
        ) as artifact_loader:
            loaded = load_seg_artifact_for_plugin("seg-default", device="cpu")
        promotion_loader.assert_called_once_with("seg-default", registry_path=None)
        artifact_loader.assert_called_once_with(
            "seg-default",
            device="cpu",
            registry_path=None,
            model_root=None,
        )
        self.assertEqual(loaded.path, predictor.artifact_path)
        self.assertEqual(loaded.metadata["preprocessing_profile"], "legacy_divide_255_v1")
        self.assertFalse(loaded.metadata["historical_float_parity"])

    def test_seg_save_records_portable_identity_and_divide_255_contract(self) -> None:
        import tifffile

        result = SimpleNamespace(
            probability=np.full((1, 2, 2), 0.5, dtype=np.float32),
            binary=np.ones((1, 2, 2), dtype=bool),
            skeleton=None,
            input_shape=(1, 2, 2),
        )
        metadata = {
            "artifact_id": "mep_20260727_seg_skeleton_resnet50_v1",
            "artifact_version": "1.0.0",
            "artifact_sha256": "a" * 64,
            "manifest_sha256": "b" * 64,
            "production_alias": "seg-default",
            "release_record_sha256": "c" * 64,
            "promotion_decision": "promote_with_documented_provenance_outliers",
            "historical_float_parity": False,
            "preprocessing_profile": "legacy_divide_255_v1",
            "normalization_divisor": 255,
            "sample_max_normalization": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            artifact = root / "model.safetensors"
            tifffile.imwrite(movie, np.zeros((1, 2, 2), dtype=np.uint8))
            artifact.write_bytes(b"synthetic portable artifact")
            metadata["artifact_sha256"] = sha256_file(artifact)
            published = save_seg_run(
                result=result,
                output_directory=root / "movie" / "run",
                input_path=movie,
                checkpoint_path=artifact,
                checkpoint_metadata=metadata,
                device="cpu",
                patch_size=(256, 256),
                margin=(40, 40),
                coefficient=(5.0, 5.0),
                batch_size=5,
                threshold=0.3,
                skeletonize=False,
            )
            manifest = json.loads(
                (published / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue((published / "binary_mask.tif").is_file())
        self.assertEqual(manifest["portable_artifact"]["production_alias"], "seg-default")
        self.assertEqual(manifest["preprocessing"]["normalization"], "divide_by_255")
        self.assertEqual(manifest["preprocessing"]["divisor"], 255)
        self.assertFalse(manifest["preprocessing"]["sample_maximum"])

    def test_seg_save_retains_raw_and_postprocessed_soma_with_second_artifact_identity(self) -> None:
        import tifffile

        result = SimpleNamespace(
            probability=np.full((2, 4, 4), 0.5, dtype=np.float32),
            binary=np.ones((2, 4, 4), dtype=bool),
            skeleton=None,
            soma_probability=np.full((2, 4, 4), 0.75, dtype=np.float32),
            soma_mask=np.ones((2, 4, 4), dtype=bool),
            input_shape=(2, 4, 4),
        )
        membrane_metadata = {
            "artifact_id": "mep_20260727_seg_skeleton_resnet50_v1",
            "artifact_version": "1.0.0",
            "artifact_sha256": "",
            "manifest_sha256": "b" * 64,
            "production_alias": "seg-default",
            "release_record_sha256": "c" * 64,
            "promotion_decision": "promote_with_documented_provenance_outliers",
            "historical_float_parity": False,
            "preprocessing_profile": "legacy_divide_255_v1",
            "normalization_divisor": 255,
            "sample_max_normalization": False,
        }
        soma_metadata = {
            "artifact_id": "mep_20260727_seg_soma_2025_resnet50_v1",
            "artifact_version": "1.0.0",
            "artifact_sha256": "",
            "manifest_sha256": "d" * 64,
            "production_alias": "seg-soma-default",
            "release_record_sha256": "e" * 64,
            "promotion_decision": "promote_2025_soma_as_canonical",
            "role": "soma_segmentation",
            "preprocessing_profile": "legacy_per_frame_sample_max_v1",
            "sample_max_normalization": True,
            "rescale_factor": 0.33,
            "threshold": 0.25,
            "postprocessing_rule": "remove_small_objects_min_size_largest_area_minus_1",
            "postprocessing_comparison": "greater_than_or_equal",
            "postprocessing_connectivity": 2,
            "empty_later_frame": "reuse_previous_postprocessed_soma_mask",
            "empty_first_frame": "error_historical_behavior_undefined",
            "raw_probability_preserved": True,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            membrane_artifact = root / "membrane.safetensors"
            soma_artifact = root / "soma.safetensors"
            tifffile.imwrite(movie, np.ones((2, 4, 4), dtype=np.uint8))
            membrane_artifact.write_bytes(b"synthetic membrane artifact")
            soma_artifact.write_bytes(b"synthetic soma artifact")
            membrane_metadata["artifact_sha256"] = sha256_file(membrane_artifact)
            soma_metadata["artifact_sha256"] = sha256_file(soma_artifact)
            published = save_seg_run(
                result=result,
                output_directory=root / "run",
                input_path=movie,
                checkpoint_path=membrane_artifact,
                checkpoint_metadata=membrane_metadata,
                soma_checkpoint_path=soma_artifact,
                soma_checkpoint_metadata=soma_metadata,
                device="cpu",
                patch_size=(256, 256),
                margin=(40, 40),
                coefficient=(5.0, 5.0),
                batch_size=5,
                threshold=0.3,
                skeletonize=False,
            )
            manifest = json.loads(
                (published / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue((published / "soma_probability.tif").is_file())
            self.assertTrue((published / "soma_mask.tif").is_file())
        self.assertEqual(manifest["schema_version"], "branch_napari.seg.run/v2")
        self.assertEqual(
            manifest["soma_model"]["portable_artifact"]["production_alias"],
            "seg-soma-default",
        )
        self.assertEqual(
            manifest["soma_model"]["preprocessing"]["normalization"],
            "per_frame_sample_maximum",
        )
        self.assertEqual(
            manifest["soma_model"]["postprocessing"]["threshold"],
            0.25,
        )
        self.assertIn("soma_probability", manifest["outputs"])
        self.assertIn("soma_mask", manifest["outputs"])


class SegTrackWorkerTests(unittest.TestCase):
    def _seg_result(self, shape=(3, 8, 8), run_id=1):
        skeleton = np.zeros(shape, dtype=bool)
        skeleton[:, 2:6, 4] = True
        soma = np.zeros(shape, dtype=bool)
        soma[:, 2, 4] = True
        return SegRunResult(
            probability=np.full(shape, 0.8, dtype=np.float32),
            binary=skeleton.copy(),
            skeleton=skeleton,
            input_shape=shape,
            run_id=run_id,
            soma_probability=soma.astype(np.float32),
            soma_mask=soma,
        )

    @staticmethod
    def _fake_seg(result):
        def run(**kwargs):
            del kwargs
            yield ProgressRecord(1, result.input_shape[0], "membrane and soma")
            return result
        return run

    @staticmethod
    def _fake_track(labels, *, metadata, progress, should_cancel):
        del labels, should_cancel
        progress({"stage": "graphs", "completed": 3, "total": 3})
        progress({"stage": "trajectories", "completed": 1, "total": 1})
        tables = {
            "tip": np.array([[1.0, float(metadata.frame_indices[0]), 2.0, 4.0]]),
            "basis": np.array([[2.0, float(metadata.frame_indices[0]), 3.0, 4.0]]),
        }
        return SimpleNamespace(run={}, track_table=lambda kind: tables[kind])

    def test_success_runs_seg_then_public_track_with_absolute_frame_range(self) -> None:
        result = self._seg_result()
        semantic = np.ones(result.input_shape, dtype=np.uint8)
        with patch(
            "branch_napari._worker.seg_artifact_inference_steps",
            side_effect=self._fake_seg(result),
        ), patch(
            "branch.track.semantic_skeleton",
            return_value=semantic,
        ) as adapter, patch(
            "branch.track.track_sequence",
            side_effect=self._fake_track,
        ) as track:
            combined, events = _drain(seg_track_inference_steps(
                array=np.zeros(result.input_shape, dtype=np.uint8),
                predictor=object(),
                soma_predictor=object(),
                sequence_id="movie",
                source_uri="movie.tif",
                frame_offset=5,
                frames_available=12,
                run_id=9,
            ))
        adapter.assert_called_once()
        np.testing.assert_array_equal(adapter.call_args.args[0], result.skeleton)
        np.testing.assert_array_equal(adapter.call_args.kwargs["soma"], result.soma_mask)
        self.assertEqual(track.call_args.kwargs["metadata"].frame_indices, [5, 6, 7])
        self.assertEqual(combined.track_result.run["frame_range"], [5, 7])
        self.assertEqual(combined.track_result.run["frames_available"], 12)
        self.assertEqual([event.stage for event in events], ["SEG", "SEG", "TRACK", "TRACK"])

    def test_seg_failure_prevents_track(self) -> None:
        def fail_seg(**kwargs):
            del kwargs
            if False:
                yield None
            raise RuntimeError("synthetic SEG failure")

        with patch(
            "branch_napari._worker.seg_artifact_inference_steps",
            side_effect=fail_seg,
        ), patch("branch.track.track_sequence") as track:
            with self.assertRaises(SegTrackStageError) as raised:
                _drain(seg_track_inference_steps(
                    array=np.zeros((3, 8, 8), dtype=np.uint8),
                    predictor=object(),
                    soma_predictor=object(),
                    sequence_id="movie",
                ))
        self.assertEqual(raised.exception.stage, "SEG")
        track.assert_not_called()

    def test_track_failure_occurs_after_completed_seg_is_yielded(self) -> None:
        result = self._seg_result()
        events = []
        with patch(
            "branch_napari._worker.seg_artifact_inference_steps",
            side_effect=self._fake_seg(result),
        ), patch(
            "branch.track.track_sequence",
            side_effect=RuntimeError("synthetic TRACK failure"),
        ):
            generator = seg_track_inference_steps(
                array=np.zeros(result.input_shape, dtype=np.uint8),
                predictor=object(),
                soma_predictor=object(),
                sequence_id="movie",
            )
            with self.assertRaises(SegTrackStageError) as raised:
                while True:
                    events.append(next(generator))
        self.assertEqual(raised.exception.stage, "TRACK")
        completed = [event for event in events if event.seg_result is not None]
        self.assertEqual(len(completed), 1)
        self.assertIs(completed[0].seg_result.probability, result.probability)

    def test_compatible_reusable_seg_skips_seg_inference(self) -> None:
        result = self._seg_result()
        with patch(
            "branch_napari._worker.seg_artifact_inference_steps",
        ) as seg, patch(
            "branch.track.track_sequence",
            side_effect=self._fake_track,
        ):
            combined, events = _drain(seg_track_inference_steps(
                array=np.zeros(result.input_shape, dtype=np.uint8),
                predictor=object(),
                soma_predictor=object(),
                sequence_id="movie",
                reusable_seg=result,
                run_id=4,
            ))
        seg.assert_not_called()
        self.assertTrue(combined.seg_reused)
        self.assertTrue(events[0].seg_reused)
        self.assertIn("Reused compatible", events[0].record.message)

    def test_incompatible_reusable_seg_is_rejected_before_track(self) -> None:
        stale = self._seg_result(shape=(2, 8, 8))
        with patch("branch.track.track_sequence") as track:
            with self.assertRaises(SegTrackStageError) as raised:
                _drain(seg_track_inference_steps(
                    array=np.zeros((3, 8, 8), dtype=np.uint8),
                    predictor=object(),
                    soma_predictor=object(),
                    sequence_id="movie",
                    reusable_seg=stale,
                ))
        self.assertEqual(raised.exception.stage, "SEG")
        self.assertIn("incompatible", str(raised.exception))
        track.assert_not_called()

    def test_combined_runtime_contains_no_forbidden_deserialization(self) -> None:
        source = inspect.getsource(seg_track_inference_steps)
        self.assertNotIn("torch.load", source)
        self.assertNotIn("pickle", source)

    def test_reusable_seg_executes_the_real_track_pipeline(self) -> None:
        from tests.track.fixtures import binary_y

        skeleton = binary_y(frames=3).astype(bool)
        result = SegRunResult(
            probability=skeleton.astype(np.float32),
            binary=skeleton.copy(),
            skeleton=skeleton,
            input_shape=skeleton.shape,
            run_id=1,
            soma_probability=np.zeros(skeleton.shape, dtype=np.float32),
            soma_mask=np.zeros(skeleton.shape, dtype=bool),
        )
        combined, events = _drain(seg_track_inference_steps(
            array=np.zeros(skeleton.shape, dtype=np.uint8),
            predictor=object(),
            soma_predictor=object(),
            sequence_id="real-track",
            reusable_seg=result,
            frame_offset=4,
            frames_available=9,
        ))
        self.assertGreater(combined.track_result.track_table("tip").shape[0], 0)
        self.assertEqual(combined.track_result.metadata.frame_indices, [4, 5, 6])
        self.assertEqual(combined.track_result.run["frame_range"], [4, 6])
        self.assertTrue(any(event.stage == "TRACK" for event in events))


class SegOutputContractTests(unittest.TestCase):
    def test_single_output_single_channel_is_accepted(self) -> None:
        from branch.seg.models import UNet

        torch.manual_seed(0)
        contract = validate_seg_output_contract(UNet(1, 1, True), 1, (32, 32), "cpu")
        self.assertTrue(contract.accepted)

    def test_multi_channel_output_is_refused(self) -> None:
        class TwoChannel(torch.nn.Module):
            def forward(self, inputs):
                return torch.cat((inputs, inputs), dim=1)

        contract = validate_seg_output_contract(TwoChannel(), 1, (16, 16), "cpu")
        self.assertFalse(contract.accepted)
        self.assertEqual(contract.output_channels, 2)

    def test_multiple_outputs_are_refused_rather_than_silently_taking_the_first(self) -> None:
        class TwoHeads(torch.nn.Module):
            def forward(self, inputs):
                return [inputs, inputs]

        contract = validate_seg_output_contract(TwoHeads(), 1, (16, 16), "cpu")
        self.assertFalse(contract.accepted)
        self.assertEqual(contract.output_count, 2)
        self.assertIn("will not", contract.reason)

    def test_incompatible_input_channels_are_refused(self) -> None:
        from branch.seg.models import UNet

        torch.manual_seed(0)
        contract = validate_seg_output_contract(UNet(1, 1, True), 3, (32, 32), "cpu")
        self.assertFalse(contract.accepted)


class StagedOutputTests(unittest.TestCase):
    def test_publish_moves_the_staging_directory_into_place(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            staged = StagedOutput(target)
            with staged as staging:
                self.assertNotEqual(staging, target)
                (staging / "probability.tif").write_bytes(b"x")
                published = staged.publish()
            self.assertEqual(published, target)
            self.assertTrue((target / "probability.tif").is_file())
            self.assertFalse(staging.exists())

    def test_failure_leaves_no_completed_looking_run(self) -> None:
        """Injected failure after the first output must not publish a partial run."""
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            staged = StagedOutput(target)
            with self.assertRaises(RuntimeError):
                with staged as staging:
                    (staging / "probability.tif").write_bytes(b"x")
                    raise RuntimeError("serialization failed")
            self.assertFalse(target.exists(), "a failed run must not leave a run directory")
            self.assertFalse(staged.staging.exists(), "staging must be cleaned up")

    def test_existing_target_is_refused_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            target.mkdir()
            with self.assertRaises(ValueError):
                with StagedOutput(target):
                    pass

    def test_overwrite_replaces_the_previous_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "run"
            target.mkdir()
            (target / "old.txt").write_text("old", encoding="utf-8")
            staged = StagedOutput(target, overwrite=True)
            with staged as staging:
                (staging / "new.txt").write_text("new", encoding="utf-8")
                staged.publish()
            self.assertTrue((target / "new.txt").is_file())
            self.assertFalse((target / "old.txt").exists())


class BudWorkerTests(unittest.TestCase):
    class _ConstantHistoricalModel(torch.nn.Module):
        def forward(self, inputs):
            return [torch.full(
                (inputs.shape[0], 1, inputs.shape[2], inputs.shape[3]),
                0.75,
                dtype=inputs.dtype,
                device=inputs.device,
            )]

    def test_portable_artifact_loader_preserves_promotion_exception(self) -> None:
        entry = SimpleNamespace(
            artifact_id="mep_20260727_bud_historical_resnet50_v1",
            artifact_version="1",
            sha256="a" * 64,
            manifest_sha256="b" * 64,
            production_alias="bud-default",
        )
        record = {
            "canonical": {"decision": "promote_with_owner_approved_failed_gate_exception"},
            "inference_contract": {
                "crop_size_px": 256,
                "margin_px": 128,
                "batch_size": 5,
                "probability_threshold": 0.5,
                "minimum_area_px": 12,
                "connectivity": 2,
                "temporal_deduplication": False,
                "runtime_profile": "safe_eval_legacy_stitch_v1",
                "model_mode": "eval",
                "preprocessing_profile": "historical_pair_shared_max_v1",
            },
            "functional_gate_exception": {
                "functional_gate_passed": False,
                "owner_approved_despite_failed_gate": True,
                "reference_biological_f1": 0.8080133555926544,
                "candidate_biological_f1": 0.8076923076923077,
                "changed_biological_case_count": 20,
                "lost_previously_detected_true_components": 22,
                "new_false_positive_components": 17,
                "historical_numerical_equivalence_claimed": False,
            },
            "publication": {"remote_publication": "owner_blocked"},
        }
        promotion = SimpleNamespace(entry=entry, record=record, sha256="c" * 64)
        predictor = SimpleNamespace(
            artifact_path=Path("cached.safetensors"),
            artifact_sha256=entry.sha256,
            manifest_sha256=entry.manifest_sha256,
            status="promoted_safe_eval_runtime",
        )
        with patch("branch.models.load_promotion_record", return_value=promotion), patch(
            "branch.bud.load_historical_bud_artifact", return_value=predictor
        ):
            loaded = load_bud_artifact_for_plugin()
        self.assertEqual(loaded.runtime_kind, "portable_historical")
        self.assertFalse(loaded.payload["functional_gate_passed"])
        self.assertTrue(loaded.payload["owner_approved_despite_failed_gate"])
        self.assertEqual(loaded.config.tiling.tile_size, 256)
        self.assertEqual(loaded.config.postprocessing.min_area_px, 12)

    def test_portable_worker_uses_historical_probability_and_public_postprocessing(self) -> None:
        config = BudConfig()
        config.postprocessing.probability_threshold = 0.5
        config.postprocessing.min_area_px = 1
        frames = _bud_frames(count=3, shape=(8, 8))
        metadata = SequenceMetadata(sequence_id="portable", frame_indices=[4, 5, 6])
        predictor = SimpleNamespace(model=self._ConstantHistoricalModel(), device="cpu")
        payload, records = _drain(bud_inference_steps(
            frames=frames,
            predictor=predictor,
            metadata=metadata,
            config=config,
            runtime_kind="portable_historical",
            artifact_metadata={"artifact_id": "portable-test"},
        ))
        np.testing.assert_array_equal(
            payload.result.probability,
            np.full((2, 8, 8), 0.75, dtype=np.float32),
        )
        self.assertEqual(
            payload.result.run_manifest["artifact"]["artifact_id"], "portable-test"
        )
        self.assertEqual(records[0].completed, 0)
        self.assertEqual(records[-1].completed, 2)
        self.assertIn("frame pair", records[-1].message)

    def test_worker_reports_progress_and_returns_a_result(self) -> None:
        config = _bud_config()
        frames = _bud_frames()
        metadata = SequenceMetadata(sequence_id="run", frame_indices=list(range(frames.shape[0])))
        result, records = _drain(bud_inference_steps(
            frames=frames, predictor=_bud_predictor(config), metadata=metadata, config=config,
        ))
        self.assertEqual(result.result.probability.shape[0], frames.shape[0] - 1)
        self.assertTrue(records)
        self.assertTrue(all(isinstance(record, ProgressRecord) for record in records))
        self.assertEqual(records[-1].total, tile_unit_count(3, 32, 32, config.tiling))

    def test_recompute_changes_events_without_touching_probability(self) -> None:
        from branch_napari._worker import recompute_bud_events

        config = _bud_config(min_area=1)
        frames = _bud_frames()
        metadata = SequenceMetadata(sequence_id="run", frame_indices=list(range(frames.shape[0])))
        payload, _ = _drain(bud_inference_steps(
            frames=frames, predictor=_bud_predictor(config), metadata=metadata, config=config,
        ))
        probability = payload.result.probability.copy()
        strict = _bud_config(min_area=100000).postprocessing
        labels, events = recompute_bud_events(
            probability=probability, metadata=metadata, postprocessing=strict
        )
        self.assertEqual(len(events), 0, "a huge min_area_px must drop every event")
        np.testing.assert_array_equal(probability, payload.result.probability)

    def test_non_zero_frame_indices_shift_onset_but_not_planes(self) -> None:
        config = _bud_config()
        frames = _bud_frames()
        metadata = SequenceMetadata(
            sequence_id="offset", frame_indices=list(range(100, 100 + frames.shape[0]))
        )
        payload, _ = _drain(bud_inference_steps(
            frames=frames, predictor=_bud_predictor(config), metadata=metadata, config=config,
        ))
        self.assertEqual(payload.result.probability.shape[0], frames.shape[0] - 1)
        for event in payload.result.events:
            self.assertEqual(event.onset_frame, 100 + event.transition_index + 1)
            self.assertLess(event.transition_index, payload.result.probability.shape[0])


# --------------------------------------------------------------------------
# AGE
# --------------------------------------------------------------------------


def _age_config(*, tile=16, overlap=4, batch=2, reverse=False):
    """A small scalar-head config matching the shipped default architecture."""
    from branch.age.config import AgeConfig

    payload = AgeConfig().to_dict()
    payload["model"].update({"base_channels": 4, "depth": 3})
    payload["tiling"].update({"tile_size": tile, "overlap": overlap, "batch_size": batch})
    payload["inference"]["include_reverse"] = bool(reverse)
    return AgeConfig.from_dict(payload)


class _ConstantScalarAge(torch.nn.Module):
    """Emit a fixed one-based stored index through the legacy scalar head."""

    def __init__(self, stored_index: float = 8.0):
        super().__init__()
        self.value = float(stored_index) / 64.0

    def forward(self, inputs):
        batch, _, rows, columns = inputs.shape
        return torch.full((batch, 1, rows, columns), self.value, dtype=inputs.dtype)


def _age_predictor(config, stored_index: float = 8.0):
    from branch.age.checkpoints import AgePredictor

    return AgePredictor(
        _ConstantScalarAge(stored_index), "cpu", config,
        checkpoint_metadata={
            "schema_version": "branch.age.checkpoint/v1",
            "calibration": {"support_temperature": 1.0, "age_temperature": 1.0,
                            "support_threshold": 0.5},
            "provisional": True, "promoted": False,
            "selection_scope": "internal_validation_only",
        },
    )


def _age_metadata(frame_count: int):
    from branch.age.contracts import AgeSequenceMetadata

    return AgeSequenceMetadata(
        sequence_id="age-run", frame_indices=list(range(frame_count)),
        storage_axes="TYX", axis_assertion_verified=True, registration_state="unknown",
    )


def _age_frames(count=65, shape=(24, 24)):
    rng = np.random.RandomState(3)
    return rng.randint(0, 256, size=(count,) + shape).astype(np.uint8)


class AgeWorkerTests(unittest.TestCase):
    def test_worker_reports_progress_and_returns_the_expected_plane_count(self) -> None:
        from branch.age.inference import tile_unit_count

        config = _age_config()
        frames = _age_frames(65)
        payload, records = _drain(age_inference_steps(
            frames=frames, predictor=_age_predictor(config),
            metadata=_age_metadata(65), config=config,
        ))
        # 65 frames give exactly two 64-frame windows.
        self.assertEqual(payload.result.age_frames.shape[0], 2)
        self.assertTrue(all(isinstance(record, ProgressRecord) for record in records))
        self.assertEqual(records[-1].total, tile_unit_count(2, 24, 24, config.tiling))

    def test_progress_totals_are_monotonic_and_never_exceed_the_total(self) -> None:
        config = _age_config()
        _, records = _drain(age_inference_steps(
            frames=_age_frames(66), predictor=_age_predictor(config),
            metadata=_age_metadata(66), config=config,
        ))
        completed = [record.completed for record in records]
        self.assertEqual(completed, sorted(completed))
        for record in records:
            self.assertLessEqual(record.completed, record.total)
            self.assertGreaterEqual(record.fraction, 0.0)
            self.assertLessEqual(record.fraction, 1.0)

    def test_the_phase_reaches_the_progress_message(self) -> None:
        """AgeProgress carries a phase; losing it makes a reverse run look restarted."""
        config = _age_config()
        _, records = _drain(age_inference_steps(
            frames=_age_frames(65), predictor=_age_predictor(config),
            metadata=_age_metadata(65), config=config,
        ))
        messages = [record.message for record in records[1:]]
        self.assertTrue(messages)
        self.assertTrue(all("forward inference" in message for message in messages))

    def test_reverse_doubles_the_reported_total(self) -> None:
        from branch.age.inference import tile_unit_count

        forward = _age_config(reverse=False)
        both = _age_config(reverse=True)
        units = tile_unit_count(2, 24, 24, forward.tiling)
        _, forward_records = _drain(age_inference_steps(
            frames=_age_frames(65), predictor=_age_predictor(forward),
            metadata=_age_metadata(65), config=forward,
        ))
        _, both_records = _drain(age_inference_steps(
            frames=_age_frames(65), predictor=_age_predictor(both),
            metadata=_age_metadata(65), config=both,
        ))
        self.assertEqual(forward_records[0].total, units)
        self.assertEqual(both_records[0].total, 2 * units)
        self.assertIn("reverse inference", " ".join(r.message for r in both_records))

    def test_cancellation_raises_through_the_real_library_hook(self) -> None:
        from branch.age.inference import AgeInferenceCancelled

        config = _age_config()
        token = CancellationToken()
        token.cancel()
        generator = age_inference_steps(
            frames=_age_frames(65), predictor=_age_predictor(config),
            metadata=_age_metadata(65), config=config, token=token,
        )
        with self.assertRaises(AgeInferenceCancelled):
            _drain(generator)

    def test_a_movie_shorter_than_one_window_is_refused_by_the_library(self) -> None:
        config = _age_config()
        with self.assertRaises(ValueError):
            _drain(age_inference_steps(
                frames=_age_frames(63), predictor=_age_predictor(config),
                metadata=_age_metadata(63), config=config,
            ))

    def test_results_are_in_memory_not_disk_backed_memmaps(self) -> None:
        """Handing napari a DiskArrayStore memmap would outlive its own files."""
        config = _age_config()
        payload, _ = _drain(age_inference_steps(
            frames=_age_frames(65), predictor=_age_predictor(config),
            metadata=_age_metadata(65), config=config,
        ))
        self.assertNotIsInstance(payload.result.age_frames, np.memmap)

    def test_save_publishes_a_complete_result_directory(self) -> None:
        from branch.age.io import load_age_result
        from branch_napari._worker import save_age_run

        config = _age_config()
        payload, _ = _drain(age_inference_steps(
            frames=_age_frames(65), predictor=_age_predictor(config),
            metadata=_age_metadata(65), config=config,
        ))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "run"
            published = save_age_run(result=payload.result, output_directory=destination)
            self.assertTrue((published / "age_frames.tif").is_file())
            self.assertTrue((published / "run_manifest.json").is_file())
            # write_age_result already validates by re-reading; prove it round-trips.
            reloaded = load_age_result(published)
            np.testing.assert_allclose(
                reloaded.age_frames, payload.result.age_frames, atol=0
            )

    def test_save_refuses_to_overwrite_an_existing_directory(self) -> None:
        from branch_napari._worker import save_age_run

        config = _age_config()
        payload, _ = _drain(age_inference_steps(
            frames=_age_frames(65), predictor=_age_predictor(config),
            metadata=_age_metadata(65), config=config,
        ))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "run"
            destination.mkdir()
            with self.assertRaises(ValueError):
                save_age_run(result=payload.result, output_directory=destination)


class AgeCheckpointConsentTests(unittest.TestCase):
    """The provisional gate has no SEG or BUD analogue, so it gets its own test."""

    def _write_checkpoint(self, directory: Path) -> Path:
        from branch.age.checkpoints import save_age_checkpoint
        from branch.age.models import build_model

        config = _age_config()
        return save_age_checkpoint(
            build_model(config.model), directory / "model.pth", config,
            calibration={"support_temperature": 1.0, "age_temperature": 1.0,
                         "support_threshold": 0.5},
        )

    def test_a_provisional_checkpoint_is_refused_without_consent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_checkpoint(Path(directory))
            with self.assertRaises(ValueError) as caught:
                load_age_checkpoint_for_plugin(path, device="cpu")
            self.assertIn("allow_provisional", str(caught.exception))

    def test_consent_loads_the_predictor_and_its_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_checkpoint(Path(directory))
            load = load_age_checkpoint_for_plugin(
                path, device="cpu", allow_provisional=True
            )
        self.assertEqual(load.path, path.resolve())
        self.assertTrue(load.payload["provisional"])
        self.assertFalse(load.payload["promoted"])
        self.assertEqual(load.config.model.architecture, "legacy_scalar_unet")

    def test_a_hash_mismatch_is_refused_before_deserialization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_checkpoint(Path(directory))
            with self.assertRaises(ValueError) as caught:
                load_age_checkpoint_for_plugin(
                    path, expected_sha256="00" * 32, allow_provisional=True
                )
            self.assertIn("was not loaded", str(caught.exception))

    def test_canonical_artifact_loader_uses_promotion_and_safe_owner_loader(self) -> None:
        digest = "1e50ef8bc74a8acbb1029c9166ce09497c62b689c525f0a3bf7d0f85bc726e95"
        manifest_digest = "4d02d71e9dbfe3dba2981b1a3dfc7b915a42b6124efb895e313e768987b980f7"
        release_digest = "0d0c5972695d5272de3d6984a913ff879d29e2cbdcae81791fdac7c272a2b874"
        entry = SimpleNamespace(sha256=digest, manifest_sha256=manifest_digest)
        promotion = SimpleNamespace(entry=entry, sha256=release_digest)
        config = _age_config()
        predictor = SimpleNamespace(
            checkpoint_path=Path("cached/model.safetensors"),
            checkpoint_sha256=digest,
            checkpoint_metadata={
                "manifest_sha256": manifest_digest,
                "release_record_sha256": release_digest,
                "promoted": True,
            },
            config=config,
        )
        with patch("branch.models.load_promotion_record", return_value=promotion) as record, \
             patch("branch.age.load_age_artifact", return_value=predictor) as loader:
            loaded = load_age_artifact_for_plugin(device="cpu")
        record.assert_called_once_with("age-default", registry_path=None)
        loader.assert_called_once_with(
            "age-default", device="cpu", registry_path=None, model_root=None
        )
        self.assertTrue(loaded.payload["promoted"])
        self.assertEqual(loaded.path, predictor.checkpoint_path)
        self.assertIsNone(loaded.model_card)


if __name__ == "__main__":
    unittest.main()
