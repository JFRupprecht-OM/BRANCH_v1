from __future__ import annotations

import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch

from branch.models.artifact import VerifiedArtifact
from branch.models.errors import ArtifactIntegrityError
from branch.seg.cli import build_parser, main
from branch.seg.portable import (
    SKELETON_ARTIFACT_ID,
    SKELETON_PREPROCESSING_PROFILE,
    SOMA_ARTIFACT_ID,
    SOMA_PREPROCESSING_PROFILE,
    SOMA_THRESHOLD,
    _strict_load,
    _validate_manifest,
    historical_divide_255_tensor,
    historical_sample_max_tensor,
    postprocess_historical_soma_mask,
    predict_historical_seg_probabilities,
    predict_historical_soma_probabilities,
)
from models.fixtures import synthetic_manifest


def _seg_manifest() -> dict:
    manifest = synthetic_manifest({"weight": torch.ones(1)}, artifact_id=SKELETON_ARTIFACT_ID)
    manifest.update(
        {
            "module": "branch.seg",
            "role": "skeleton_segmentation",
            "architecture_profile": "seg_historical_resnet50_v1",
            "tensor_keyspace": "branch.seg.UNetWithResnet50Encoder/v1",
            "state_entry_count": 414,
            "model_contract": {
                "input_channels": 1,
                "output_channels": 1,
                "output_activation_location": "in_model_sigmoid",
                "output_structure": "single_element_list",
                "float_dtype": "float32",
                "spatial_divisibility": 32,
                "temporal_history": None,
            },
            "inference_contract": {
                "preprocessing_profile": SKELETON_PREPROCESSING_PROFILE,
                "tiling_profile": "legacy_sigmoid_stitch_v1",
                "alignment_profile": "same_size_zero_pad_v1",
                "postprocessing_profile": "probability_output_v1",
                "metric_profile": "seg_historical_tolerant_jaccard_v1",
            },
            "provisional": False,
            "allowed_use": "private compatibility inference and benchmark validation",
            "selection_scope": "private_compatibility_only",
        }
    )
    return manifest


def _soma_manifest() -> dict:
    manifest = _seg_manifest()
    manifest.update(
        {
            "artifact_id": SOMA_ARTIFACT_ID,
            "role": "soma_segmentation",
            "provisional": True,
            "allowed_use": "conversion parity only",
            "selection_scope": "conversion_parity_only",
        }
    )
    manifest["inference_contract"] = {
        "preprocessing_profile": "legacy_sample_max_v1",
        "tiling_profile": "legacy_sigmoid_stitch_v1",
        "alignment_profile": "same_size_zero_pad_v1",
        "postprocessing_profile": "probability_output_v1",
        "metric_profile": "synthetic_parity_only_v1",
    }
    return manifest


class _PointModel(torch.nn.Module):
    def forward(self, inputs):
        return [inputs[:, :1]]


class SegPortableTests(unittest.TestCase):
    def test_fixed_profile_and_strict_state_validation(self) -> None:
        manifest = _seg_manifest()
        _validate_manifest(manifest)
        manifest["model_contract"]["output_activation_location"] = "linear_output"
        with self.assertRaisesRegex(ArtifactIntegrityError, "model_contract"):
            _validate_manifest(manifest)

        model = torch.nn.Linear(2, 1)
        artifact = VerifiedArtifact(
            path=Path("synthetic.safetensors"),
            byte_size=1,
            sha256="0" * 64,
            manifest_sha256="0" * 64,
            manifest={"artifact_id": SKELETON_ARTIFACT_ID},
            tensor_headers={},
            tensors={key: value.clone() for key, value in model.state_dict().items()},
        )
        _strict_load(model, artifact)
        artifact.tensors["weight"] = torch.ones((1, 3))
        with self.assertRaisesRegex(ArtifactIntegrityError, "weight"):
            _strict_load(model, artifact)

    def test_immutable_v1_manifest_label_is_a_narrow_compatibility_alias(self) -> None:
        manifest = _seg_manifest()
        manifest["inference_contract"]["preprocessing_profile"] = "legacy_sample_max_v1"
        _validate_manifest(manifest)
        manifest["inference_contract"]["preprocessing_profile"] = "unknown_profile"
        with self.assertRaisesRegex(ArtifactIntegrityError, "preprocessing_profile"):
            _validate_manifest(manifest)

    def test_historical_preprocessing_divides_by_255_without_sample_max(self) -> None:
        image = np.array([[0, 32], [64, 128]], dtype=np.uint8)
        tensor = historical_divide_255_tensor(image)
        expected = torch.from_numpy((image[None, None, ...] / 255.0))
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
        self.assertAlmostEqual(float(tensor.max()), 128.0 / 255.0)
        self.assertNotEqual(float(tensor.max()), 1.0)

        predictor = SimpleNamespace(
            model=_PointModel(),
            manifest={"artifact_id": SKELETON_ARTIFACT_ID},
            device="cpu",
        )
        probability = predict_historical_seg_probabilities(image, predictor=predictor)
        np.testing.assert_array_equal(
            probability[0, 0],
            (image / 255.0).astype(np.float32),
        )

    def test_2025_soma_manifest_and_sample_max_contract_are_distinct(self) -> None:
        manifest = _soma_manifest()
        _validate_manifest(manifest)
        self.assertEqual(SOMA_PREPROCESSING_PROFILE, "legacy_per_frame_sample_max_v1")

        image = np.array(
            [
                [[2, 4], [8, 16]],
                [[20, 40], [80, 160]],
            ],
            dtype=np.uint16,
        )
        normalized = historical_sample_max_tensor(image)
        scaled = historical_sample_max_tensor(image * 2)
        torch.testing.assert_close(normalized, scaled, rtol=0, atol=0)
        np.testing.assert_array_equal(
            normalized[:, 0].numpy(),
            image.astype(float) / image.max(axis=(-2, -1), keepdims=True),
        )
        with self.assertRaisesRegex(ValueError, "non-positive frame maximum"):
            historical_sample_max_tensor(np.zeros((1, 4, 4), dtype=np.uint8))

    def test_2025_soma_prediction_restores_original_spatial_and_temporal_shape(self) -> None:
        predictor = SimpleNamespace(
            model=_PointModel(),
            manifest={"artifact_id": SOMA_ARTIFACT_ID},
            device="cpu",
        )
        image = np.full((2, 32, 40), 17, dtype=np.uint8)
        probability = predict_historical_soma_probabilities(
            image,
            predictor=predictor,
        )
        self.assertEqual(probability.shape, (2, 1, 32, 40))
        self.assertEqual(probability.dtype, np.float32)
        np.testing.assert_array_equal(probability, np.ones_like(probability))

    def test_historical_soma_postprocessing_removes_only_components_the_source_removed(self) -> None:
        probability = np.zeros((2, 12, 16), dtype=np.float32)
        probability[0, 1:5, 1:5] = 0.9  # largest: 16 pixels
        probability[0, 1:4, 8:13] = 0.9  # 15 pixels: retained by min_size=15
        probability[0, 8:10, 1:8] = 0.9  # 14 pixels: removed
        probability[0, 11, 15] = SOMA_THRESHOLD  # inclusive threshold, removed
        # Historical code reuses the preceding soma when a later frame is empty.
        mask = postprocess_historical_soma_mask(probability)
        self.assertEqual(int(mask[0].sum()), 31)
        np.testing.assert_array_equal(mask[1], mask[0])

        seeded = postprocess_historical_soma_mask(
            np.zeros((2, 12, 16), dtype=np.float32),
            previous_mask=mask[0],
        )
        np.testing.assert_array_equal(seeded[0], mask[0])
        np.testing.assert_array_equal(seeded[1], mask[0])

        with self.assertRaisesRegex(ValueError, "first frame"):
            postprocess_historical_soma_mask(np.zeros((1, 4, 4), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "must be boolean"):
            postprocess_historical_soma_mask(
                np.zeros((1, 4, 4), dtype=np.float32),
                previous_mask=np.ones((4, 4), dtype=np.uint8),
            )
        with self.assertRaisesRegex(ValueError, "must match"):
            postprocess_historical_soma_mask(
                np.zeros((1, 4, 4), dtype=np.float32),
                previous_mask=np.ones((3, 4), dtype=bool),
            )
        with self.assertRaisesRegex(ValueError, "locks threshold"):
            postprocess_historical_soma_mask(probability, threshold=0.3)

    def test_cli_artifact_parser_and_dispatch(self) -> None:
        infer = next(
            action for action in build_parser()._actions if action.dest == "command"
        ).choices["infer"]
        self.assertIn("--artifact", infer.format_help())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            output = root / "output"
            tifffile.imwrite(str(movie), np.ones((8, 8), dtype=np.uint8))
            predictor = SimpleNamespace(
                model=_PointModel(),
                manifest={"artifact_id": SKELETON_ARTIFACT_ID},
                device=torch.device("cpu"),
            )
            with patch("branch.seg.cli.load_seg_artifact", return_value=predictor) as loader:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(
                        [
                            "infer",
                            str(movie),
                            "--artifact",
                            SKELETON_ARTIFACT_ID,
                            "--output-dir",
                            str(output),
                        ]
                    )
            self.assertEqual(code, 0)
            loader.assert_called_once()
            self.assertTrue((output / "probability.tif").is_file())


if __name__ == "__main__":
    unittest.main()
