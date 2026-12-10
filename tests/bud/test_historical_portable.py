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

from branch.bud.cli import build_parser, main
from branch.bud.historical import (
    BUD_HISTORICAL_ARTIFACT_ID,
    HistoricalBudPredictor,
    HistoricalResNet50Bud,
    _validate_manifest,
    load_historical_bud_artifact,
    predict_historical_bud_probabilities,
    preprocess_historical_pairs,
)
from branch.models.errors import ArtifactIntegrityError
from models.fixtures import synthetic_manifest


def _bud_manifest() -> dict:
    manifest = synthetic_manifest({"weight": torch.ones(1)}, artifact_id=BUD_HISTORICAL_ARTIFACT_ID)
    manifest.update(
        {
            "module": "branch.bud",
            "role": "historical_bud_detection",
            "architecture_profile": "bud_historical_resnet50_v1",
            "tensor_keyspace": "branch.bud.HistoricalResNet50Bud/v1",
            "state_entry_count": 414,
            "model_contract": {
                "input_channels": 2,
                "output_channels": 1,
                "output_activation_location": "in_model_sigmoid",
                "output_structure": "single_element_list",
                "float_dtype": "float32",
                "spatial_divisibility": 32,
                "temporal_history": 2,
            },
            "inference_contract": {
                "preprocessing_profile": "legacy_pair_max_v1",
                "tiling_profile": "legacy_sigmoid_stitch_v1",
                "alignment_profile": "same_size_zero_pad_v1",
                "postprocessing_profile": "probability_output_v1",
                "metric_profile": "bud_legacy_2025_v1",
            },
            "provisional": True,
            "allowed_use": "legacy_compatibility_only",
            "selection_scope": "historical_26_movie_characterization_only",
        }
    )
    return manifest


class _ConstantProbability(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = float(value)

    def forward(self, inputs):
        return [torch.full((inputs.shape[0], 1, *inputs.shape[-2:]), self.value, device=inputs.device)]


class HistoricalBudTests(unittest.TestCase):
    def _predictor(self, value: float = 0.2) -> HistoricalBudPredictor:
        return HistoricalBudPredictor(
            model=_ConstantProbability(value),
            device="cpu",
            artifact_path=Path("synthetic.safetensors"),
            artifact_sha256="0" * 64,
            manifest_sha256="0" * 64,
            manifest=_bud_manifest(),
        )

    def test_profile_is_separate_and_has_delivered_signature(self) -> None:
        _validate_manifest(_bud_manifest())
        model = HistoricalResNet50Bud()
        self.assertEqual(len(model.state_dict()), 414)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 147_804_929)
        self.assertNotIn("historical", build_parser()._option_string_actions)

    def test_promoted_runtime_status_is_distinct_from_immutable_manifest_status(self) -> None:
        predictor = HistoricalBudPredictor(
            model=_ConstantProbability(0.2),
            device="cpu",
            artifact_path=Path("synthetic.safetensors"),
            artifact_sha256="0" * 64,
            manifest_sha256="0" * 64,
            manifest=_bud_manifest(),
            status="promoted_safe_eval_runtime",
        )
        self.assertEqual(predictor.status, "promoted_safe_eval_runtime")
        self.assertEqual(predictor.manifest["allowed_use"], "legacy_compatibility_only")

    def test_registry_wrapper_sets_promoted_runtime_status(self) -> None:
        resolved = SimpleNamespace(entry=SimpleNamespace(scientifically_promoted=True))
        verified = SimpleNamespace(
            path=Path("synthetic.safetensors"),
            sha256="1" * 64,
            manifest_sha256="2" * 64,
            manifest=_bud_manifest(),
        )
        with patch(
            "branch.bud.historical.resolve_cached_artifact",
            return_value=(resolved, verified),
        ), patch("branch.bud.historical._validate_manifest"), patch(
            "branch.bud.historical.HistoricalResNet50Bud",
            return_value=_ConstantProbability(0.2),
        ), patch("branch.bud.historical._strict_load"):
            predictor = load_historical_bud_artifact("bud-default")
        self.assertEqual(predictor.status, "promoted_safe_eval_runtime")

    def test_pair_normalization_shares_one_maximum(self) -> None:
        frames = np.array(
            [
                [[0, 10], [20, 30]],
                [[40, 50], [60, 100]],
            ],
            dtype=np.uint8,
        )
        pair = preprocess_historical_pairs(frames)[0]
        np.testing.assert_allclose(pair[0], frames[0] / 100.0, rtol=0, atol=1e-7)
        np.testing.assert_allclose(pair[1], frames[1] / 100.0, rtol=0, atol=1e-7)
        zeros = preprocess_historical_pairs(np.zeros((2, 2, 2), dtype=np.uint8))
        self.assertTrue(np.isfinite(zeros).all())
        self.assertFalse(zeros.any())

    def test_legacy_stitcher_returns_in_model_probability_without_second_sigmoid(self) -> None:
        frames = np.zeros((2, 12, 9), dtype=np.uint8)
        probability = predict_historical_bud_probabilities(
            frames,
            predictor=self._predictor(0.2),
            margin=128,
            batch_size=1,
        )
        self.assertEqual(probability.shape, (1, 12, 9))
        np.testing.assert_array_equal(probability, np.full_like(probability, 0.2))
        self.assertNotAlmostEqual(float(probability[0, 0, 0]), float(torch.sigmoid(torch.tensor(0.2))))

    def test_legacy_infer_cli_dispatches_only_to_historical_loader(self) -> None:
        self.assertIn("legacy-infer", build_parser().format_help())
        parsed = build_parser().parse_args(["legacy-infer", "movie.tif"])
        self.assertEqual(parsed.artifact, "bud-default")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            output = root / "result"
            tifffile.imwrite(
                str(movie),
                np.zeros((2, 8, 8), dtype=np.uint8),
                metadata={"axes": "TYX"},
            )
            with patch(
                "branch.bud.cli.load_historical_bud_artifact",
                return_value=self._predictor(),
            ) as loader:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(
                        [
                            "legacy-infer",
                            str(movie),
                            "--axes",
                            "TYX",
                            "--output-dir",
                            str(output),
                            "--batch-size",
                            "1",
                        ]
                    )
            self.assertEqual(code, 0)
            loader.assert_called_once()
            self.assertEqual(loader.call_args.args[0], "bud-default")
            self.assertTrue((output / "probability.tif").is_file())
            self.assertTrue((output / "run_manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
