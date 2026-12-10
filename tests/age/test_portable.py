from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch

from branch.age.checkpoints import load_age_checkpoint
from branch.age.cli import build_parser, main
from branch.age.portable import (
    AGE_HISTORICAL_ARTIFACT_ID,
    _validate_manifest,
    historical_age_config,
    load_age_artifact,
)
from branch.models.errors import ArtifactIntegrityError
from models.fixtures import synthetic_manifest
from tests.age.fixtures import write_checkpoint


def _age_manifest() -> dict:
    manifest = synthetic_manifest({"weight": torch.ones(1)}, artifact_id=AGE_HISTORICAL_ARTIFACT_ID)
    manifest.update(
        {
            "module": "branch.age",
            "role": "age_estimation",
            "architecture_profile": "age_historical_resnet50_scalar_v1",
            "tensor_keyspace": "branch.age.HistoricalResNet50Scalar/v1",
            "state_entry_count": 414,
            "model_contract": {
                "input_channels": 64,
                "output_channels": 1,
                "output_activation_location": "linear_output",
                "output_structure": "single_tensor",
                "float_dtype": "float32",
                "spatial_divisibility": 32,
                "temporal_history": 64,
            },
            "inference_contract": {
                "preprocessing_profile": "legacy_window_max_v1",
                "tiling_profile": "minimal_cover_v1",
                "alignment_profile": "source_frame_i_plus_63_v1",
                "postprocessing_profile": "scalar_output_v1",
                "metric_profile": "age_masked_mse_v1",
            },
            "provisional": True,
            "selection_scope": "internal_validation_only",
            "allowed_use": "provisional_internal_validation_only",
            "scientific_contract": {
                "age_target_profile": {"value": "stored_scalar_v1", "classification": "verified", "evidence": "test"},
                "target_base": {"value": "unknown", "classification": "unknown", "evidence": "test"},
                "support_rule": {"value": "none", "classification": "verified", "evidence": "test"},
                "support_ring_footprint": {"value": None, "classification": "verified", "evidence": "test"},
                "promoted": {"value": False, "classification": "verified", "evidence": "test"},
                "source_independence_verified": {"value": False, "classification": "verified", "evidence": "test"},
            },
        }
    )
    return manifest


class AgePortableTests(unittest.TestCase):
    def test_locked_direct_age_profile_and_provenance(self) -> None:
        _validate_manifest(_age_manifest())
        config = historical_age_config()
        self.assertEqual(config.model.architecture, "historical_resnet50_scalar")
        self.assertEqual(config.training.profile, "historical_weighted_scalar")
        self.assertTrue(config.training.provisional)
        self.assertFalse(config.training.promoted)
        self.assertEqual(config.training.target_base, "unknown")
        self.assertEqual(config.training.support_rule, "none")
        invalid = _age_manifest()
        invalid["scientific_contract"]["target_base"]["value"] = "one_based"
        with self.assertRaisesRegex(ArtifactIntegrityError, "target_base"):
            _validate_manifest(invalid)

    def test_registry_promotion_overlays_but_does_not_rewrite_embedded_manifest(self) -> None:
        entry = SimpleNamespace(
            artifact_version="1.0.0",
            production_alias="age-default",
        )
        verified = SimpleNamespace(
            manifest=_age_manifest(),
            sha256="1e50ef8bc74a8acbb1029c9166ce09497c62b689c525f0a3bf7d0f85bc726e95",
            manifest_sha256="4d02d71e9dbfe3dba2981b1a3dfc7b915a42b6124efb895e313e768987b980f7",
            path=Path("model.safetensors"),
        )
        promotion = SimpleNamespace(
            entry=entry,
            sha256="0d0c5972695d5272de3d6984a913ff879d29e2cbdcae81791fdac7c272a2b874",
            record={
                "schema_version": "branch.age-model-promotion/v1",
                "inference_contract": {"runtime_profile": "safe_eval_minimal_cover_v1"},
                "canonical": {
                    "decision": "promote_safe_stabilized_runtime_with_documented_provenance_exception"
                },
                "historical_reference_validation": {
                    "expected_case_count": 33,
                    "valid_current_epoch_case_count": 31,
                    "missing_case_ids": ["missing-a", "missing-b"],
                    "generated_replacement_references": False,
                },
                "stabilized_runtime_validation": {
                    "contract_kind": "new_stabilized_runtime_not_historical_reproduction",
                    "historical_numerical_equivalence_claimed": False,
                    "owner_approved_despite_material_non_equivalence": True,
                },
                "publication": {"remote_publication": "owner_blocked"},
            },
        )

        class FakeParameter:
            def numel(self):
                return 148_035_073

        class FakeModel:
            def parameters(self):
                return [FakeParameter()]

            def to(self, device):
                return self

            def eval(self):
                return self

        with patch(
            "branch.age.portable.resolve_cached_artifact",
            return_value=(SimpleNamespace(entry=entry), verified),
        ), patch(
            "branch.age.portable.load_promotion_record", return_value=promotion
        ), patch(
            "branch.age.portable.HistoricalResNet50Scalar", return_value=FakeModel()
        ), patch("branch.age.portable._strict_load"):
            predictor = load_age_artifact("age-default")

        self.assertFalse(predictor.provisional)
        self.assertTrue(predictor.promoted)
        self.assertTrue(predictor.checkpoint_metadata["source_training_provisional"])
        self.assertFalse(
            predictor.checkpoint_metadata["historical_numerical_equivalence"]
        )
        self.assertEqual(
            predictor.checkpoint_metadata["historical_reference_valid_case_count"], 31
        )
        self.assertEqual(
            predictor.checkpoint_metadata["default_runtime_profile"],
            "safe_eval_minimal_cover_v1",
        )
        self.assertTrue(verified.manifest["provisional"])
        self.assertFalse(verified.manifest["scientific_contract"]["promoted"]["value"])

    def test_cli_canonical_artifact_does_not_require_provisional_opt_in(self) -> None:
        infer_help = next(
            action for action in build_parser()._actions if action.dest == "command"
        ).choices["infer"].format_help()
        self.assertIn("--artifact", infer_help)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            checkpoint = write_checkpoint(root / "tiny.pth")
            predictor = load_age_checkpoint(checkpoint, allow_provisional=True)
            output = root / "result"
            tifffile.imwrite(
                str(movie),
                np.zeros((64, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"},
            )
            with patch("branch.age.cli.load_age_artifact", return_value=predictor) as loader:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(
                        [
                            "infer",
                            str(movie),
                            "--artifact",
                            "age-default",
                            "--axes",
                            "TYX",
                            "--output",
                            str(output),
                        ]
                    )
            self.assertEqual(code, 0)
            self.assertFalse(loader.call_args.kwargs["allow_provisional"])
            self.assertTrue((output / "run_manifest.json").is_file())

    def test_cli_rejects_config_override_for_fixed_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            tifffile.imwrite(
                str(movie),
                np.zeros((64, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"},
            )
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, "2"):
                    main(
                        [
                            "infer",
                            str(movie),
                            "--artifact",
                            AGE_HISTORICAL_ARTIFACT_ID,
                            "--allow-provisional",
                            "--config",
                            str(root / "override.json"),
                            "--axes",
                            "TYX",
                            "--output",
                            str(root / "result"),
                        ]
                    )


if __name__ == "__main__":
    unittest.main()
