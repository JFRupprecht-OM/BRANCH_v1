"""The promoted default runtime of age-default (release record V2, 2026-10-28) and runtime visibility.

Stub BatchNorm networks only: no movie data and no real model. A v2-promoted predictor runs
historical_train_bn_b1_v1 when no runtime is requested; the superseded safe runtime stays
selectable explicitly; every manifest, CLI summary and evaluation records the runtime.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
import torch

from branch.age.checkpoints import AgePredictor
from branch.age.cli import main
from branch.age.config import (
    HISTORICAL_RUNTIME_PROFILE,
    SAFE_EVAL_RUNTIME_PROFILE,
    AgeConfig,
    HistoricalRuntimeConfig,
)
from branch.age.contracts import AgeSequenceMetadata
from branch.age.evaluation import evaluate_age_result
from branch.age.inference import (
    DEFAULT_RUNTIME_STABILITY_REFUSAL,
    _predict_window_logits,
    default_age_runtime,
    estimate_age_movie,
    resolve_age_runtime,
    runtime_is_promoted,
    tile_unit_count,
)
from branch.age.portable import (
    AGE_HISTORICAL_ARTIFACT_ID,
    historical_age_config,
    load_age_artifact,
    predict_historical_age_scalar,
)
from branch.age.preprocessing import legacy_window_max
from branch.models.errors import ArtifactIntegrityError

ROOT = Path(__file__).resolve().parents[2]
RELEASES = ROOT / "config" / "model_releases"
V1_RECORD = RELEASES / "mep_20260727_age_weighted_resnet50_v1.json"
V2_RECORD = RELEASES / "mep_20260727_age_weighted_resnet50_v1_historical_runtime_20261028.json"
V2_SCOPE = "canonical_historical_runtime_with_owner_approved_provenance_exception"
V2_KIND = "historical_runtime_reproduces_stored_outputs_class_r_not_bitwise"
V1_SCOPE = "canonical_stabilized_runtime_with_owner_approved_provenance_exception"
SAFE_KIND = "new_stabilized_runtime_not_historical_reproduction"
SUPERSEDED_SCOPE = "superseded_stabilized_runtime_selected_explicitly"


class _ConvBN(torch.nn.Module):
    """Small 64-channel network with one BatchNorm carrying non-trivial running statistics."""

    def __init__(self, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.conv = torch.nn.Conv2d(64, 4, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(4)
        self.head = torch.nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
            self.bn.running_mean.copy_(torch.randn(4, generator=generator))
            self.bn.running_var.copy_(torch.rand(4, generator=generator) + 0.5)
        self.eval()

    def forward(self, inputs):
        return self.head(torch.relu(self.bn(self.conv(inputs))))


class _FakeModel:
    def parameters(self):
        return [SimpleNamespace(numel=lambda: 148_035_073)]

    def to(self, device):
        return self

    def eval(self):
        return self


def _record(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_metadata(record: dict) -> dict:
    """checkpoint_metadata that load_age_artifact builds for ``record`` (mocked cache and model)."""
    from tests.age.test_portable import _age_manifest

    entry = SimpleNamespace(artifact_version="1.0.0", production_alias="age-default")
    verified = SimpleNamespace(
        manifest=_age_manifest(),
        sha256="1e50ef8bc74a8acbb1029c9166ce09497c62b689c525f0a3bf7d0f85bc726e95",
        manifest_sha256="4d02d71e9dbfe3dba2981b1a3dfc7b915a42b6124efb895e313e768987b980f7",
        path=Path("model.safetensors"),
    )
    promotion = SimpleNamespace(entry=entry, sha256="0" * 64, record=record)
    with patch("branch.age.portable.resolve_cached_artifact", return_value=(SimpleNamespace(entry=entry), verified)), \
         patch("branch.age.portable.load_promotion_record", return_value=promotion), \
         patch("branch.age.portable.HistoricalResNet50Scalar", return_value=_FakeModel()), \
         patch("branch.age.portable._strict_load"):
        predictor = load_age_artifact("age-default")
    return dict(predictor.checkpoint_metadata)


def _predictor(kind: str, model=None) -> AgePredictor:
    model = _ConvBN() if model is None else model
    if kind == "provisional":
        metadata = {
            "artifact_id": AGE_HISTORICAL_ARTIFACT_ID, "provisional": True, "promoted": False,
            "selection_scope": "internal_validation_only", "target_base": "unknown", "support_rule": "none",
            "calibration": {"support_temperature": 1.0, "age_temperature": 1.0, "support_threshold": 0.5},
        }
    else:
        metadata = _artifact_metadata(_record(V1_RECORD if kind == "v1" else V2_RECORD))
    return AgePredictor(model=model, device="cpu", config=historical_age_config(), checkpoint_metadata=metadata)


def _metadata(frame_count: int) -> AgeSequenceMetadata:
    return AgeSequenceMetadata(
        sequence_id="runtime-promotion-fixture",
        frame_indices=np.arange(frame_count),
        storage_axes="TYX",
        axis_assertion_verified=True,
        sampling_verified=False,
        registration_state="registered",
    )


def _uint32(array) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)


def _window(seed: int, size: int = 300) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, 256, size=(64, size, size)).astype(np.uint8)


class RuntimeResolutionTests(unittest.TestCase):
    def test_default_runtime_follows_the_release_record(self) -> None:
        provisional, v1, v2 = _predictor("provisional"), _predictor("v1"), _predictor("v2")
        self.assertEqual(default_age_runtime(provisional), SAFE_EVAL_RUNTIME_PROFILE)
        self.assertEqual(default_age_runtime(v1), SAFE_EVAL_RUNTIME_PROFILE)
        self.assertEqual(default_age_runtime(v2), HISTORICAL_RUNTIME_PROFILE)
        for predictor in (provisional, v1, v2):
            self.assertEqual(resolve_age_runtime(predictor), default_age_runtime(predictor))
            self.assertEqual(resolve_age_runtime(predictor, None), default_age_runtime(predictor))
            for explicit in (SAFE_EVAL_RUNTIME_PROFILE, HISTORICAL_RUNTIME_PROFILE):
                self.assertEqual(resolve_age_runtime(predictor, explicit), explicit)
            with self.assertRaisesRegex(ValueError, "Unknown AGE runtime"):
                resolve_age_runtime(predictor, "historical")
        self.assertFalse(runtime_is_promoted(provisional, SAFE_EVAL_RUNTIME_PROFILE))
        self.assertTrue(runtime_is_promoted(v1, SAFE_EVAL_RUNTIME_PROFILE))
        self.assertFalse(runtime_is_promoted(v1, HISTORICAL_RUNTIME_PROFILE))
        self.assertTrue(runtime_is_promoted(v2, HISTORICAL_RUNTIME_PROFILE))
        self.assertFalse(runtime_is_promoted(v2, SAFE_EVAL_RUNTIME_PROFILE))
        promoted_without_default = _predictor("v2")
        del promoted_without_default.checkpoint_metadata["default_runtime_profile"]
        self.assertEqual(default_age_runtime(promoted_without_default), SAFE_EVAL_RUNTIME_PROFILE)
        broken = _predictor("v2")
        broken.checkpoint_metadata["default_runtime_profile"] = "unknown_runtime"
        with self.assertRaises(ValueError):
            default_age_runtime(broken)

    def test_v2_default_equals_explicit_historical_runtime_bitwise_and_differs_from_safe(self) -> None:
        predictor = _predictor("v2")
        window = _window(21)
        default = predict_historical_age_scalar(window, predictor=predictor)
        historical = predict_historical_age_scalar(window, predictor=predictor, runtime=HISTORICAL_RUNTIME_PROFILE)
        safe = predict_historical_age_scalar(window, predictor=predictor, runtime=SAFE_EVAL_RUNTIME_PROFILE)
        self.assertEqual(default.shape, (300, 300))
        self.assertTrue(np.array_equal(_uint32(default), _uint32(historical)))
        self.assertFalse(np.array_equal(_uint32(default), _uint32(safe)))

    def test_explicit_safe_runtime_is_the_unchanged_literal_path(self) -> None:
        model = _ConvBN(3)
        v2 = _predictor("v2", model)
        v1 = _predictor("v1", model)
        window = _window(22)
        ours = predict_historical_age_scalar(window, predictor=v2, runtime=SAFE_EVAL_RUNTIME_PROFILE)
        normalized = legacy_window_max(window, v2.config.preprocessing)
        logits, _ = _predict_window_logits(
            v2.model, normalized, v2.config, "cpu", progress=None, should_cancel=None, completed_offset=0,
            total_units=tile_unit_count(1, 300, 300, v2.config.tiling), source_frame=63, phase="historical_release_inference",
        )
        self.assertTrue(np.array_equal(_uint32(ours), _uint32(logits["scalar"][0])))
        self.assertTrue(np.array_equal(_uint32(ours), _uint32(predict_historical_age_scalar(window, predictor=v1))))


class RuntimeManifestTests(unittest.TestCase):
    def _run(self, kind, runtime=None, frames=66):
        movie = np.random.RandomState(30).randint(0, 256, size=(frames, 20, 24)).astype(np.uint8)
        return estimate_age_movie(movie, predictor=_predictor(kind), metadata=_metadata(frames), runtime=runtime)

    def test_manifests_record_the_runtime_and_its_promotion(self) -> None:
        cases = {
            ("v2", None): (HISTORICAL_RUNTIME_PROFILE, True, True, V2_SCOPE, V2_KIND),
            ("v2", SAFE_EVAL_RUNTIME_PROFILE): (SAFE_EVAL_RUNTIME_PROFILE, False, None, SUPERSEDED_SCOPE, SAFE_KIND),
            ("v2", HISTORICAL_RUNTIME_PROFILE): (HISTORICAL_RUNTIME_PROFILE, True, True, V2_SCOPE, V2_KIND),
            ("v1", None): (SAFE_EVAL_RUNTIME_PROFILE, True, None, V1_SCOPE, SAFE_KIND),
            ("v1", HISTORICAL_RUNTIME_PROFILE): (HISTORICAL_RUNTIME_PROFILE, False, False, V1_SCOPE, SAFE_KIND),
            ("provisional", None): (SAFE_EVAL_RUNTIME_PROFILE, False, None, "internal_validation_only", None),
        }
        for (kind, runtime), (profile, promoted, block_promoted, scope, contract) in cases.items():
            with self.subTest(kind=kind, runtime=runtime):
                manifest = self._run(kind, runtime).run_manifest
                self.assertEqual(manifest["runtime_profile"], profile)
                self.assertIs(manifest["runtime_promoted"], promoted)
                if block_promoted is None:
                    self.assertNotIn("historical_runtime", manifest)
                else:
                    self.assertIs(manifest["historical_runtime"]["promoted"], block_promoted)
                self.assertEqual(manifest["checkpoint"]["selection_scope"], scope)
                self.assertEqual(manifest["checkpoint"]["runtime_contract_kind"], contract)
                if kind != "provisional":
                    self.assertIs(manifest["checkpoint"]["historical_numerical_equivalence"], False)

    def test_warnings_for_the_four_runtime_cases(self) -> None:
        v2_default = set(self._run("v2").warnings)
        self.assertIn("historical_runtime_batch_composition_dependent", v2_default)
        for absent in ("historical_runtime_not_promoted", "stabilized_runtime_not_historical_reproduction",
                       "safe_runtime_superseded_by_release_default"):
            self.assertNotIn(absent, v2_default)
        v2_safe = set(self._run("v2", SAFE_EVAL_RUNTIME_PROFILE).warnings)
        self.assertIn("safe_runtime_superseded_by_release_default", v2_safe)
        self.assertIn("stabilized_runtime_not_historical_reproduction", v2_safe)
        self.assertFalse({"historical_runtime_not_promoted", "historical_runtime_batch_composition_dependent"} & v2_safe)
        v1_default = set(self._run("v1").warnings)
        self.assertIn("stabilized_runtime_not_historical_reproduction", v1_default)
        self.assertFalse({"safe_runtime_superseded_by_release_default", "historical_runtime_not_promoted",
                          "historical_runtime_batch_composition_dependent"} & v1_default)
        v1_historical = set(self._run("v1", HISTORICAL_RUNTIME_PROFILE).warnings)
        self.assertTrue({"historical_runtime_not_promoted", "historical_runtime_batch_composition_dependent"} <= v1_historical)
        self.assertFalse({"stabilized_runtime_not_historical_reproduction", "safe_runtime_superseded_by_release_default"} & v1_historical)
        common = {"artificial_target_base_unknown", "newborn_support_not_verified", "incomplete_historical_reference_set",
                  "sampling_contiguity_asserted_not_verified", "scalar_legacy_one_based_display_conversion_is_diagnostic"}
        for warnings in (v2_default, v2_safe, v1_default, v1_historical):
            self.assertTrue(common <= warnings)

    def test_reverse_runs_and_stability_is_refused_under_the_v2_default(self) -> None:
        predictor = _predictor("v2")
        movie = np.random.RandomState(31).randint(0, 256, size=(127, 8, 8)).astype(np.uint8)
        # Reverse survival runs under the promoted default since 2026-12-10, with a warning
        # that the validation of this runtime covered forward age only.
        for runtime in (None, HISTORICAL_RUNTIME_PROFILE):
            reverse = estimate_age_movie(movie, predictor=predictor, metadata=_metadata(127), include_reverse=True,
                                         runtime=runtime)
            self.assertIsNotNone(reverse.reverse_survival)
            self.assertIsNone(reverse.stability)
            self.assertEqual(reverse.run_manifest["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
            self.assertIn("historical_runtime_reverse_not_covered_by_validation", reverse.warnings)
        stability = historical_age_config().to_dict()
        stability["inference"].update({"include_reverse": True, "include_stability": True})
        with self.assertRaises(ValueError) as caught:
            estimate_age_movie(movie, predictor=predictor, metadata=_metadata(127), config=AgeConfig.from_dict(stability))
        self.assertEqual(str(caught.exception), DEFAULT_RUNTIME_STABILITY_REFUSAL)
        with self.assertRaisesRegex(ValueError, "^the historical runtime does not compute the stability field$"):
            estimate_age_movie(movie, predictor=predictor, metadata=_metadata(127), config=AgeConfig.from_dict(stability),
                               runtime=HISTORICAL_RUNTIME_PROFILE)
        result = estimate_age_movie(movie, predictor=predictor, metadata=_metadata(127), config=AgeConfig.from_dict(stability),
                                    runtime=SAFE_EVAL_RUNTIME_PROFILE)
        self.assertIsNotNone(result.reverse_survival)
        self.assertIsNotNone(result.stability)
        self.assertEqual(result.run_manifest["runtime_profile"], SAFE_EVAL_RUNTIME_PROFILE)

    def test_evaluation_reports_the_runtime_of_each_result(self) -> None:
        results = {"hist": self._run("v2"), "safe": self._run("v2", SAFE_EVAL_RUNTIME_PROFILE)}
        legacy_manifest = dict(results["safe"].run_manifest)
        legacy_manifest.pop("runtime_profile")
        legacy_manifest.pop("runtime_promoted")
        results["legacy"] = dataclasses.replace(results["safe"], run_manifest=legacy_manifest)
        expected = {"hist": (HISTORICAL_RUNTIME_PROFILE, True, True), "safe": (SAFE_EVAL_RUNTIME_PROFILE, True, False),
                    "legacy": (SAFE_EVAL_RUNTIME_PROFILE, False, None)}
        for label, result in results.items():
            with self.subTest(label=label):
                shape = result.age_frames.shape
                truth = np.full(shape, 3.0, dtype=np.float32)
                report = evaluate_age_result(result, truth, np.ones(shape, dtype=bool))
                status = report["checkpoint_status"]
                profile, recorded, promoted = expected[label]
                self.assertEqual(status["runtime_profile"], profile)
                self.assertIs(status["runtime_profile_recorded"], recorded)
                self.assertIs(status["runtime_promoted"], promoted)
        self.assertEqual(
            evaluate_age_result(results["safe"], np.zeros(results["safe"].age_frames.shape, dtype=np.float32),
                                np.ones(results["safe"].age_frames.shape, dtype=bool))["checkpoint_status"]["selection_scope"],
            SUPERSEDED_SCOPE,
        )


class ArtifactMetadataTests(unittest.TestCase):
    def test_v1_and_v2_records_set_the_runtime_metadata(self) -> None:
        v1 = _artifact_metadata(_record(V1_RECORD))
        self.assertEqual(v1["default_runtime_profile"], SAFE_EVAL_RUNTIME_PROFILE)
        self.assertEqual(v1["release_schema_version"], "branch.age-model-promotion/v1")
        self.assertEqual(v1["selection_scope"], V1_SCOPE)
        self.assertEqual(v1["runtime_contract_kind"], SAFE_KIND)
        self.assertIs(v1["historical_numerical_equivalence"], False)
        self.assertIs(v1["owner_approved_historical_non_equivalence"], True)
        self.assertFalse(any(key.startswith("superseded_") for key in v1))
        v2 = _artifact_metadata(_record(V2_RECORD))
        self.assertEqual(v2["default_runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
        self.assertEqual(v2["release_schema_version"], "branch.age-model-promotion/v2")
        self.assertEqual(v2["selection_scope"], V2_SCOPE)
        self.assertEqual(v2["runtime_contract_kind"], V2_KIND)
        self.assertIs(v2["historical_numerical_equivalence"], False)
        self.assertIs(v2["owner_approved_historical_non_equivalence"], True)
        self.assertEqual(v2["superseded_runtime_profile"], SAFE_EVAL_RUNTIME_PROFILE)
        self.assertEqual(v2["superseded_selection_scope"], SUPERSEDED_SCOPE)
        self.assertEqual(v2["superseded_runtime_contract_kind"], SAFE_KIND)
        self.assertIs(v2["superseded_historical_numerical_equivalence"], False)
        self.assertEqual(v2["historical_reference_valid_case_count"], 31)
        self.assertEqual(v2["historical_reference_expected_case_count"], 33)

    def test_a_wrong_runtime_hash_or_an_unknown_schema_is_refused(self) -> None:
        wrong = _record(V2_RECORD)
        wrong["inference_contract"]["runtime_config_sha256"] = "0" * 64
        with self.assertRaisesRegex(ArtifactIntegrityError, "runtime_config_sha256"):
            _artifact_metadata(wrong)
        unknown = _record(V2_RECORD)
        unknown["schema_version"] = "branch.age-model-promotion/v9"
        with self.assertRaisesRegex(ArtifactIntegrityError, "Unsupported AGE release record schema"):
            _artifact_metadata(unknown)

    def test_the_live_v2_contract_is_the_locked_historical_runtime_config(self) -> None:
        contract = _record(V2_RECORD)["inference_contract"]
        settings = HistoricalRuntimeConfig()
        self.assertEqual(contract["runtime_config_sha256"], settings.sha256)
        self.assertEqual(contract["runtime_config_class"], "branch.age.config.HistoricalRuntimeConfig")
        self.assertEqual(contract["runtime_profile"], settings.profile)
        self.assertEqual(contract["tile_size_px"], settings.tile_size)
        self.assertEqual(contract["margin_px"], settings.margin)
        self.assertEqual(contract["stitching_coefficient"], settings.blend_coefficient)
        self.assertEqual(contract["tile_batch_size"], settings.tile_batch_size)
        self.assertEqual(contract["batchnorm"], settings.batchnorm)
        self.assertEqual(contract["padding"], settings.padding)
        self.assertEqual(contract["normalization"], settings.normalization)
        self.assertEqual(contract["stitching"], settings.stitching)
        self.assertIs(contract["dummy_forward"], settings.dummy_forward)
        self.assertEqual(contract["temporal_directions"], ["forward"])


class CommandLineRuntimeTests(unittest.TestCase):
    def _main(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        code = None
        with patch("branch.age.cli.load_age_artifact", return_value=_predictor("v2")):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    code = main(arguments)
                except SystemExit as exit_:
                    code = exit_.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_the_cli_runs_the_release_default_and_states_the_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            tifffile.imwrite(str(movie), np.random.RandomState(32).randint(0, 256, size=(64, 8, 8)).astype(np.uint8),
                             metadata={"axes": "QYX"})
            base = ["infer", str(movie), "--artifact", "age-default", "--axes", "TYX"]
            code, out, _ = self._main(base + ["--output", str(root / "default")])
            self.assertEqual(code, 0)
            manifest = json.loads((root / "default" / "run_manifest.json").read_text(encoding="utf-8"))
            response = json.loads(out)
            self.assertEqual((manifest["runtime_profile"], manifest["runtime_promoted"]), (HISTORICAL_RUNTIME_PROFILE, True))
            self.assertIs(manifest["historical_runtime"]["promoted"], True)
            self.assertEqual((response["runtime_profile"], response["runtime_promoted"]), (HISTORICAL_RUNTIME_PROFILE, True))
            code, out, _ = self._main(base + ["--runtime", SAFE_EVAL_RUNTIME_PROFILE, "--output", str(root / "safe")])
            self.assertEqual(code, 0)
            manifest = json.loads((root / "safe" / "run_manifest.json").read_text(encoding="utf-8"))
            response = json.loads(out)
            self.assertEqual((manifest["runtime_profile"], manifest["runtime_promoted"]), (SAFE_EVAL_RUNTIME_PROFILE, False))
            self.assertNotIn("historical_runtime", manifest)
            self.assertEqual(manifest["checkpoint"]["selection_scope"], SUPERSEDED_SCOPE)
            self.assertEqual(manifest["checkpoint"]["runtime_contract_kind"], SAFE_KIND)
            self.assertIn("safe_runtime_superseded_by_release_default", manifest["warnings"] if "warnings" in manifest else response["warnings"])
            self.assertEqual((response["runtime_profile"], response["runtime_promoted"]), (SAFE_EVAL_RUNTIME_PROFILE, False))
            code, _, err = self._main(base + ["--stability", "--output", str(root / "refused")])
            self.assertEqual(code, 2)
            self.assertIn(DEFAULT_RUNTIME_STABILITY_REFUSAL, err)
            self.assertFalse((root / "refused").exists())
            code, out, _ = self._main(base + ["--reverse", "--output", str(root / "reverse")])
            self.assertEqual(code, 0)
            manifest = json.loads((root / "reverse" / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((manifest["runtime_profile"], manifest["runtime_promoted"]), (HISTORICAL_RUNTIME_PROFILE, True))
            self.assertEqual(manifest["reverse_survival"]["kind"], "reverse_survival")
            self.assertIn("historical_runtime_reverse_not_covered_by_validation", json.loads(out)["warnings"])


if __name__ == "__main__":
    unittest.main()
