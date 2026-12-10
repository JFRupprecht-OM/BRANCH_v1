from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from branch.models.errors import RegistryError
from branch.models.promotion import load_promotion_record
from branch.models.registry import load_registry


class PromotionRecordTests(unittest.TestCase):
    def test_live_registry_has_canonical_seg_bud_soma_and_age_aliases_without_urls(self) -> None:
        registry = load_registry()
        membrane = registry.get("seg-default")
        soma = registry.get("seg-soma-default")
        age = registry.get("age-default")
        bud = registry.get("bud-default")
        self.assertEqual(membrane.role, "skeleton_segmentation")
        self.assertEqual(soma.role, "soma_segmentation")
        self.assertTrue(membrane.scientifically_promoted)
        self.assertTrue(soma.scientifically_promoted)
        self.assertEqual(age.role, "age_estimation")
        self.assertTrue(age.scientifically_promoted)
        self.assertEqual(bud.role, "historical_bud_detection")
        self.assertTrue(bud.scientifically_promoted)
        self.assertIsNone(membrane.url)
        self.assertIsNone(soma.url)
        self.assertIsNone(age.url)
        self.assertIsNone(bud.url)

    def test_canonical_seg_record_preserves_release_contract_and_limitations(self) -> None:
        promotion = load_promotion_record("seg-default")
        record = promotion.record
        self.assertEqual(
            promotion.entry.artifact_id,
            "mep_20260727_seg_skeleton_resnet50_v1",
        )
        self.assertEqual(
            record["artifact"]["sha256"],
            "2f8992ad245f9dbbc819e4ae7c45669b1e62d01ede4bcb09a901de608759b2a2",
        )
        self.assertEqual(
            record["provenance"]["source_checkpoint_sha256"],
            "cb89e319f4ec7482f1ca420a119c6ba40697fe5cb3dadea8e3a49628b5075a5f",
        )
        inference = record["inference_contract"]
        self.assertEqual(inference["preprocessing_profile"], "legacy_divide_255_v1")
        self.assertEqual(inference["normalization_divisor"], 255)
        self.assertFalse(inference["sample_max_normalization"])
        self.assertEqual(inference["threshold"], 0.3)
        self.assertEqual(inference["margin_px"], 40)

        gate = record["functional_gate"]
        self.assertEqual(gate["passing_case_count"], 34)
        self.assertEqual(gate["case_count"], 34)
        self.assertLessEqual(
            gate["maximum_case_difference_fraction"],
            gate["maximum_allowed_difference_fraction"],
        )
        self.assertEqual(gate["provenance_outliers"]["count"], 19)
        self.assertFalse(gate["provenance_outliers"]["per_case_margin_selection"])
        self.assertFalse(gate["provenance_outliers"]["diagnostic_used_for_acceptance"])

        parity = record["historical_float_parity"]
        self.assertFalse(parity["achieved"])
        self.assertTrue(parity["accepted_limitation"])
        self.assertEqual(parity["locked_rtol"], 1e-5)
        self.assertEqual(parity["locked_atol"], 1e-6)
        self.assertIsNone(record["publication"]["url"])
        self.assertEqual(record["publication"]["remote_publication"], "owner_blocked")

    def test_canonical_2025_soma_record_preserves_pipeline_and_validation_limits(self) -> None:
        promotion = load_promotion_record("seg-soma-default")
        record = promotion.record
        self.assertEqual(
            promotion.entry.artifact_id,
            "mep_20260727_seg_soma_2025_resnet50_v1",
        )
        self.assertEqual(
            record["artifact"]["sha256"],
            "06a3428557d8f472117f392e2e60bf8d01597b067e1ecd96785b5aa86cd76f40",
        )
        self.assertEqual(
            record["provenance"]["source_checkpoint_sha256"],
            "e8f55ff0495972df2a8f47ed1c732aca1a16c7383d768377def5107f39fbde66",
        )
        inference = record["inference_contract"]
        self.assertEqual(
            inference["movie_preprocessing_profile"],
            "legacy_per_frame_sample_max_v1",
        )
        self.assertTrue(inference["sample_max_normalization"])
        self.assertEqual(inference["rescale_factor"], 0.33)
        self.assertEqual(inference["margin_px"], 128)
        postprocessing = record["postprocessing_contract"]
        self.assertEqual(postprocessing["threshold"], 0.25)
        self.assertEqual(postprocessing["comparison"], "greater_than_or_equal")
        self.assertEqual(postprocessing["connectivity"], 2)
        validation = record["validation"]
        self.assertEqual(validation["postprocessed_mask_exact_case_count"], 94)
        self.assertEqual(validation["case_count"], 98)
        self.assertEqual(validation["portable_true_soma_retained_cases"], 80)
        self.assertEqual(validation["cases_with_class_3_truth"], 82)
        self.assertLess(
            validation["postprocessed_off_truth_components"],
            validation["raw_off_truth_components"],
        )
        self.assertFalse(validation["frozen_reference_model_assets_complete"])
        self.assertFalse(validation["frozen_reference_same_model"])
        self.assertIsNone(record["publication"]["url"])
        self.assertGreaterEqual(len(record["remaining_risks"]), 5)

    def test_canonical_age_record_promotes_the_historical_runtime(self) -> None:
        promotion = load_promotion_record("age-default")
        record = promotion.record
        self.assertEqual(
            promotion.entry.artifact_id,
            "mep_20260727_age_weighted_resnet50_v1",
        )
        self.assertEqual(record["schema_version"], "branch.age-model-promotion/v2")
        self.assertEqual(
            record["artifact"]["sha256"],
            "1e50ef8bc74a8acbb1029c9166ce09497c62b689c525f0a3bf7d0f85bc726e95",
        )
        self.assertEqual(
            record["provenance"]["source_checkpoint_sha256"],
            "a9aba9ed5de8256c9bfa9615f7c79d8459918d1586a23008999763ba1e5ae53d",
        )
        self.assertEqual(
            record["canonical"]["decision"],
            "promote_historical_runtime_with_documented_provenance_exception",
        )
        inference = record["inference_contract"]
        self.assertEqual(inference["runtime_profile"], "historical_train_bn_b1_v1")
        self.assertEqual(
            inference["runtime_config_sha256"],
            "785f7f1a96580ac7a812b5d448e58f796d98b59b85d4443b06c968a572f180f7",
        )
        self.assertEqual(inference["temporal_directions"], ["forward"])
        self.assertEqual(inference["validated_device"], "cuda")
        historical = record["historical_reference_validation"]
        self.assertEqual(historical["valid_current_epoch_case_count"], 31)
        self.assertEqual(historical["expected_case_count"], 33)
        self.assertEqual(historical["missing_case_count"], 2)
        self.assertFalse(historical["generated_replacement_references"])
        self.assertFalse(historical["exact_historical_reproduction"])
        self.assertTrue(historical["owner_approved_provenance_exception"])
        runtime = record["historical_runtime_validation"]
        self.assertEqual(runtime["class"], "R")
        self.assertEqual(
            runtime["contract_kind"],
            "historical_runtime_reproduces_stored_outputs_class_r_not_bitwise",
        )
        self.assertFalse(runtime["historical_numerical_equivalence_claimed"])
        self.assertFalse(runtime["locked_tolerance_allclose"])
        self.assertTrue(runtime["owner_approved_despite_non_bitwise_reproduction"])
        self.assertEqual(
            runtime["validation_run_manifest_id"],
            promotion.entry.validation_run_manifest_id,
        )
        superseded = record["superseded_release"]
        self.assertEqual(superseded["runtime_profile"], "safe_eval_minimal_cover_v1")
        self.assertEqual(
            superseded["release_record_sha256"],
            "0d0c5972695d5272de3d6984a913ff879d29e2cbdcae81791fdac7c272a2b874",
        )
        self.assertEqual(
            superseded["contract_kind"],
            "new_stabilized_runtime_not_historical_reproduction",
        )
        self.assertFalse(superseded["historical_numerical_equivalence_claimed"])
        self.assertIsNone(record["publication"]["url"])

    def test_canonical_bud_record_preserves_failed_gate_and_owner_exception(self) -> None:
        promotion = load_promotion_record("bud-default")
        record = promotion.record
        self.assertEqual(
            promotion.entry.artifact_id,
            "mep_20260727_bud_historical_resnet50_v1",
        )
        self.assertEqual(
            record["artifact"]["sha256"],
            "e6cff3074fc6b27241e915a3e3927ba3ab2991824a4c4e362847363d4e0bbdd5",
        )
        inference = record["inference_contract"]
        self.assertEqual(inference["model_mode"], "eval")
        self.assertEqual(inference["runtime_profile"], "safe_eval_legacy_stitch_v1")
        self.assertFalse(inference["skeleton_dependency"])
        gate = record["functional_gate_exception"]
        self.assertFalse(gate["functional_gate_passed"])
        self.assertFalse(gate["historical_numerical_equivalence_claimed"])
        self.assertTrue(gate["owner_approved_despite_failed_gate"])
        self.assertAlmostEqual(
            gate["reference_biological_f1"],
            0.8080133555926544,
        )
        self.assertAlmostEqual(
            gate["candidate_biological_f1"],
            0.8076923076923077,
        )
        self.assertEqual(gate["lost_previously_detected_true_components"], 22)
        self.assertEqual(gate["new_false_positive_components"], 17)
        self.assertEqual(gate["changed_biological_case_count"], 20)
        self.assertIsNone(record["publication"]["url"])

    def test_release_record_bytes_are_registry_hash_pinned(self) -> None:
        root = Path(__file__).resolve().parents[2]
        source_registry = json.loads(
            (root / "config" / "model_registry.json").read_text(encoding="utf-8")
        )
        source_record = json.loads(
            (
                root
                / "config"
                / "model_releases"
                / "mep_20260727_seg_skeleton_resnet50_v1.json"
            ).read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            source_registry["artifacts"][0]["release_record"] = "tampered.json"
            (temporary / "registry.json").write_text(
                json.dumps(source_registry, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            source_record["inference_contract"]["threshold"] = 0.4
            (temporary / "tampered.json").write_text(
                json.dumps(source_record, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RegistryError, "SHA-256 mismatch"):
                load_promotion_record(
                    "seg-default",
                    registry_path=temporary / "registry.json",
                )


if __name__ == "__main__":
    unittest.main()
