"""Hash-pinned scientific-promotion records attached to registry aliases."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any, Mapping, Optional, Union

from .errors import RegistryError
from .registry import ModelRegistry, RegistryEntry, load_registry

BUD_PROMOTION_SCHEMA = 'branch.bud-model-promotion/v1'

PathLike = Union[str, Path]
PROMOTION_SCHEMA = "branch.model-promotion/v1"
SOMA_PROMOTION_SCHEMA = "branch.soma-model-promotion/v1"
AGE_PROMOTION_SCHEMA = "branch.age-model-promotion/v1"
AGE_PROMOTION_SCHEMA_V2 = "branch.age-model-promotion/v2"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")

_TOP_FIELDS = frozenset(
    {
        "schema_version",
        "artifact",
        "canonical",
        "provenance",
        "conversion",
        "inference_contract",
        "functional_gate",
        "historical_float_parity",
        "publication",
        "authorization",
    }
)
_ARTIFACT_FIELDS = frozenset(
    {
        "artifact_id",
        "artifact_version",
        "module",
        "role",
        "architecture_profile",
        "byte_size",
        "sha256",
        "manifest_sha256",
    }
)
_CANONICAL_FIELDS = frozenset(
    {"production_alias", "scientifically_promoted", "decision"}
)
_PROVENANCE_FIELDS = frozenset(
    {
        "delivery_id",
        "source_checkpoint_path",
        "source_checkpoint_sha256",
        "source_checkpoint_byte_size",
        "retained_source_archive_id",
        "duplicate_paths",
        "source_snapshot_path",
        "source_snapshot_sha256",
    }
)
_CONVERSION_FIELDS = frozenset(
    {
        "run_id",
        "converter_commit",
        "isolation_image_digest",
        "embedded_recipe_sha256",
        "corrected_recipe_path",
        "corrected_recipe_sha256",
        "correction_commit",
        "exact_tensor_integrity",
        "strict_loading_parity",
        "portable_format",
        "legacy_deserialization_in_production",
    }
)
_INFERENCE_FIELDS = frozenset(
    {
        "preprocessing_profile",
        "normalization_divisor",
        "sample_max_normalization",
        "input_contract",
        "output_contract",
        "tiling_profile",
        "crop_size_px",
        "margin_px",
        "stitching_coefficient",
        "batch_size",
        "threshold",
        "supported_devices",
    }
)
_FUNCTIONAL_FIELDS = frozenset(
    {
        "decision",
        "metric",
        "audit_id",
        "audit_sha256",
        "fixture_set_id",
        "fixture_set_sha256",
        "case_count",
        "passing_case_count",
        "exactly_identical_mask_count",
        "maximum_allowed_difference_fraction",
        "aggregate_difference_fraction",
        "maximum_case_difference_fraction",
        "aggregate_dice",
        "aggregate_iou",
        "fraction_changed_within_one_pixel",
        "downstream_assessment",
        "provenance_outliers",
    }
)
_OUTLIER_FIELDS = frozenset(
    {
        "classification",
        "diagnostic_id",
        "diagnostic_sha256",
        "count",
        "case_ids",
        "canonical_margin_px",
        "diagnostic_margin_px",
        "diagnostic_used_for_acceptance",
        "per_case_margin_selection",
        "diagnostic_maximum_difference_fraction",
        "diagnostic_maximum_unmatched_skeleton_component_area",
        "substantial_structures_after_diagnostic",
    }
)
_FLOAT_FIELDS = frozenset(
    {
        "achieved",
        "locked_rtol",
        "locked_atol",
        "maximum_absolute_discrepancy",
        "mean_absolute_discrepancy",
        "accepted_limitation",
        "statement",
    }
)
_PUBLICATION_FIELDS = frozenset(
    {
        "local_cache_supported",
        "cache_resolution",
        "checksum_verification",
        "remote_publication",
        "url",
        "allowed_redirect_hosts",
        "missing_requirements",
        "fetch_command",
    }
)
_AUTHORIZATION_FIELDS = frozenset(
    {"authorization_id", "principal", "decision_date", "evidence"}
)

_SOMA_TOP_FIELDS = frozenset(
    {
        "schema_version",
        "artifact",
        "canonical",
        "provenance",
        "conversion",
        "model_contract",
        "inference_contract",
        "postprocessing_contract",
        "validation",
        "publication",
        "authorization",
        "remaining_risks",
    }
)
_SOMA_PROVENANCE_FIELDS = frozenset(
    {
        "delivery_id",
        "source_checkpoint_path",
        "source_checkpoint_sha256",
        "source_checkpoint_byte_size",
        "retained_source_archive_id",
        "architecture_source",
        "training_source",
        "inference_source",
        "postprocessing_source",
        "source_linkage",
    }
)
_SOMA_SOURCE_FIELDS = frozenset({"path", "sha256"})
_SOMA_CONVERSION_FIELDS = frozenset(
    {
        "run_id",
        "converter_commit",
        "isolation_image_digest",
        "recipe_path",
        "recipe_sha256",
        "exact_tensor_integrity",
        "strict_loading_parity",
        "portable_format",
        "legacy_deserialization_in_production",
        "embedded_lifecycle_status",
    }
)
_SOMA_MODEL_FIELDS = frozenset(
    {
        "architecture_profile",
        "parameter_count",
        "state_entry_count",
        "input_channels",
        "output_channels",
        "output_activation",
        "output_structure",
        "float_dtype",
        "temporal_history",
    }
)
_SOMA_INFERENCE_FIELDS = frozenset(
    {
        "input_contract",
        "input_role",
        "movie_preprocessing_profile",
        "training_reference_preprocessing",
        "sample_max_normalization",
        "rescale_factor",
        "resize_order",
        "crop_size_px",
        "margin_px",
        "stitching_coefficient",
        "batch_size",
        "output_contract",
        "retained_training_reference_shape",
        "supported_devices",
    }
)
_SOMA_POSTPROCESSING_FIELDS = frozenset(
    {
        "threshold",
        "comparison",
        "connectivity",
        "selection_rule",
        "empty_later_frame",
        "empty_first_frame",
        "raw_probability_preserved",
    }
)
_SOMA_VALIDATION_FIELDS = frozenset(
    {
        "producer_audit_id",
        "producer_audit_sha256",
        "case_count",
        "reference_scope",
        "raw_exact_case_count",
        "maximum_absolute_discrepancy",
        "mean_of_case_mean_absolute_discrepancies",
        "threshold",
        "raw_mask_exact_case_count",
        "postprocessed_mask_exact_case_count",
        "postprocessed_changed_pixels",
        "postprocessed_maximum_difference_fraction",
        "postprocessed_aggregate_difference_fraction",
        "postprocessed_aggregate_dice",
        "postprocessed_aggregate_iou",
        "postprocessed_minimum_dice",
        "postprocessed_minimum_iou",
        "cases_with_class_3_truth",
        "reference_true_soma_retained_cases",
        "portable_true_soma_retained_cases",
        "raw_off_truth_components",
        "postprocessed_off_truth_components",
        "frozen_identity_probe_id",
        "frozen_identity_probe_sha256",
        "frozen_reference_model_assets_complete",
        "frozen_reference_same_model",
        "frozen_reference_frame_count",
        "frozen_postprocessed_dice",
        "frozen_postprocessed_iou",
        "conclusion",
    }
)

_AGE_TOP_FIELDS = frozenset(
    {
        "schema_version",
        "artifact",
        "canonical",
        "provenance",
        "conversion",
        "model_contract",
        "inference_contract",
        "historical_reference_validation",
        "stabilized_runtime_validation",
        "publication",
        "authorization",
        "remaining_risks",
    }
)
_AGE_PROVENANCE_FIELDS = frozenset(
    {
        "delivery_id",
        "source_checkpoint_path",
        "source_checkpoint_sha256",
        "source_checkpoint_byte_size",
        "retained_source_archive_id",
        "source_snapshot_path",
        "source_snapshot_sha256",
        "parameter_record_path",
        "parameter_record_sha256",
    }
)
_AGE_CONVERSION_FIELDS = frozenset(
    {
        "run_id",
        "converter_commit",
        "isolation_image_digest",
        "recipe_path",
        "recipe_sha256",
        "exact_tensor_integrity",
        "strict_loading_parity",
        "portable_format",
        "legacy_deserialization_in_production",
        "embedded_lifecycle_status",
    }
)
_AGE_MODEL_FIELDS = frozenset(
    {
        "architecture_profile",
        "parameter_count",
        "state_entry_count",
        "input_channels",
        "output_channels",
        "output_activation",
        "output_structure",
        "float_dtype",
        "temporal_history",
    }
)
_AGE_INFERENCE_FIELDS = frozenset(
    {
        "runtime_profile",
        "model_mode",
        "input_contract",
        "preprocessing_profile",
        "tiling_profile",
        "tile_size_px",
        "overlap_px",
        "stitching_coefficient",
        "batch_size",
        "padding",
        "alignment_profile",
        "output_contract",
        "supported_devices",
    }
)
_AGE_HISTORICAL_VALIDATION_FIELDS = frozenset(
    {
        "expected_case_count",
        "valid_current_epoch_case_count",
        "missing_case_count",
        "missing_case_ids",
        "excluded_stale_directories",
        "current_duplicate_directories",
        "coverage_audit_id",
        "coverage_audit_sha256",
        "transfer_audit_id",
        "transfer_audit_sha256",
        "generated_replacement_references",
        "exact_historical_reproduction",
        "locked_rtol",
        "locked_atol",
        "safe_runtime_first_case_maximum_absolute_discrepancy",
        "safe_runtime_first_case_mean_absolute_discrepancy",
        "historical_tester_first_case_maximum_absolute_discrepancy",
        "historical_tester_first_case_mean_absolute_discrepancy",
        "delivered_33_case_metric",
        "delivered_metric_recomputable_from_retained_references",
        "owner_approved_provenance_exception",
        "conclusion",
    }
)
_AGE_STABILIZED_VALIDATION_FIELDS = frozenset(
    {
        "contract_kind",
        "exact_tensor_integrity",
        "strict_same_runtime_loading_parity",
        "model_mode",
        "preprocessing_profile",
        "tiling_profile",
        "historical_numerical_equivalence_claimed",
        "legacy_deserialization_in_production",
        "owner_approved_despite_material_non_equivalence",
    }
)

# AGE release record schema v2 (2026-10-28): the historical runtime historical_train_bn_b1_v1 of the unchanged
# weights is the default runtime of age-default. The values below are the exact locked content of
# config/model_releases/mep_20260727_age_weighted_resnet50_v1_historical_runtime_20261028.json. branch.models never
# imports branch.age, so the HistoricalRuntimeConfig hash is recorded here and cross-checked by branch.age.portable.
_AGE_V2_TOP_FIELDS = frozenset(
    {
        "artifact",
        "authorization",
        "canonical",
        "conversion",
        "historical_reference_validation",
        "historical_runtime_validation",
        "inference_contract",
        "known_limits",
        "model_contract",
        "provenance",
        "publication",
        "remaining_risks",
        "schema_version",
        "superseded_release",
    }
)
_AGE_V2_INFERENCE_FIELDS = frozenset(
    {
        "alignment_profile",
        "batchnorm",
        "dummy_forward",
        "input_contract",
        "margin_px",
        "model_mode",
        "normalization",
        "output_contract",
        "padding",
        "runtime_config_class",
        "runtime_config_sha256",
        "runtime_profile",
        "stitching",
        "stitching_coefficient",
        "supported_devices",
        "temporal_directions",
        "tile_batch_size",
        "tile_size_px",
        "tiling",
        "validated_device",
        "value_sources",
    }
)
_AGE_V2_VALUE_SOURCE_FIELDS = frozenset(
    {
        "batchnorm",
        "dummy_forward",
        "margin_px",
        "normalization",
        "padding",
        "runtime_profile",
        "stitching",
        "stitching_coefficient",
        "tile_batch_size",
        "tile_size_px",
    }
)
_AGE_V2_HISTORICAL_RUNTIME_FIELDS = frozenset(
    {
        "a1_report_sha256",
        "a1_run_id",
        "absolute_difference_to_p1",
        "age_hr_checksums_sha256",
        "age_hr_report_sha256",
        "age_hr_run_id",
        "age_hr_spec_sha256",
        "age_rt_checksums_sha256",
        "age_rt_go_sha256",
        "age_rt_lead_notes_sha256",
        "age_rt_owner_ruling",
        "age_rt_report_sha256",
        "age_rt_run_id",
        "age_rt_spec_sha256",
        "age_rt_verdict",
        "bitwise_identical_to_age_hr_e3",
        "class",
        "class_definition",
        "code_commit",
        "code_review_sha256",
        "contract_kind",
        "historical_numerical_equivalence_claimed",
        "historical_runtime_age_category_mae",
        "locked_tolerance_allclose",
        "metric_of_record",
        "movie_count",
        "movies_passing_all_sub_criteria",
        "owner_approved_despite_non_bitwise_reproduction",
        "p1_age_category_mae",
        "platform",
        "repeat_bitwise_identical",
        "safe_runtime_age_category_mae",
        "safe_runtime_unchanged_bitwise",
        "synthetic_public_runtime_cuda_max_abs",
        "synthetic_public_runtime_cuda_mean_abs",
        "synthetic_tester_recipe_cpu_max_abs",
        "synthetic_tester_recipe_cpu_mean_abs",
        "synthetic_tester_recipe_cuda_max_abs",
        "synthetic_tester_recipe_cuda_mean_abs",
        "truth_source",
        "validation_run_manifest_id",
        "voxels_compared",
        "voxels_differing_from_age_hr_e3",
    }
)
_AGE_V2_SUPERSEDED_FIELDS = frozenset(
    {
        "authorization_id",
        "contract_kind",
        "historical_numerical_equivalence_claimed",
        "release_record",
        "release_record_sha256",
        "runtime_profile",
        "selection_scope",
        "status",
        "validation_run_manifest_id",
    }
)
_AGE_V2_KNOWN_LIMIT_FIELDS = frozenset(
    {
        "review_finding_1_refusal_test",
        "review_finding_2_shared_predictor_concurrency",
        "review_finding_3_normalization_dtype",
    }
)
_AGE_V2_DECISION = "promote_historical_runtime_with_documented_provenance_exception"
_AGE_V2_AUTHORIZATION_ID = "owner-age-historical-runtime-promotion-20261028-v1"
_AGE_V2_DECISION_DATE = "2026-10-28"
_AGE_V2_PROVENANCE = {
    "delivery_id": "mep_20260727_delivery",
    "parameter_record_path": "0000Neurons_Expce/age_estimation_64_mse_mask_last_frame_only_weighted/param.json",
    "parameter_record_sha256": "f77d7af23acec047abaf50f1714cb17f95e03a8b46532198d224f97e9e7eaf91",
    "retained_source_archive_id": "mep_20260727_repository_local_v1",
    "source_checkpoint_byte_size": 1778015770,
    "source_checkpoint_path": "0000Neurons_Expce/age_estimation_64_mse_mask_last_frame_only_weighted/states_dicts.pth",
    "source_checkpoint_sha256": "a9aba9ed5de8256c9bfa9615f7c79d8459918d1586a23008999763ba1e5ae53d",
    "source_snapshot_path": "0000Neurons_Code/unet_segmentation_public/models/unet_resnet.py",
    "source_snapshot_sha256": "46e88695f804ca3f6bfbe00d46e4c03e4409a0918920e871aae984a724566866",
}
_AGE_V2_CONVERSION = {
    "converter_commit": "0e0041bcc3aa0c5ad75dc7444448dc0a65554bd1",
    "embedded_lifecycle_status": "provisional_internal_validation_only",
    "exact_tensor_integrity": True,
    "isolation_image_digest": "sha256:7f1e564aaf087b74d2e0d0abf6a5e7ba058228cf9f326e39ed6f4d3174829591",
    "legacy_deserialization_in_production": False,
    "portable_format": "safetensors",
    "recipe_path": "tools/legacy_model_conversion/recipes/mep_20260727_age_weighted_resnet50_v1.json",
    "recipe_sha256": "035d3af78e9e8f18fb1fdb43b5f8ee970aa7bdcc9b5eb2f05e25cf01a6d20f63",
    "run_id": "age-weighted-20260729-001",
    "strict_loading_parity": True,
}
_AGE_V2_MODEL_CONTRACT = {
    "architecture_profile": "age_historical_resnet50_scalar_v1",
    "float_dtype": "float32",
    "input_channels": 64,
    "output_activation": "linear_output",
    "output_channels": 1,
    "output_structure": "single_tensor",
    "parameter_count": 148035073,
    "state_entry_count": 414,
    "temporal_history": 64,
}
_AGE_V2_INFERENCE_CONTRACT = {
    "alignment_profile": "source_frame_i_plus_63_v1",
    "batchnorm": "batch_statistics_per_forward_no_running_update",
    "dummy_forward": False,
    "input_contract": "uint8 TYX movie (validated); 64 consecutive membrane-signal frames per prediction; other input dtypes follow NumPy promotion of the literal normalization and are not validated",
    "margin_px": 100,
    "model_mode": "eval_flags_with_per_forward_batch_statistics",
    "normalization": "legacy_data_treatment_float64",
    "output_contract": "one float32 stored-scalar TYX plane per 64-frame window; plane i describes source frame i+63",
    "padding": "zero_bottom_right",
    "runtime_config_class": "branch.age.config.HistoricalRuntimeConfig",
    "runtime_config_sha256": "785f7f1a96580ac7a812b5d448e58f796d98b59b85d4443b06c968a572f180f7",
    "runtime_profile": "historical_train_bn_b1_v1",
    "stitching": "unnormalized_sigmoid_sum",
    "stitching_coefficient": 5,
    "supported_devices": ["cpu", "cuda_when_available"],
    "temporal_directions": ["forward"],
    "tile_batch_size": 1,
    "tile_size_px": 256,
    "tiling": "legacy_ceil_geometry",
    "validated_device": "cuda",
}
_AGE_V2_HISTORICAL_REFERENCE = {
    "coverage_audit_id": "age-reference-coverage-20260729-001",
    "coverage_audit_sha256": "a23a317be17360d61e1a55a6b2a41c2d0437901e30b47594e170849c0ae7ae19",
    "current_duplicate_directories": [11, 32],
    "delivered_33_case_metric": 0.0753770717250928,
    "delivered_metric_recomputable_from_retained_references": False,
    "exact_historical_reproduction": False,
    "excluded_stale_directories": [6, 25],
    "expected_case_count": 33,
    "generated_replacement_references": False,
    "historical_tester_first_case_maximum_absolute_discrepancy": 0.005005776882171631,
    "historical_tester_first_case_mean_absolute_discrepancy": 0.00014695337449666113,
    "locked_atol": 1e-06,
    "locked_rtol": 1e-05,
    "missing_case_count": 2,
    "missing_case_ids": [
        "14_2024_06_12_13_22_35_base_state_new_branches_age_branch_id_0_64.tif",
        "45_2024_06_12_14_41_24_base_state_new_branches_age_branch_id_3_64.tif",
    ],
    "owner_approved_provenance_exception": True,
    "safe_runtime_first_case_maximum_absolute_discrepancy": 1.089104175567627,
    "safe_runtime_first_case_mean_absolute_discrepancy": 0.24209147691726685,
    "transfer_audit_id": "age-transfer-forensics-20260729-001",
    "transfer_audit_sha256": "770b30a29b40ca408bf9243e97b9e48cebe6654f6a7639a3e7359182573704d2",
    "valid_current_epoch_case_count": 31,
}
_AGE_V2_HISTORICAL_RUNTIME = {
    "a1_report_sha256": "d0efb8d8875a82812e2c4727f1a728dfa7d91a7e2c6260ee29aab077158eca48",
    "a1_run_id": "20261026T150202Z_d10-a1a4-age_01",
    "absolute_difference_to_p1": 0.0003180946018686015,
    "age_hr_checksums_sha256": "72e7aaf2cf5fe070ddef0eb13934fae3ed412c518431de75c12e3e5d8995b143",
    "age_hr_report_sha256": "7ac092983766f72e7ce0550fc40e3fae2c221081b9ff2b7f0590a56403a16edf",
    "age_hr_run_id": "20261027T074314Z_d30-age-hr-runtime_01",
    "age_hr_spec_sha256": "45b94e7b4466b8213a10692da1a6ecfb646f22b36bd6d5a16f39150a6340dc1c",
    "age_rt_checksums_sha256": "3764e373ec23e9a6a4be6fa098446210071ce1b3c3cc54929bc843714d800903",
    "age_rt_go_sha256": "02c3ec4975f9acbc807836d2bba8d5c98901a054aeef2f1992c79cb20faaad60",
    "age_rt_lead_notes_sha256": "758bd46bd406f9d0859688a0da3d823daa6828ad1938b71c6458be572e2481e8",
    "age_rt_owner_ruling": "D47",
    "age_rt_report_sha256": "d90b9c7e374670c43218721c90a3025eb33b02bb0b9c05b4d801b33eefa768b7",
    "age_rt_run_id": "20261028T091339Z_d34-age-rt_01",
    "age_rt_spec_sha256": "9aa164e97d3efb27b043eaf381019960bc1b593fe23e07ca41b10a5c038f8875",
    "age_rt_verdict": "OFFER",
    "bitwise_identical_to_age_hr_e3": True,
    "class": "R",
    "class_definition": "AGE-HR frozen criteria: per movie (a) mean |delta| <= 0.064 frames, (b) p99 |delta| <= 0.64 frames, (c) fraction of D_T with |delta| > 1 frame <= 0.001, (d) validity disagreements <= 0.001 of D_T, (e) |delta age_category_mae| <= 0.10 frames; pooled (f) |delta age_category_mae| <= 0.05 frames",
    "code_commit": "a3421039188438134acf53157643fead4c133ef9",
    "code_review_sha256": "e92010f97e0bb68762106d4229e38235f3ca2000660776f33cbed57a1a8be10b",
    "contract_kind": "historical_runtime_reproduces_stored_outputs_class_r_not_bitwise",
    "historical_numerical_equivalence_claimed": False,
    "historical_runtime_age_category_mae": 7.254728430338982,
    "locked_tolerance_allclose": False,
    "metric_of_record": "age_category_mae, native_legacy block on D_T = truth[63:] > 0 (3,773,550 pixels over the ten cohort movies), in frames",
    "movie_count": 10,
    "movies_passing_all_sub_criteria": 10,
    "owner_approved_despite_non_bitwise_reproduction": True,
    "p1_age_category_mae": 7.254410335737114,
    "platform": "Windows 11; Python 3.10.20; torch 2.5.1+cu121; CUDA 12.1; cuDNN 90100; Quadro RTX 5000 (capability 7.5)",
    "repeat_bitwise_identical": True,
    "safe_runtime_age_category_mae": 18.676517977140364,
    "safe_runtime_unchanged_bitwise": True,
    "synthetic_public_runtime_cuda_max_abs": 0.9779504500329494,
    "synthetic_public_runtime_cuda_mean_abs": 0.1105052003934221,
    "synthetic_tester_recipe_cpu_max_abs": 0.005000591278076172,
    "synthetic_tester_recipe_cpu_mean_abs": 0.00014692982203877306,
    "synthetic_tester_recipe_cuda_max_abs": 0.005005776882171631,
    "synthetic_tester_recipe_cuda_mean_abs": 0.00014695337559428385,
    "truth_source": "TRACK-derived sparse truth (flow_track_opened_skel/sparse_age.tif), not independent annotation (D19)",
    "validation_run_manifest_id": "20261028t091339z_d34-age-rt_01",
    "voxels_compared": 2845200661,
    "voxels_differing_from_age_hr_e3": 0,
}
_AGE_V2_SUPERSEDED_RELEASE = {
    "authorization_id": "owner-age-stabilized-runtime-promotion-20260731-v1",
    "contract_kind": "new_stabilized_runtime_not_historical_reproduction",
    "historical_numerical_equivalence_claimed": False,
    "release_record": "model_releases/mep_20260727_age_weighted_resnet50_v1.json",
    "release_record_sha256": "0d0c5972695d5272de3d6984a913ff879d29e2cbdcae81791fdac7c272a2b874",
    "runtime_profile": "safe_eval_minimal_cover_v1",
    "selection_scope": "superseded_stabilized_runtime_selected_explicitly",
    "status": "superseded_as_default_selectable_explicitly_to_reproduce_earlier_outputs",
    "validation_run_manifest_id": "age-stabilized-runtime-owner-exception-20260731-v1",
}
_AGE_V2_PUBLICATION = {
    "allowed_redirect_hosts": [],
    "cache_resolution": "content_addressed",
    "checksum_verification": "sha256_and_embedded_manifest",
    "local_cache_supported": True,
    "remote_publication": "owner_blocked",
    "url": None,
}


_BUD_TOP_FIELDS = frozenset(
    {
        'schema_version', 'artifact', 'canonical', 'provenance', 'conversion',
        'model_contract', 'inference_contract', 'functional_gate_exception',
        'publication', 'authorization', 'remaining_risks',
    }
)
_BUD_PROVENANCE_FIELDS = frozenset(
    {
        'delivery_id', 'source_checkpoint_path', 'source_checkpoint_sha256',
        'source_checkpoint_byte_size', 'retained_source_archive_id',
        'source_snapshot_path', 'source_snapshot_sha256', 'parameter_record_path',
        'parameter_record_sha256', 'missing_pretrained_parent',
        'same_acquisition_overlap_count',
    }
)
_BUD_CONVERSION_FIELDS = frozenset(
    {
        'run_id', 'converter_commit', 'isolation_image_digest', 'recipe_path',
        'recipe_sha256', 'exact_tensor_integrity', 'strict_loading_parity',
        'portable_format', 'legacy_deserialization_in_production',
        'embedded_lifecycle_status',
    }
)
_BUD_MODEL_FIELDS = frozenset(
    {
        'architecture_profile', 'parameter_count', 'state_entry_count',
        'input_channels', 'output_channels', 'output_activation',
        'output_structure', 'float_dtype', 'temporal_history',
    }
)
_BUD_INFERENCE_FIELDS = frozenset(
    {
        'runtime_profile', 'model_mode', 'input_contract', 'preprocessing_profile',
        'tiling_profile', 'crop_size_px', 'margin_px', 'stitching_coefficient',
        'batch_size', 'padding', 'alignment_profile', 'output_contract',
        'probability_threshold', 'minimum_area_px', 'connectivity',
        'temporal_deduplication', 'skeleton_dependency', 'supported_devices',
    }
)
_BUD_GATE_EXCEPTION_FIELDS = frozenset(
    {
        'gate_id', 'gate_record_sha256', 'audit_id', 'audit_sha256',
        'audit_completion_sha256', 'case_count', 'transition_count', 'skipped',
        'functional_gate_passed', 'historical_numerical_equivalence_claimed',
        'owner_approved_despite_failed_gate', 'reference_event_count',
        'candidate_event_count', 'matched_event_count', 'missed_event_count',
        'additional_event_count', 'candidate_event_precision',
        'candidate_event_recall', 'candidate_event_f1',
        'reference_biological_tp_fp_fn', 'candidate_biological_tp_fp_fn',
        'reference_biological_f1', 'candidate_biological_f1',
        'lost_previously_detected_true_components', 'recovered_true_components',
        'new_false_positive_components', 'removed_false_positive_components',
        'changed_biological_case_count', 'conclusion',
    }
)


@dataclass(frozen=True)
class PromotionRecord:
    entry: RegistryEntry
    path: Path
    sha256: str
    record: Mapping[str, Any]


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise RegistryError(f"{label} must be an object with string keys")
    return value


def _exact(value: Mapping[str, Any], fields: frozenset[str], label: str) -> None:
    missing = fields - set(value)
    unknown = set(value) - fields
    if missing:
        raise RegistryError(f"{label} is missing field(s): {', '.join(sorted(missing))}")
    if unknown:
        raise RegistryError(f"{label} has unknown field(s): {', '.join(sorted(unknown))}")


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
        raise RegistryError(f"{label} must be a non-empty, trimmed string")
    return value


def _digest(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _HEX64.fullmatch(result):
        raise RegistryError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise RegistryError(f"{label} must be a boolean")
    return value


def _positive_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise RegistryError(f"{label} must be a positive integer")
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RegistryError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise RegistryError(f"{label} must be a finite number")
    return result


def _string_list(value: Any, label: str, *, allow_empty: bool = False) -> list[str]:
    if not isinstance(value, list) or (not allow_empty and not value):
        raise RegistryError(f"{label} must be a list of strings")
    result = [_text(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if len(result) != len(set(result)):
        raise RegistryError(f"{label} must not contain duplicates")
    return result


def _read_json(path: Path) -> Mapping[str, Any]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise RegistryError(f"Model promotion record was not found: {path}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise RegistryError(f"Model promotion record is not UTF-8: {path}") from exc

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise RegistryError(f"Model promotion record contains duplicate key {key!r}")
            result[key] = value
        return result

    def invalid(value):
        raise RegistryError(f"Model promotion record contains forbidden constant {value}")

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    except RegistryError:
        raise
    except json.JSONDecodeError as exc:
        raise RegistryError(f"Model promotion record is invalid JSON: {path}: {exc}") from exc
    return _object(value, "promotion")


def _resolve_record_path(registry: ModelRegistry, entry: RegistryEntry) -> Path:
    if entry.release_record is None or entry.release_record_sha256 is None:
        raise RegistryError(
            f"Artifact {entry.artifact_id!r} has no hash-pinned promotion record"
        )
    relative = PurePosixPath(entry.release_record)
    target = (registry.path.parent / Path(*relative.parts)).resolve()
    try:
        target.relative_to(registry.path.parent.resolve())
    except ValueError as exc:
        raise RegistryError(f"Promotion record escapes registry directory: {target}") from exc
    return target


def _validate_skeleton_record(record: Mapping[str, Any], entry: RegistryEntry) -> None:
    _exact(record, _TOP_FIELDS, "promotion")
    if record["schema_version"] != PROMOTION_SCHEMA:
        raise RegistryError(
            f"Unsupported model promotion schema {record['schema_version']!r}; "
            f"expected {PROMOTION_SCHEMA!r}"
        )

    artifact = _object(record["artifact"], "promotion.artifact")
    _exact(artifact, _ARTIFACT_FIELDS, "promotion.artifact")
    expected_artifact = {
        "artifact_id": entry.artifact_id,
        "artifact_version": entry.artifact_version,
        "module": entry.module,
        "role": entry.role,
        "architecture_profile": entry.architecture_profile,
        "byte_size": entry.byte_size,
        "sha256": entry.sha256,
        "manifest_sha256": entry.manifest_sha256,
    }
    for field, expected in expected_artifact.items():
        if artifact[field] != expected:
            raise RegistryError(
                f"promotion.artifact.{field} mismatch: expected {expected!r}, "
                f"got {artifact[field]!r}"
            )

    canonical = _object(record["canonical"], "promotion.canonical")
    _exact(canonical, _CANONICAL_FIELDS, "promotion.canonical")
    if canonical["production_alias"] != entry.production_alias:
        raise RegistryError("Promotion alias disagrees with the registry")
    if canonical["scientifically_promoted"] is not True or not entry.scientifically_promoted:
        raise RegistryError("Promotion record requires a scientifically promoted registry row")
    decision = _text(canonical["decision"], "promotion.canonical.decision")
    if decision not in (
        "promote_as_canonical",
        "promote_with_documented_provenance_outliers",
    ):
        raise RegistryError("Promotion record contains an unsupported canonical decision")

    provenance = _object(record["provenance"], "promotion.provenance")
    _exact(provenance, _PROVENANCE_FIELDS, "promotion.provenance")
    for field in ("source_checkpoint_sha256", "source_snapshot_sha256"):
        _digest(provenance[field], f"promotion.provenance.{field}")
    _positive_int(
        provenance["source_checkpoint_byte_size"],
        "promotion.provenance.source_checkpoint_byte_size",
    )
    _string_list(provenance["duplicate_paths"], "promotion.provenance.duplicate_paths")
    for field in (
        "delivery_id",
        "source_checkpoint_path",
        "retained_source_archive_id",
        "source_snapshot_path",
    ):
        _text(provenance[field], f"promotion.provenance.{field}")

    conversion = _object(record["conversion"], "promotion.conversion")
    _exact(conversion, _CONVERSION_FIELDS, "promotion.conversion")
    for field in ("embedded_recipe_sha256", "corrected_recipe_sha256"):
        _digest(conversion[field], f"promotion.conversion.{field}")
    for field in ("converter_commit", "correction_commit"):
        commit = _text(conversion[field], f"promotion.conversion.{field}")
        if not _HEX40.fullmatch(commit):
            raise RegistryError(f"promotion.conversion.{field} must be a lowercase Git commit")
    image_digest = _text(
        conversion["isolation_image_digest"],
        "promotion.conversion.isolation_image_digest",
    )
    if not _IMAGE_DIGEST.fullmatch(image_digest):
        raise RegistryError("Promotion conversion image must use an exact sha256 digest")
    if (
        _bool(conversion["exact_tensor_integrity"], "promotion.conversion.exact_tensor_integrity")
        is not True
        or _bool(conversion["strict_loading_parity"], "promotion.conversion.strict_loading_parity")
        is not True
        or _bool(
            conversion["legacy_deserialization_in_production"],
            "promotion.conversion.legacy_deserialization_in_production",
        )
        is not False
        or conversion["portable_format"] != "safetensors"
    ):
        raise RegistryError("Promotion conversion safety assertions are not satisfied")

    inference = _object(record["inference_contract"], "promotion.inference_contract")
    _exact(inference, _INFERENCE_FIELDS, "promotion.inference_contract")
    for field in ("input_contract", "output_contract", "preprocessing_profile", "tiling_profile"):
        _text(inference[field], f"promotion.inference_contract.{field}")
    _positive_int(inference["crop_size_px"], "promotion.inference_contract.crop_size_px")
    _positive_int(inference["margin_px"], "promotion.inference_contract.margin_px")
    _positive_int(inference["batch_size"], "promotion.inference_contract.batch_size")
    divisor = _finite_number(
        inference["normalization_divisor"],
        "promotion.inference_contract.normalization_divisor",
    )
    threshold = _finite_number(inference["threshold"], "promotion.inference_contract.threshold")
    if divisor <= 0 or not 0 <= threshold <= 1:
        raise RegistryError("Promotion inference divisor and threshold are outside valid ranges")
    _finite_number(
        inference["stitching_coefficient"],
        "promotion.inference_contract.stitching_coefficient",
    )
    if _bool(
        inference["sample_max_normalization"],
        "promotion.inference_contract.sample_max_normalization",
    ):
        raise RegistryError("Promoted inference must not re-enable sample-maximum normalization")
    _string_list(inference["supported_devices"], "promotion.inference_contract.supported_devices")

    gate = _object(record["functional_gate"], "promotion.functional_gate")
    _exact(gate, _FUNCTIONAL_FIELDS, "promotion.functional_gate")
    for field in ("audit_sha256", "fixture_set_sha256"):
        _digest(gate[field], f"promotion.functional_gate.{field}")
    case_count = _positive_int(gate["case_count"], "promotion.functional_gate.case_count")
    passing = _positive_int(
        gate["passing_case_count"], "promotion.functional_gate.passing_case_count"
    )
    exact = gate["exactly_identical_mask_count"]
    if type(exact) is not int or exact < 0 or exact > case_count or passing != case_count:
        raise RegistryError("Promotion functional gate does not record all cases passing")
    maximum_allowed = _finite_number(
        gate["maximum_allowed_difference_fraction"],
        "promotion.functional_gate.maximum_allowed_difference_fraction",
    )
    maximum_case = _finite_number(
        gate["maximum_case_difference_fraction"],
        "promotion.functional_gate.maximum_case_difference_fraction",
    )
    for field in (
        "aggregate_difference_fraction",
        "aggregate_dice",
        "aggregate_iou",
        "fraction_changed_within_one_pixel",
    ):
        value = _finite_number(gate[field], f"promotion.functional_gate.{field}")
        if not 0 <= value <= 1:
            raise RegistryError(f"promotion.functional_gate.{field} must be in [0, 1]")
    if maximum_allowed <= 0 or maximum_case > maximum_allowed:
        raise RegistryError("Promotion functional gate exceeds its declared acceptance bound")
    if gate["decision"] != decision:
        raise RegistryError("Promotion decision disagrees with its functional gate")
    for field in ("audit_id", "fixture_set_id", "metric", "downstream_assessment"):
        _text(gate[field], f"promotion.functional_gate.{field}")

    outliers = _object(gate["provenance_outliers"], "promotion.functional_gate.provenance_outliers")
    _exact(outliers, _OUTLIER_FIELDS, "promotion.functional_gate.provenance_outliers")
    case_ids = _string_list(
        outliers["case_ids"], "promotion.functional_gate.provenance_outliers.case_ids"
    )
    if case_ids != sorted(case_ids) or outliers["count"] != len(case_ids):
        raise RegistryError("Promotion provenance-outlier IDs must be unique, sorted, and counted")
    _digest(
        outliers["diagnostic_sha256"],
        "promotion.functional_gate.provenance_outliers.diagnostic_sha256",
    )
    if decision == "promote_with_documented_provenance_outliers" and not case_ids:
        raise RegistryError("The selected promotion decision requires documented outlier cases")
    if (
        _bool(
            outliers["diagnostic_used_for_acceptance"],
            "promotion.functional_gate.provenance_outliers.diagnostic_used_for_acceptance",
        )
        or _bool(
            outliers["per_case_margin_selection"],
            "promotion.functional_gate.provenance_outliers.per_case_margin_selection",
        )
    ):
        raise RegistryError("Promotion must not use diagnostic or per-case margins for acceptance")
    for field in ("canonical_margin_px", "diagnostic_margin_px"):
        _positive_int(
            outliers[field],
            f"promotion.functional_gate.provenance_outliers.{field}",
        )
    _finite_number(
        outliers["diagnostic_maximum_difference_fraction"],
        "promotion.functional_gate.provenance_outliers.diagnostic_maximum_difference_fraction",
    )
    area = outliers["diagnostic_maximum_unmatched_skeleton_component_area"]
    if type(area) is not int or area < 0:
        raise RegistryError("Promotion diagnostic skeleton area must be a non-negative integer")
    if _bool(
        outliers["substantial_structures_after_diagnostic"],
        "promotion.functional_gate.provenance_outliers.substantial_structures_after_diagnostic",
    ):
        raise RegistryError("Promotion record reports substantial structures after diagnostic")

    parity = _object(record["historical_float_parity"], "promotion.historical_float_parity")
    _exact(parity, _FLOAT_FIELDS, "promotion.historical_float_parity")
    for field in (
        "locked_rtol",
        "locked_atol",
        "maximum_absolute_discrepancy",
        "mean_absolute_discrepancy",
    ):
        if _finite_number(parity[field], f"promotion.historical_float_parity.{field}") < 0:
            raise RegistryError(f"promotion.historical_float_parity.{field} must be non-negative")
    if (
        _bool(parity["achieved"], "promotion.historical_float_parity.achieved")
        or not _bool(
            parity["accepted_limitation"],
            "promotion.historical_float_parity.accepted_limitation",
        )
    ):
        raise RegistryError("Promotion must accurately retain the accepted float-parity limitation")
    _text(parity["statement"], "promotion.historical_float_parity.statement")

    publication = _object(record["publication"], "promotion.publication")
    _exact(publication, _PUBLICATION_FIELDS, "promotion.publication")
    if (
        not _bool(publication["local_cache_supported"], "promotion.publication.local_cache_supported")
        or publication["cache_resolution"] != "content_addressed"
        or publication["checksum_verification"] != "sha256_and_embedded_manifest"
        or publication["remote_publication"] != "owner_blocked"
        or publication["url"] is not None
        or publication["allowed_redirect_hosts"] != []
    ):
        raise RegistryError("Promotion publication state is inconsistent with local-only registration")
    _string_list(publication["missing_requirements"], "promotion.publication.missing_requirements")
    expected_fetch = f"python -m branch.models fetch {entry.artifact_id}"
    if publication["fetch_command"] != expected_fetch:
        raise RegistryError(f"Promotion fetch command must be exactly {expected_fetch!r}")

    authorization = _object(record["authorization"], "promotion.authorization")
    _exact(authorization, _AUTHORIZATION_FIELDS, "promotion.authorization")
    for field in _AUTHORIZATION_FIELDS:
        _text(authorization[field], f"promotion.authorization.{field}")


def _validate_soma_record(record: Mapping[str, Any], entry: RegistryEntry) -> None:
    """Validate the separately authorized 2025 soma release contract.

    The membrane promotion schema deliberately locks division by 255, a 34-case
    topology gate, and a threshold of 0.3.  Reusing it for soma would either
    misstate the recovered 2025 science or weaken those membrane invariants, so
    soma has its own exact schema and validator.
    """
    _exact(record, _SOMA_TOP_FIELDS, "soma promotion")
    if record["schema_version"] != SOMA_PROMOTION_SCHEMA:
        raise RegistryError(
            f"Unsupported soma promotion schema {record['schema_version']!r}; "
            f"expected {SOMA_PROMOTION_SCHEMA!r}"
        )
    if entry.role != "soma_segmentation" or entry.module != "branch.seg":
        raise RegistryError("Soma promotion records apply only to branch.seg soma artifacts")

    artifact = _object(record["artifact"], "soma promotion.artifact")
    _exact(artifact, _ARTIFACT_FIELDS, "soma promotion.artifact")
    expected_artifact = {
        "artifact_id": entry.artifact_id,
        "artifact_version": entry.artifact_version,
        "module": entry.module,
        "role": entry.role,
        "architecture_profile": entry.architecture_profile,
        "byte_size": entry.byte_size,
        "sha256": entry.sha256,
        "manifest_sha256": entry.manifest_sha256,
    }
    for field, expected in expected_artifact.items():
        if artifact[field] != expected:
            raise RegistryError(
                f"soma promotion.artifact.{field} mismatch: expected {expected!r}, "
                f"got {artifact[field]!r}"
            )

    canonical = _object(record["canonical"], "soma promotion.canonical")
    _exact(canonical, _CANONICAL_FIELDS, "soma promotion.canonical")
    if (
        canonical["production_alias"] != entry.production_alias
        or canonical["scientifically_promoted"] is not True
        or not entry.scientifically_promoted
        or canonical["decision"] != "promote_2025_soma_as_canonical"
    ):
        raise RegistryError("Soma promotion decision disagrees with the registry or owner decision")

    provenance = _object(record["provenance"], "soma promotion.provenance")
    _exact(provenance, _SOMA_PROVENANCE_FIELDS, "soma promotion.provenance")
    if provenance["source_checkpoint_sha256"] != (
        "e8f55ff0495972df2a8f47ed1c732aca1a16c7383d768377def5107f39fbde66"
    ):
        raise RegistryError("Soma promotion source checkpoint is not the verified 2025 artifact")
    _positive_int(
        provenance["source_checkpoint_byte_size"],
        "soma promotion.provenance.source_checkpoint_byte_size",
    )
    for field in (
        "delivery_id",
        "source_checkpoint_path",
        "retained_source_archive_id",
        "source_linkage",
    ):
        _text(provenance[field], f"soma promotion.provenance.{field}")
    for field in (
        "architecture_source",
        "training_source",
        "inference_source",
        "postprocessing_source",
    ):
        source = _object(provenance[field], f"soma promotion.provenance.{field}")
        _exact(source, _SOMA_SOURCE_FIELDS, f"soma promotion.provenance.{field}")
        _text(source["path"], f"soma promotion.provenance.{field}.path")
        _digest(source["sha256"], f"soma promotion.provenance.{field}.sha256")

    conversion = _object(record["conversion"], "soma promotion.conversion")
    _exact(conversion, _SOMA_CONVERSION_FIELDS, "soma promotion.conversion")
    commit = _text(conversion["converter_commit"], "soma promotion.conversion.converter_commit")
    if not _HEX40.fullmatch(commit):
        raise RegistryError("Soma conversion converter_commit must be a lowercase Git commit")
    image_digest = _text(
        conversion["isolation_image_digest"],
        "soma promotion.conversion.isolation_image_digest",
    )
    if not _IMAGE_DIGEST.fullmatch(image_digest):
        raise RegistryError("Soma conversion image must use an exact sha256 digest")
    _text(conversion["run_id"], "soma promotion.conversion.run_id")
    _text(conversion["recipe_path"], "soma promotion.conversion.recipe_path")
    _digest(conversion["recipe_sha256"], "soma promotion.conversion.recipe_sha256")
    if (
        not _bool(
            conversion["exact_tensor_integrity"],
            "soma promotion.conversion.exact_tensor_integrity",
        )
        or not _bool(
            conversion["strict_loading_parity"],
            "soma promotion.conversion.strict_loading_parity",
        )
        or _bool(
            conversion["legacy_deserialization_in_production"],
            "soma promotion.conversion.legacy_deserialization_in_production",
        )
        or conversion["portable_format"] != "safetensors"
        or conversion["embedded_lifecycle_status"] != "conversion_parity_only_provisional"
    ):
        raise RegistryError("Soma promotion conversion safety assertions are not satisfied")

    model = _object(record["model_contract"], "soma promotion.model_contract")
    _exact(model, _SOMA_MODEL_FIELDS, "soma promotion.model_contract")
    expected_model = {
        "architecture_profile": "seg_historical_resnet50_v1",
        "parameter_count": 147801217,
        "state_entry_count": 414,
        "input_channels": 1,
        "output_channels": 1,
        "output_activation": "in_model_sigmoid",
        "output_structure": "single_element_list",
        "float_dtype": "float32",
        "temporal_history": None,
    }
    if dict(model) != expected_model:
        raise RegistryError("Soma promotion model contract is not the recovered 2025 architecture")

    inference = _object(record["inference_contract"], "soma promotion.inference_contract")
    _exact(inference, _SOMA_INFERENCE_FIELDS, "soma promotion.inference_contract")
    fixed_inference = {
        "input_role": "membrane_signal",
        "movie_preprocessing_profile": "legacy_per_frame_sample_max_v1",
        "training_reference_preprocessing": "divide_by_255_then_sample_maximum",
        "sample_max_normalization": True,
        "rescale_factor": 0.33,
        "resize_order": 1,
        "crop_size_px": 256,
        "margin_px": 128,
        "stitching_coefficient": 5,
        "batch_size": 5,
        "retained_training_reference_shape": "low_resolution_due_to_training_loop_save_bug",
        "supported_devices": ["cpu", "cuda_when_available"],
    }
    for field, expected in fixed_inference.items():
        if inference[field] != expected:
            raise RegistryError(
                f"soma promotion.inference_contract.{field} must remain {expected!r}"
            )
    _text(inference["input_contract"], "soma promotion.inference_contract.input_contract")
    _text(inference["output_contract"], "soma promotion.inference_contract.output_contract")

    post = _object(record["postprocessing_contract"], "soma promotion.postprocessing_contract")
    _exact(post, _SOMA_POSTPROCESSING_FIELDS, "soma promotion.postprocessing_contract")
    fixed_post = {
        "threshold": 0.25,
        "comparison": "greater_than_or_equal",
        "connectivity": 2,
        "selection_rule": "remove_small_objects_min_size_largest_area_minus_1",
        "empty_later_frame": "reuse_previous_postprocessed_soma_mask",
        "empty_first_frame": "error_historical_behavior_undefined",
        "raw_probability_preserved": True,
    }
    if dict(post) != fixed_post:
        raise RegistryError("Soma promotion postprocessing is not the recovered historical rule")

    validation = _object(record["validation"], "soma promotion.validation")
    _exact(validation, _SOMA_VALIDATION_FIELDS, "soma promotion.validation")
    for field in ("producer_audit_sha256", "frozen_identity_probe_sha256"):
        _digest(validation[field], f"soma promotion.validation.{field}")
    for field in ("producer_audit_id", "reference_scope", "frozen_identity_probe_id", "conclusion"):
        _text(validation[field], f"soma promotion.validation.{field}")
    if (
        validation["case_count"] != 98
        or validation["threshold"] != 0.25
        or validation["raw_exact_case_count"] != 0
        or validation["raw_mask_exact_case_count"] != 93
        or validation["postprocessed_mask_exact_case_count"] != 94
        or validation["postprocessed_changed_pixels"] != 5
        or validation["cases_with_class_3_truth"] != 82
        or validation["reference_true_soma_retained_cases"] != 80
        or validation["portable_true_soma_retained_cases"] != 80
        or validation["raw_off_truth_components"] != 26
        or validation["postprocessed_off_truth_components"] != 5
        or validation["frozen_reference_model_assets_complete"] is not False
        or validation["frozen_reference_same_model"] is not False
        or validation["frozen_reference_frame_count"] != 11
    ):
        raise RegistryError("Soma promotion validation summary disagrees with the fixed audits")
    for field in (
        "maximum_absolute_discrepancy",
        "mean_of_case_mean_absolute_discrepancies",
        "postprocessed_maximum_difference_fraction",
        "postprocessed_aggregate_difference_fraction",
        "postprocessed_aggregate_dice",
        "postprocessed_aggregate_iou",
        "postprocessed_minimum_dice",
        "postprocessed_minimum_iou",
        "frozen_postprocessed_dice",
        "frozen_postprocessed_iou",
    ):
        value = _finite_number(validation[field], f"soma promotion.validation.{field}")
        if value < 0 or ("discrepancy" not in field and value > 1):
            raise RegistryError(f"soma promotion.validation.{field} is outside its valid range")
    if validation["postprocessed_off_truth_components"] >= validation["raw_off_truth_components"]:
        raise RegistryError("Soma postprocessing did not reduce off-truth components")

    publication = _object(record["publication"], "soma promotion.publication")
    _exact(publication, _PUBLICATION_FIELDS, "soma promotion.publication")
    if (
        not _bool(publication["local_cache_supported"], "soma promotion.publication.local_cache_supported")
        or publication["cache_resolution"] != "content_addressed"
        or publication["checksum_verification"] != "sha256_and_embedded_manifest"
        or publication["remote_publication"] != "owner_blocked"
        or publication["url"] is not None
        or publication["allowed_redirect_hosts"] != []
    ):
        raise RegistryError("Soma publication state is inconsistent with local-only registration")
    _string_list(publication["missing_requirements"], "soma promotion.publication.missing_requirements")
    expected_fetch = f"python -m branch.models fetch {entry.artifact_id}"
    if publication["fetch_command"] != expected_fetch:
        raise RegistryError(f"Soma promotion fetch command must be exactly {expected_fetch!r}")

    authorization = _object(record["authorization"], "soma promotion.authorization")
    _exact(authorization, _AUTHORIZATION_FIELDS, "soma promotion.authorization")
    for field in _AUTHORIZATION_FIELDS:
        _text(authorization[field], f"soma promotion.authorization.{field}")
    _string_list(record["remaining_risks"], "soma promotion.remaining_risks")


def _validate_age_record(record: Mapping[str, Any], entry: RegistryEntry) -> None:
    """Validate the owner-approved stabilized AGE runtime contract.

    The embedded conversion manifest remains an accurate provisional record of
    the delivered training artifact.  This release record is a separate,
    hash-pinned lifecycle overlay: it promotes a safe eval-mode runtime while
    explicitly refusing to claim historical numerical equivalence.
    """
    _exact(record, _AGE_TOP_FIELDS, "AGE promotion")
    if record["schema_version"] != AGE_PROMOTION_SCHEMA:
        raise RegistryError(
            f"Unsupported AGE promotion schema {record['schema_version']!r}; "
            f"expected {AGE_PROMOTION_SCHEMA!r}"
        )
    if entry.role != "age_estimation" or entry.module != "branch.age":
        raise RegistryError("AGE promotion records apply only to branch.age artifacts")

    artifact = _object(record["artifact"], "AGE promotion.artifact")
    _exact(artifact, _ARTIFACT_FIELDS, "AGE promotion.artifact")
    expected_artifact = {
        "artifact_id": entry.artifact_id,
        "artifact_version": entry.artifact_version,
        "module": entry.module,
        "role": entry.role,
        "architecture_profile": entry.architecture_profile,
        "byte_size": entry.byte_size,
        "sha256": entry.sha256,
        "manifest_sha256": entry.manifest_sha256,
    }
    for field, expected in expected_artifact.items():
        if artifact[field] != expected:
            raise RegistryError(
                f"AGE promotion.artifact.{field} mismatch: expected {expected!r}, "
                f"got {artifact[field]!r}"
            )

    canonical = _object(record["canonical"], "AGE promotion.canonical")
    _exact(canonical, _CANONICAL_FIELDS, "AGE promotion.canonical")
    if (
        canonical["production_alias"] != entry.production_alias
        or canonical["scientifically_promoted"] is not True
        or not entry.scientifically_promoted
        or canonical["decision"]
        != "promote_safe_stabilized_runtime_with_documented_provenance_exception"
    ):
        raise RegistryError("AGE promotion decision disagrees with the registry or owner decision")

    provenance = _object(record["provenance"], "AGE promotion.provenance")
    _exact(provenance, _AGE_PROVENANCE_FIELDS, "AGE promotion.provenance")
    fixed_provenance = {
        "source_checkpoint_sha256":
            "a9aba9ed5de8256c9bfa9615f7c79d8459918d1586a23008999763ba1e5ae53d",
        "source_checkpoint_byte_size": 1778015770,
        "source_snapshot_sha256":
            "46e88695f804ca3f6bfbe00d46e4c03e4409a0918920e871aae984a724566866",
        "parameter_record_sha256":
            "f77d7af23acec047abaf50f1714cb17f95e03a8b46532198d224f97e9e7eaf91",
    }
    for field, expected in fixed_provenance.items():
        if provenance[field] != expected:
            raise RegistryError(f"AGE promotion.provenance.{field} must remain {expected!r}")
    for field in (
        "source_checkpoint_sha256",
        "source_snapshot_sha256",
        "parameter_record_sha256",
    ):
        _digest(provenance[field], f"AGE promotion.provenance.{field}")
    for field in (
        "delivery_id",
        "source_checkpoint_path",
        "retained_source_archive_id",
        "source_snapshot_path",
        "parameter_record_path",
    ):
        _text(provenance[field], f"AGE promotion.provenance.{field}")

    conversion = _object(record["conversion"], "AGE promotion.conversion")
    _exact(conversion, _AGE_CONVERSION_FIELDS, "AGE promotion.conversion")
    commit = _text(conversion["converter_commit"], "AGE promotion.conversion.converter_commit")
    if not _HEX40.fullmatch(commit):
        raise RegistryError("AGE conversion converter_commit must be a lowercase Git commit")
    image_digest = _text(
        conversion["isolation_image_digest"],
        "AGE promotion.conversion.isolation_image_digest",
    )
    if not _IMAGE_DIGEST.fullmatch(image_digest):
        raise RegistryError("AGE conversion image must use an exact sha256 digest")
    _digest(conversion["recipe_sha256"], "AGE promotion.conversion.recipe_sha256")
    for field in ("run_id", "recipe_path"):
        _text(conversion[field], f"AGE promotion.conversion.{field}")
    if (
        not _bool(conversion["exact_tensor_integrity"], "AGE promotion.conversion.exact_tensor_integrity")
        or not _bool(conversion["strict_loading_parity"], "AGE promotion.conversion.strict_loading_parity")
        or _bool(
            conversion["legacy_deserialization_in_production"],
            "AGE promotion.conversion.legacy_deserialization_in_production",
        )
        or conversion["portable_format"] != "safetensors"
        or conversion["embedded_lifecycle_status"] != "provisional_internal_validation_only"
    ):
        raise RegistryError("AGE promotion conversion safety assertions are not satisfied")

    model = _object(record["model_contract"], "AGE promotion.model_contract")
    _exact(model, _AGE_MODEL_FIELDS, "AGE promotion.model_contract")
    expected_model = {
        "architecture_profile": "age_historical_resnet50_scalar_v1",
        "parameter_count": 148035073,
        "state_entry_count": 414,
        "input_channels": 64,
        "output_channels": 1,
        "output_activation": "linear_output",
        "output_structure": "single_tensor",
        "float_dtype": "float32",
        "temporal_history": 64,
    }
    if dict(model) != expected_model:
        raise RegistryError("AGE promotion model contract is not the converted weighted model")

    inference = _object(record["inference_contract"], "AGE promotion.inference_contract")
    _exact(inference, _AGE_INFERENCE_FIELDS, "AGE promotion.inference_contract")
    expected_inference = {
        "runtime_profile": "safe_eval_minimal_cover_v1",
        "model_mode": "eval",
        "input_contract": "float32_or_integer_TYX_movie; 64 consecutive membrane-signal frames per prediction",
        "preprocessing_profile": "legacy_window_max_v1",
        "tiling_profile": "minimal_cover_v1",
        "tile_size_px": 256,
        "overlap_px": 100,
        "stitching_coefficient": 5,
        "batch_size": 1,
        "padding": "reflect",
        "alignment_profile": "source_frame_i_plus_63_v1",
        "output_contract": "one float32 stored-scalar TYX plane per 64-frame window; plane i describes source frame i+63",
        "supported_devices": ["cpu", "cuda_when_available"],
    }
    if dict(inference) != expected_inference:
        raise RegistryError("AGE promotion inference contract is not the approved stabilized runtime")

    historical = _object(
        record["historical_reference_validation"],
        "AGE promotion.historical_reference_validation",
    )
    _exact(
        historical,
        _AGE_HISTORICAL_VALIDATION_FIELDS,
        "AGE promotion.historical_reference_validation",
    )
    missing_ids = _string_list(
        historical["missing_case_ids"],
        "AGE promotion.historical_reference_validation.missing_case_ids",
    )
    expected_missing = [
        "14_2024_06_12_13_22_35_base_state_new_branches_age_branch_id_0_64.tif",
        "45_2024_06_12_14_41_24_base_state_new_branches_age_branch_id_3_64.tif",
    ]
    if missing_ids != expected_missing:
        raise RegistryError("AGE promotion must preserve the exact two missing reference IDs")
    if (
        historical["expected_case_count"] != 33
        or historical["valid_current_epoch_case_count"] != 31
        or historical["missing_case_count"] != 2
        or historical["excluded_stale_directories"] != [6, 25]
        or historical["current_duplicate_directories"] != [11, 32]
        or _bool(
            historical["generated_replacement_references"],
            "AGE promotion.historical_reference_validation.generated_replacement_references",
        )
        or _bool(
            historical["exact_historical_reproduction"],
            "AGE promotion.historical_reference_validation.exact_historical_reproduction",
        )
        or _bool(
            historical["delivered_metric_recomputable_from_retained_references"],
            "AGE promotion.historical_reference_validation.delivered_metric_recomputable_from_retained_references",
        )
        or not _bool(
            historical["owner_approved_provenance_exception"],
            "AGE promotion.historical_reference_validation.owner_approved_provenance_exception",
        )
    ):
        raise RegistryError("AGE historical-reference exception is incomplete or misstated")
    for field in ("coverage_audit_sha256", "transfer_audit_sha256"):
        _digest(historical[field], f"AGE promotion.historical_reference_validation.{field}")
    for field in ("coverage_audit_id", "transfer_audit_id", "conclusion"):
        _text(historical[field], f"AGE promotion.historical_reference_validation.{field}")
    for field in (
        "locked_rtol",
        "locked_atol",
        "safe_runtime_first_case_maximum_absolute_discrepancy",
        "safe_runtime_first_case_mean_absolute_discrepancy",
        "historical_tester_first_case_maximum_absolute_discrepancy",
        "historical_tester_first_case_mean_absolute_discrepancy",
        "delivered_33_case_metric",
    ):
        if _finite_number(
            historical[field], f"AGE promotion.historical_reference_validation.{field}"
        ) < 0:
            raise RegistryError(f"AGE promotion historical value {field!r} must be non-negative")

    stabilized = _object(
        record["stabilized_runtime_validation"],
        "AGE promotion.stabilized_runtime_validation",
    )
    _exact(
        stabilized,
        _AGE_STABILIZED_VALIDATION_FIELDS,
        "AGE promotion.stabilized_runtime_validation",
    )
    expected_stabilized = {
        "contract_kind": "new_stabilized_runtime_not_historical_reproduction",
        "exact_tensor_integrity": True,
        "strict_same_runtime_loading_parity": True,
        "model_mode": "eval",
        "preprocessing_profile": "legacy_window_max_v1",
        "tiling_profile": "minimal_cover_v1",
        "historical_numerical_equivalence_claimed": False,
        "legacy_deserialization_in_production": False,
        "owner_approved_despite_material_non_equivalence": True,
    }
    if dict(stabilized) != expected_stabilized:
        raise RegistryError("AGE stabilized-runtime qualification is incomplete or misstated")

    publication = _object(record["publication"], "AGE promotion.publication")
    _exact(publication, _PUBLICATION_FIELDS, "AGE promotion.publication")
    if (
        not _bool(publication["local_cache_supported"], "AGE promotion.publication.local_cache_supported")
        or publication["cache_resolution"] != "content_addressed"
        or publication["checksum_verification"] != "sha256_and_embedded_manifest"
        or publication["remote_publication"] != "owner_blocked"
        or publication["url"] is not None
        or publication["allowed_redirect_hosts"] != []
    ):
        raise RegistryError("AGE publication state is inconsistent with local-only registration")
    _string_list(publication["missing_requirements"], "AGE promotion.publication.missing_requirements")
    expected_fetch = f"python -m branch.models fetch {entry.artifact_id}"
    if publication["fetch_command"] != expected_fetch:
        raise RegistryError(f"AGE promotion fetch command must be exactly {expected_fetch!r}")

    authorization = _object(record["authorization"], "AGE promotion.authorization")
    _exact(authorization, _AUTHORIZATION_FIELDS, "AGE promotion.authorization")
    for field in _AUTHORIZATION_FIELDS:
        _text(authorization[field], f"AGE promotion.authorization.{field}")
    risks = _string_list(record["remaining_risks"], "AGE promotion.remaining_risks")
    if len(risks) < 5:
        raise RegistryError("AGE promotion must retain its material scientific limitations")


def _locked_equal(actual: Any, expected: Any) -> bool:
    """Recursive, type-exact equality: ``True`` never equals ``1`` and ``1.0`` never equals ``1``."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return set(actual) == set(expected) and all(
            _locked_equal(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _locked_equal(item, value) for item, value in zip(actual, expected)
        )
    return actual == expected


def _validate_age_record_v2(record: Mapping[str, Any], entry: RegistryEntry) -> None:
    """Validate AGE release record schema v2: the historical runtime as the default of age-default.

    The weights, conversion and embedded manifest are those of the July record (v1), which
    stays as history. This record promotes the runtime ``historical_train_bn_b1_v1``
    (class R against the stored historical outputs, not bitwise) and keeps the stabilized
    safe runtime selectable explicitly (``superseded_release``). Every block is locked to
    its exact recorded value except the free texts: the authorization principal and
    evidence, the historical-reference conclusion, the value sources, the known limits,
    the missing publication requirements and the remaining risks.
    """
    label = "AGE v2 promotion"
    _exact(record, _AGE_V2_TOP_FIELDS, label)
    if record["schema_version"] != AGE_PROMOTION_SCHEMA_V2:
        raise RegistryError(
            f"Unsupported AGE promotion schema {record['schema_version']!r}; "
            f"expected {AGE_PROMOTION_SCHEMA_V2!r}"
        )
    if entry.role != "age_estimation" or entry.module != "branch.age":
        raise RegistryError("AGE promotion records apply only to branch.age artifacts")

    artifact = _object(record["artifact"], f"{label}.artifact")
    _exact(artifact, _ARTIFACT_FIELDS, f"{label}.artifact")
    expected_artifact = {
        "artifact_id": entry.artifact_id,
        "artifact_version": entry.artifact_version,
        "module": entry.module,
        "role": entry.role,
        "architecture_profile": entry.architecture_profile,
        "byte_size": entry.byte_size,
        "sha256": entry.sha256,
        "manifest_sha256": entry.manifest_sha256,
    }
    for field, expected in expected_artifact.items():
        if not _locked_equal(artifact[field], expected):
            raise RegistryError(
                f"{label}.artifact.{field} mismatch: expected {expected!r}, got {artifact[field]!r}"
            )

    canonical = _object(record["canonical"], f"{label}.canonical")
    _exact(canonical, _CANONICAL_FIELDS, f"{label}.canonical")
    if (
        not _locked_equal(canonical["production_alias"], entry.production_alias)
        or canonical["scientifically_promoted"] is not True
        or not entry.scientifically_promoted
        or not _locked_equal(canonical["decision"], _AGE_V2_DECISION)
    ):
        raise RegistryError(f"{label}.canonical disagrees with the registry or the owner decision")

    for key, fields, expected in (
        ("provenance", _AGE_PROVENANCE_FIELDS, _AGE_V2_PROVENANCE),
        ("conversion", _AGE_CONVERSION_FIELDS, _AGE_V2_CONVERSION),
        ("model_contract", _AGE_MODEL_FIELDS, _AGE_V2_MODEL_CONTRACT),
        ("historical_runtime_validation", _AGE_V2_HISTORICAL_RUNTIME_FIELDS, _AGE_V2_HISTORICAL_RUNTIME),
        ("superseded_release", _AGE_V2_SUPERSEDED_FIELDS, _AGE_V2_SUPERSEDED_RELEASE),
    ):
        block = _object(record[key], f"{label}.{key}")
        _exact(block, fields, f"{label}.{key}")
        if not _locked_equal(dict(block), expected):
            raise RegistryError(f"{label}.{key} differs from the locked value")

    historical = _object(
        record["historical_reference_validation"], f"{label}.historical_reference_validation"
    )
    _exact(historical, _AGE_HISTORICAL_VALIDATION_FIELDS, f"{label}.historical_reference_validation")
    _text(historical["conclusion"], f"{label}.historical_reference_validation.conclusion")
    if not _locked_equal(
        {key: value for key, value in historical.items() if key != "conclusion"},
        _AGE_V2_HISTORICAL_REFERENCE,
    ):
        raise RegistryError(f"{label}.historical_reference_validation differs from the locked value")

    inference = _object(record["inference_contract"], f"{label}.inference_contract")
    _exact(inference, _AGE_V2_INFERENCE_FIELDS, f"{label}.inference_contract")
    sources = _object(inference["value_sources"], f"{label}.inference_contract.value_sources")
    _exact(sources, _AGE_V2_VALUE_SOURCE_FIELDS, f"{label}.inference_contract.value_sources")
    for field in sorted(sources):
        _text(sources[field], f"{label}.inference_contract.value_sources.{field}")
    if not _locked_equal(
        {key: value for key, value in inference.items() if key != "value_sources"},
        _AGE_V2_INFERENCE_CONTRACT,
    ):
        raise RegistryError(f"{label}.inference_contract differs from the locked historical runtime")

    limits = _object(record["known_limits"], f"{label}.known_limits")
    _exact(limits, _AGE_V2_KNOWN_LIMIT_FIELDS, f"{label}.known_limits")
    for field in sorted(limits):
        _text(limits[field], f"{label}.known_limits.{field}")

    publication = _object(record["publication"], f"{label}.publication")
    _exact(publication, _PUBLICATION_FIELDS, f"{label}.publication")
    _string_list(publication["missing_requirements"], f"{label}.publication.missing_requirements")
    expected_fetch = f"python -m branch.models fetch {entry.artifact_id}"
    if not _locked_equal(publication["fetch_command"], expected_fetch):
        raise RegistryError(f"{label}.publication.fetch_command must be exactly {expected_fetch!r}")
    if not _locked_equal(
        {
            key: value
            for key, value in publication.items()
            if key not in ("missing_requirements", "fetch_command")
        },
        _AGE_V2_PUBLICATION,
    ):
        raise RegistryError(f"{label}.publication differs from the locked local-only state")

    authorization = _object(record["authorization"], f"{label}.authorization")
    _exact(authorization, _AUTHORIZATION_FIELDS, f"{label}.authorization")
    for field in sorted(_AUTHORIZATION_FIELDS):
        _text(authorization[field], f"{label}.authorization.{field}")
    if (
        authorization["authorization_id"] != _AGE_V2_AUTHORIZATION_ID
        or entry.release_authorization_id != _AGE_V2_AUTHORIZATION_ID
    ):
        raise RegistryError(f"{label}.authorization disagrees with the registry")
    if authorization["decision_date"] != _AGE_V2_DECISION_DATE:
        raise RegistryError(f"{label}.authorization.decision_date must be {_AGE_V2_DECISION_DATE!r}")
    if (
        record["historical_runtime_validation"]["validation_run_manifest_id"]
        != entry.validation_run_manifest_id
    ):
        raise RegistryError(f"{label}.historical_runtime_validation disagrees with the registry validation id")

    risks = _string_list(record["remaining_risks"], f"{label}.remaining_risks")
    if len(risks) < 12:
        raise RegistryError(f"{label}.remaining_risks must retain its material scientific limitations")


def _validate_bud_record(record: Mapping[str, Any], entry: RegistryEntry) -> None:
    '''Validate the owner-approved safe eval-mode BUD runtime overlay.'''
    _exact(record, _BUD_TOP_FIELDS, 'BUD promotion')
    if record['schema_version'] != BUD_PROMOTION_SCHEMA:
        raise RegistryError('Unsupported BUD promotion schema')
    if entry.role != 'historical_bud_detection' or entry.module != 'branch.bud':
        raise RegistryError('BUD promotion records apply only to branch.bud artifacts')

    artifact = _object(record['artifact'], 'BUD promotion.artifact')
    _exact(artifact, _ARTIFACT_FIELDS, 'BUD promotion.artifact')
    expected_artifact = {
        'artifact_id': entry.artifact_id,
        'artifact_version': entry.artifact_version,
        'module': entry.module,
        'role': entry.role,
        'architecture_profile': entry.architecture_profile,
        'byte_size': entry.byte_size,
        'sha256': entry.sha256,
        'manifest_sha256': entry.manifest_sha256,
    }
    if dict(artifact) != expected_artifact:
        raise RegistryError('BUD promotion artifact identity disagrees with the registry')

    canonical = _object(record['canonical'], 'BUD promotion.canonical')
    _exact(canonical, _CANONICAL_FIELDS, 'BUD promotion.canonical')
    if (
        canonical['production_alias'] != entry.production_alias
        or canonical['scientifically_promoted'] is not True
        or not entry.scientifically_promoted
        or canonical['decision']
        != 'promote_safe_eval_runtime_with_documented_gate_exception'
    ):
        raise RegistryError('BUD promotion decision disagrees with the registry or owner decision')

    provenance = _object(record['provenance'], 'BUD promotion.provenance')
    _exact(provenance, _BUD_PROVENANCE_FIELDS, 'BUD promotion.provenance')
    fixed_provenance = {
        'source_checkpoint_sha256':
            '59223183f967c1292ed1ac798ac32d8f69ad8ae47aec3c672dfe16b3e0a54a7c',
        'source_checkpoint_byte_size': 591651314,
        'source_snapshot_sha256':
            '46e88695f804ca3f6bfbe00d46e4c03e4409a0918920e871aae984a724566866',
        'parameter_record_sha256':
            '92a6df5977a8d0b23deecdbf4fc9bbdb78f36e0f00ed238889efa988a4d4434f',
        'missing_pretrained_parent': True,
        'same_acquisition_overlap_count': 7,
    }
    for field, expected in fixed_provenance.items():
        if provenance[field] != expected:
            raise RegistryError(f'BUD promotion.provenance.{field} must remain {expected!r}')
    for field in (
        'source_checkpoint_sha256', 'source_snapshot_sha256', 'parameter_record_sha256'
    ):
        _digest(provenance[field], f'BUD promotion.provenance.{field}')

    conversion = _object(record['conversion'], 'BUD promotion.conversion')
    _exact(conversion, _BUD_CONVERSION_FIELDS, 'BUD promotion.conversion')
    if not _HEX40.fullmatch(_text(conversion['converter_commit'], 'BUD converter commit')):
        raise RegistryError('BUD converter_commit must be a lowercase Git commit')
    if not _IMAGE_DIGEST.fullmatch(
        _text(conversion['isolation_image_digest'], 'BUD conversion image')
    ):
        raise RegistryError('BUD conversion image must use an exact sha256 digest')
    if conversion['recipe_sha256'] != 'b4b36db3c36f97d878676d46c558f94e424c0cf0bc1cafeb119caa139b3787ea':
        raise RegistryError('BUD conversion recipe digest changed')
    if (
        not _bool(conversion['exact_tensor_integrity'], 'BUD exact tensor integrity')
        or not _bool(conversion['strict_loading_parity'], 'BUD strict loading parity')
        or _bool(conversion['legacy_deserialization_in_production'], 'BUD legacy load')
        or conversion['portable_format'] != 'safetensors'
        or conversion['embedded_lifecycle_status'] != 'legacy_compatibility_only'
    ):
        raise RegistryError('BUD promotion conversion safety assertions are not satisfied')

    model = _object(record['model_contract'], 'BUD promotion.model_contract')
    _exact(model, _BUD_MODEL_FIELDS, 'BUD promotion.model_contract')
    expected_model = {
        'architecture_profile': 'bud_historical_resnet50_v1',
        'parameter_count': 147804929,
        'state_entry_count': 414,
        'input_channels': 2,
        'output_channels': 1,
        'output_activation': 'in_model_sigmoid',
        'output_structure': 'single_element_list',
        'float_dtype': 'float32',
        'temporal_history': 2,
    }
    if dict(model) != expected_model:
        raise RegistryError('BUD promotion model contract is not the converted historical model')

    inference = _object(record['inference_contract'], 'BUD promotion.inference_contract')
    _exact(inference, _BUD_INFERENCE_FIELDS, 'BUD promotion.inference_contract')
    expected_inference = {
        'runtime_profile': 'safe_eval_legacy_stitch_v1',
        'model_mode': 'eval',
        'input_contract': 'finite numeric TYX movie; consecutive two-frame pairs',
        'preprocessing_profile': 'legacy_pair_max_v1',
        'tiling_profile': 'legacy_sigmoid_stitch_v1',
        'crop_size_px': 256,
        'margin_px': 128,
        'stitching_coefficient': 5,
        'batch_size': 5,
        'padding': 'same_size_zero_pad_v1',
        'alignment_profile': 'transition_i_describes_onset_frame_i_plus_1_v1',
        'output_contract': 'float32 probability TYX with T-1 transition planes',
        'probability_threshold': 0.5,
        'minimum_area_px': 12,
        'connectivity': 2,
        'temporal_deduplication': False,
        'skeleton_dependency': False,
        'supported_devices': ['cpu', 'cuda_when_available'],
    }
    if dict(inference) != expected_inference:
        raise RegistryError('BUD promotion inference contract is not the approved safe runtime')

    gate = _object(
        record['functional_gate_exception'],
        'BUD promotion.functional_gate_exception',
    )
    _exact(gate, _BUD_GATE_EXCEPTION_FIELDS, 'BUD promotion.functional_gate_exception')
    fixed_gate = {
        'gate_id': 'bud-eval-functional-gate-20260731-v1',
        'gate_record_sha256':
            '3dcf34175e45a2940fb469bb87909f91367b42e35b714ca94121e89178b2c5c5',
        'audit_id': 'bud-eval-functional-analysis-20260731-003',
        'audit_sha256':
            '2cb9bdb85b69878f6363a096393a3607dcbe45b65d17d18d9db6942cf99d0556',
        'audit_completion_sha256':
            'e30caa8a430ed066b5c6b789f43885a4180cd42097ed24d5443e956db6a88a3d',
        'case_count': 26,
        'transition_count': 260,
        'skipped': 0,
        'functional_gate_passed': False,
        'historical_numerical_equivalence_claimed': False,
        'owner_approved_despite_failed_gate': True,
        'reference_event_count': 2938,
        'candidate_event_count': 2681,
        'matched_event_count': 2451,
        'missed_event_count': 487,
        'additional_event_count': 230,
        'candidate_event_precision': 0.9142111152555017,
        'candidate_event_recall': 0.8342409802586793,
        'candidate_event_f1': 0.8723972237052856,
        'reference_biological_tp_fp_fn': [242, 51, 64],
        'candidate_biological_tp_fp_fn': [231, 35, 75],
        'reference_biological_f1': 0.8080133555926544,
        'candidate_biological_f1': 0.8076923076923077,
        'lost_previously_detected_true_components': 22,
        'recovered_true_components': 11,
        'new_false_positive_components': 17,
        'removed_false_positive_components': 33,
        'changed_biological_case_count': 20,
    }
    for field, expected in fixed_gate.items():
        if gate[field] != expected:
            raise RegistryError(f'BUD promotion gate exception must preserve {field}')
    _text(gate['conclusion'], 'BUD promotion gate conclusion')

    publication = _object(record['publication'], 'BUD promotion.publication')
    _exact(publication, _PUBLICATION_FIELDS, 'BUD promotion.publication')
    if (
        not _bool(publication['local_cache_supported'], 'BUD local cache')
        or publication['cache_resolution'] != 'content_addressed'
        or publication['checksum_verification'] != 'sha256_and_embedded_manifest'
        or publication['remote_publication'] != 'owner_blocked'
        or publication['url'] is not None
        or publication['allowed_redirect_hosts'] != []
    ):
        raise RegistryError('BUD publication state is inconsistent with local-only registration')
    _string_list(publication['missing_requirements'], 'BUD missing publication requirements')
    expected_fetch = f'python -m branch.models fetch {entry.artifact_id}'
    if publication['fetch_command'] != expected_fetch:
        raise RegistryError('BUD promotion fetch command is not artifact-pinned')

    authorization = _object(record['authorization'], 'BUD promotion.authorization')
    _exact(authorization, _AUTHORIZATION_FIELDS, 'BUD promotion.authorization')
    for field in _AUTHORIZATION_FIELDS:
        _text(authorization[field], f'BUD promotion.authorization.{field}')
    if authorization['authorization_id'] != entry.release_authorization_id:
        raise RegistryError('BUD authorization disagrees with the registry')
    if len(_string_list(record['remaining_risks'], 'BUD promotion.remaining_risks')) < 5:
        raise RegistryError('BUD promotion must retain its material scientific limitations')


def _validate_record(record: Mapping[str, Any], entry: RegistryEntry) -> None:
    schema = record.get("schema_version")
    if schema == PROMOTION_SCHEMA:
        _validate_skeleton_record(record, entry)
        return
    if schema == SOMA_PROMOTION_SCHEMA:
        _validate_soma_record(record, entry)
        return
    if schema == AGE_PROMOTION_SCHEMA:
        _validate_age_record(record, entry)
        return
    if schema == AGE_PROMOTION_SCHEMA_V2:
        _validate_age_record_v2(record, entry)
        return
    if schema == BUD_PROMOTION_SCHEMA:
        _validate_bud_record(record, entry)
        return
    raise RegistryError(
        f"Unsupported model promotion schema {schema!r}; expected "
        f"{PROMOTION_SCHEMA!r}, {SOMA_PROMOTION_SCHEMA!r}, "
        f"{AGE_PROMOTION_SCHEMA!r}, {AGE_PROMOTION_SCHEMA_V2!r}, or {BUD_PROMOTION_SCHEMA!r}"
    )


def load_promotion_record(
    artifact_id_or_alias: str,
    *,
    registry_path: Optional[PathLike] = None,
) -> PromotionRecord:
    """Load and validate the registry-pinned promotion record for an artifact or alias."""
    registry = load_registry(registry_path)
    entry = registry.get(artifact_id_or_alias)
    path = _resolve_record_path(registry, entry)
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError as exc:
        raise RegistryError(f"Model promotion record was not found: {path}") from exc
    if digest != entry.release_record_sha256:
        raise RegistryError(
            f"Promotion record SHA-256 mismatch for {entry.artifact_id!r}: expected "
            f"{entry.release_record_sha256}, got {digest}"
        )
    record = _read_json(path)
    _validate_record(record, entry)
    return PromotionRecord(entry=entry, path=path, sha256=digest, record=record)
