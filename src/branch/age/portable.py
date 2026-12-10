"""Module-owned adapter for the portable delivered weighted AGE artifact."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch

from branch.models.artifact import (
    ArtifactExpectation,
    ArtifactLimits,
    VerifiedArtifact,
    inspect_artifact,
)
from branch.models.cache import resolve_cached_artifact
from branch.models.errors import ArtifactIntegrityError
from branch.models.manifest import ARTIFACT_SCHEMA
from branch.models.promotion import (
    AGE_PROMOTION_SCHEMA,
    AGE_PROMOTION_SCHEMA_V2,
    load_promotion_record,
)
from .checkpoints import AgePredictor
from .config import (
    AGE_RUNTIME_PROFILES,
    HISTORICAL_RUNTIME_PROFILE,
    SAFE_EVAL_RUNTIME_PROFILE,
    AgeConfig,
    HistoricalRuntimeConfig,
    ModelConfig,
    TilingConfig,
    TrainingConfig,
)
from .models import HistoricalResNet50Scalar
from .preprocessing import legacy_data_treatment, legacy_window_max

PathLike = Union[str, Path]
AGE_HISTORICAL_ARTIFACT_ID = "mep_20260727_age_weighted_resnet50_v1"


def historical_age_config() -> AgeConfig:
    """Return the locked conservative inference contract for the delivered scalar model."""
    return AgeConfig(
        model=ModelConfig(architecture="historical_resnet50_scalar"),
        tiling=TilingConfig(
            profile="minimal_cover_v1",
            tile_size=256,
            overlap=100,
            blend_coefficient=5.0,
            batch_size=1,
        ),
        training=TrainingConfig(
            profile="historical_weighted_scalar",
            target_base="unknown",
            age_target_profile="stored_scalar_v1",
            support_rule="none",
            provisional=True,
            promoted=False,
            selection_scope="internal_validation_only",
            source_independence_verified=False,
            crop_size=256,
            batch_size=1,
        ),
    )


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ArtifactIntegrityError(
            f"AGE artifact {AGE_HISTORICAL_ARTIFACT_ID!r} {label} mismatch: "
            f"expected {expected!r}, got {actual!r}"
        )


def _scientific_value(manifest: Mapping[str, Any], field: str) -> Any:
    record = manifest["scientific_contract"].get(field)
    if not isinstance(record, Mapping) or "value" not in record:
        raise ArtifactIntegrityError(
            f"AGE artifact {AGE_HISTORICAL_ARTIFACT_ID!r} is missing scientific field {field!r}"
        )
    return record["value"]


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    fixed = {
        "artifact_id": AGE_HISTORICAL_ARTIFACT_ID,
        "module": "branch.age",
        "role": "age_estimation",
        "architecture_profile": "age_historical_resnet50_scalar_v1",
        "tensor_keyspace": "branch.age.HistoricalResNet50Scalar/v1",
        "state_entry_count": 414,
        "provisional": True,
        "selection_scope": "internal_validation_only",
        "allowed_use": "provisional_internal_validation_only",
    }
    for field, expected in fixed.items():
        _require_equal(manifest[field], expected, field)
    _require_equal(
        manifest["model_contract"],
        {
            "input_channels": 64,
            "output_channels": 1,
            "output_activation_location": "linear_output",
            "output_structure": "single_tensor",
            "float_dtype": "float32",
            "spatial_divisibility": 32,
            "temporal_history": 64,
        },
        "model_contract",
    )
    _require_equal(
        manifest["inference_contract"],
        {
            "preprocessing_profile": "legacy_window_max_v1",
            "tiling_profile": "minimal_cover_v1",
            "alignment_profile": "source_frame_i_plus_63_v1",
            "postprocessing_profile": "scalar_output_v1",
            "metric_profile": "age_masked_mse_v1",
        },
        "inference_contract",
    )
    scientific = {
        "age_target_profile": "stored_scalar_v1",
        "target_base": "unknown",
        "support_rule": "none",
        "support_ring_footprint": None,
        "promoted": False,
        "source_independence_verified": False,
    }
    for field, expected in scientific.items():
        _require_equal(_scientific_value(manifest, field), expected, f"scientific_contract.{field}")


def _strict_load(model: HistoricalResNet50Scalar, artifact: VerifiedArtifact) -> None:
    if artifact.tensors is None:
        raise ArtifactIntegrityError("AGE portable loading requires verified tensors")
    expected = model.state_dict()
    actual = artifact.tensors
    missing = set(expected) - set(actual)
    unexpected = set(actual) - set(expected)
    if missing or unexpected:
        raise ArtifactIntegrityError(
            f"AGE artifact state keys mismatch; missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    for key, target in expected.items():
        source = actual[key]
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ArtifactIntegrityError(
                f"AGE artifact tensor {key!r} mismatch: expected "
                f"{tuple(target.shape)}/{target.dtype}, got {tuple(source.shape)}/{source.dtype}"
            )
    try:
        model.load_state_dict(actual, strict=True)
    except RuntimeError as exc:
        raise ArtifactIntegrityError(f"AGE artifact strict state loading failed: {exc}") from exc


def load_age_artifact(
    artifact: PathLike,
    device: str = "cpu",
    *,
    allow_provisional: bool = False,
    expectation: Optional[ArtifactExpectation] = None,
    registry_path: Optional[PathLike] = None,
    model_root: Optional[PathLike] = None,
    limits: Optional[ArtifactLimits] = None,
) -> AgePredictor:
    """Load AGE directly into its owner architecture.

    Registry resolution applies a separately hash-pinned promotion overlay to
    the immutable conversion manifest. Explicit path loading still represents
    the provisional conversion artifact and requires ``allow_provisional``.
    """
    promotion = None
    if expectation is None:
        resolved, verified = resolve_cached_artifact(
            str(artifact),
            registry_path=registry_path,
            root=model_root,
            limits=limits,
            load_tensors=True,
        )
        promotion = load_promotion_record(str(artifact), registry_path=registry_path)
        if promotion.entry != resolved.entry:
            raise ArtifactIntegrityError("AGE cache entry disagrees with its promotion record")
    else:
        verified = inspect_artifact(
            artifact,
            expectation=expectation,
            limits=limits,
            load_tensors=True,
        )
    _validate_manifest(verified.manifest)
    if promotion is None and not allow_provisional:
        raise ArtifactIntegrityError(
            "AGE artifact is provisional and requires allow_provisional=True; "
            "selection_scope='internal_validation_only'"
        )
    config = historical_age_config()
    model = HistoricalResNet50Scalar(config.model)
    if sum(parameter.numel() for parameter in model.parameters()) != 148_035_073:
        raise ArtifactIntegrityError("AGE historical architecture parameter-count invariant failed")
    _strict_load(model, verified)
    selection_scope = "internal_validation_only"
    if promotion is not None:
        record = promotion.record
        schema = record.get("schema_version")
        if schema == AGE_PROMOTION_SCHEMA:
            runtime_block = record["stabilized_runtime_validation"]
            selection_scope = "canonical_stabilized_runtime_with_owner_approved_provenance_exception"
            owner_approval = runtime_block["owner_approved_despite_material_non_equivalence"]
        elif schema == AGE_PROMOTION_SCHEMA_V2:
            runtime_block = record["historical_runtime_validation"]
            selection_scope = "canonical_historical_runtime_with_owner_approved_provenance_exception"
            owner_approval = runtime_block["owner_approved_despite_non_bitwise_reproduction"]
            if record["inference_contract"]["runtime_config_sha256"] != HistoricalRuntimeConfig().sha256:
                raise ArtifactIntegrityError(
                    "AGE release record runtime_config_sha256 disagrees with HistoricalRuntimeConfig"
                )
        else:
            raise ArtifactIntegrityError(f"Unsupported AGE release record schema {schema!r}")
        default_runtime = record["inference_contract"]["runtime_profile"]
        if default_runtime not in AGE_RUNTIME_PROFILES:
            raise ArtifactIntegrityError(
                f"AGE release record names an unknown default runtime {default_runtime!r}"
            )
    metadata = {
        "schema_version": ARTIFACT_SCHEMA,
        "artifact_id": verified.manifest["artifact_id"],
        "artifact_sha256": verified.sha256,
        "manifest_sha256": verified.manifest_sha256,
        "preprocessing_profile": "legacy_window_max_v1",
        "tiling_profile": "minimal_cover_v1",
        "temporal_history": 64,
        "max_age_frames": 63,
        "target_base": "unknown",
        "age_target_profile": "stored_scalar_v1",
        "support_rule": "none",
        "support_ring_footprint": None,
        "provisional": promotion is None,
        "promoted": promotion is not None,
        "source_training_provisional": True,
        "selection_scope": selection_scope,
        "source_independence_verified": False,
        "calibration": {
            "support_temperature": 1.0,
            "age_temperature": 1.0,
            "support_threshold": 0.5,
            "classification": "adapter_default_not_source_claim",
        },
    }
    if promotion is not None:
        historical = record["historical_reference_validation"]
        metadata.update(
            {
                "artifact_version": promotion.entry.artifact_version,
                "production_alias": promotion.entry.production_alias,
                "release_record_sha256": promotion.sha256,
                "release_schema_version": schema,
                "default_runtime_profile": default_runtime,
                "promotion_decision": record["canonical"]["decision"],
                "runtime_contract_kind": runtime_block["contract_kind"],
                "historical_numerical_equivalence": runtime_block[
                    "historical_numerical_equivalence_claimed"
                ],
                "owner_approved_historical_non_equivalence": owner_approval,
                "historical_reference_expected_case_count": historical[
                    "expected_case_count"
                ],
                "historical_reference_valid_case_count": historical[
                    "valid_current_epoch_case_count"
                ],
                "historical_reference_missing_case_ids": list(
                    historical["missing_case_ids"]
                ),
                "historical_reference_replacements_generated": historical[
                    "generated_replacement_references"
                ],
                "remote_publication": record["publication"]["remote_publication"],
            }
        )
        if schema == AGE_PROMOTION_SCHEMA_V2:
            # The superseded runtime stays selectable explicitly; its runs carry its own labels.
            superseded = record["superseded_release"]
            metadata.update(
                {
                    "superseded_runtime_profile": superseded["runtime_profile"],
                    "superseded_selection_scope": superseded["selection_scope"],
                    "superseded_runtime_contract_kind": superseded["contract_kind"],
                    "superseded_historical_numerical_equivalence": superseded[
                        "historical_numerical_equivalence_claimed"
                    ],
                }
            )
    return AgePredictor(
        model=model,
        device=device,
        config=config,
        checkpoint_path=verified.path,
        checkpoint_sha256=verified.sha256,
        checkpoint_metadata=metadata,
    )


def predict_historical_age_scalar(
    window: np.ndarray,
    *,
    predictor: AgePredictor,
    runtime: Optional[str] = None,
) -> np.ndarray:
    """Return the delivered model's stored scalar field before display conversion.

    ``runtime`` selects the runtime profile. ``None`` (the default) runs the predictor's
    default runtime: the runtime its release record promotes when the predictor is
    registry-promoted (age-default: ``historical_train_bn_b1_v1``, see
    ``HistoricalRuntimeConfig``, since release record V2 of 2026-10-28), else
    ``safe_eval_minimal_cover_v1``. ``safe_eval_minimal_cover_v1`` stays selectable
    explicitly and reproduces earlier outputs. The historical runtime was validated
    bitwise on CUDA; its CPU results are not validated bitwise.
    """
    if predictor.checkpoint_metadata.get("artifact_id") != AGE_HISTORICAL_ARTIFACT_ID:
        raise ArtifactIntegrityError("Historical AGE scalar inference requires the fixed weighted artifact")
    if not (predictor.provisional or predictor.promoted):
        raise ArtifactIntegrityError(
            "Historical AGE scalar inference requires a provisional or promoted lifecycle record"
        )
    from .inference import resolve_age_runtime

    runtime = resolve_age_runtime(predictor, runtime)
    if runtime == HISTORICAL_RUNTIME_PROFILE:
        from .inference import _historical_predict_window_scalar, historical_tile_unit_count

        settings = HistoricalRuntimeConfig()
        historical = legacy_data_treatment(np.asarray(window))
        rows, columns = historical.shape[-2:]
        total_units = historical_tile_unit_count(1, rows, columns, settings)
        logits, completed = _historical_predict_window_scalar(
            predictor.model,
            historical,
            predictor.device,
            tile_size=settings.tile_size,
            margin=settings.margin,
            coefficient=settings.blend_coefficient,
            tile_batch_size=settings.tile_batch_size,
            progress=None,
            should_cancel=None,
            completed_offset=0,
            total_units=total_units,
            source_frame=63,
            phase="historical_runtime_inference",
        )
        if completed != total_units or set(logits) != {"scalar"}:
            raise RuntimeError("Historical AGE runtime inference did not complete every tile")
        scalar = np.asarray(logits["scalar"])
        if scalar.shape != (1, rows, columns) or scalar.dtype != np.float32:
            raise RuntimeError(
                f"Historical AGE scalar output must be float32 [1,Y,X], got {scalar.shape}/{scalar.dtype}"
            )
        return np.ascontiguousarray(scalar[0], dtype=np.float32)
    normalized = legacy_window_max(np.asarray(window), predictor.config.preprocessing)
    from .inference import _predict_window_logits, tile_unit_count

    rows, columns = normalized.shape[-2:]
    total_units = tile_unit_count(1, rows, columns, predictor.config.tiling)
    logits, completed = _predict_window_logits(
        predictor.model,
        normalized,
        predictor.config,
        predictor.device,
        progress=None,
        should_cancel=None,
        completed_offset=0,
        total_units=total_units,
        source_frame=63,
        phase="historical_release_inference",
    )
    if completed != total_units or set(logits) != {"scalar"}:
        raise RuntimeError("Historical AGE release inference did not complete every tile")
    scalar = np.asarray(logits["scalar"])
    if scalar.shape != (1, rows, columns) or scalar.dtype != np.float32:
        raise RuntimeError(
            f"Historical AGE scalar output must be float32 [1,Y,X], got {scalar.shape}/{scalar.dtype}"
        )
    return np.ascontiguousarray(scalar[0], dtype=np.float32)
