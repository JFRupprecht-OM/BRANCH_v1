"""Closed, canonical manifest contract for portable inference artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Mapping, MutableMapping, Sequence

from .errors import ManifestError

ARTIFACT_SCHEMA = "branch.inference-artifact/v1"
MANIFEST_METADATA_KEY = "branch.manifest"
MANIFEST_DIGEST_METADATA_KEY = "branch.manifest_sha256"

PROVENANCE_CLASSIFICATIONS = frozenset(
    {
        "verified",
        "recorded_but_unverified",
        "contradicted",
        "adapter_default_not_source_claim",
        "unknown",
    }
)

KNOWN_MODULES = frozenset({"branch.seg", "branch.bud", "branch.age"})
KNOWN_ROLES = frozenset(
    {
        "skeleton_segmentation",
        "historical_bud_detection",
        "age_estimation",
        "soma_segmentation",
        "synthetic_test",
    }
)
KNOWN_ARCHITECTURE_PROFILES = frozenset(
    {
        "seg_historical_resnet50_v1",
        "bud_historical_resnet50_v1",
        "age_historical_resnet50_scalar_v1",
        "synthetic_test_v1",
    }
)
KNOWN_TENSOR_KEYSPACES = frozenset(
    {
        "branch.seg.UNetWithResnet50Encoder/v1",
        "branch.bud.HistoricalResNet50Bud/v1",
        "branch.age.HistoricalResNet50Scalar/v1",
        "branch.models.synthetic/v1",
    }
)

_TOP_LEVEL_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_id",
        "artifact_version",
        "module",
        "role",
        "architecture_profile",
        "tensor_keyspace",
        "state_entry_count",
        "model_contract",
        "inference_contract",
        "source",
        "conversion",
        "scientific_contract",
        "allowed_use",
        "provisional",
        "selection_scope",
        "known_blockers",
    }
)
_MODEL_FIELDS = frozenset(
    {
        "input_channels",
        "output_channels",
        "output_activation_location",
        "output_structure",
        "float_dtype",
        "spatial_divisibility",
        "temporal_history",
    }
)
_INFERENCE_FIELDS = frozenset(
    {
        "preprocessing_profile",
        "tiling_profile",
        "alignment_profile",
        "postprocessing_profile",
        "metric_profile",
    }
)
_SOURCE_FIELDS = frozenset(
    {
        "delivery_id",
        "path",
        "sha256",
        "byte_size",
        "serialization_kind",
        "cuda_storage_tag",
        "duplicates",
        "retained_archive_object_id",
        "source_snapshots",
        "configs",
    }
)
_SOURCE_SNAPSHOT_FIELDS = frozenset({"path", "sha256", "import_spelling"})
_CONFIG_FIELDS = frozenset(
    {"path", "sha256", "classification", "raw_archive_object_id"}
)
_CONVERSION_FIELDS = frozenset(
    {
        "converter_commit",
        "converter_clean",
        "converter_sha256",
        "recipe_sha256",
        "schema_sha256",
        "command",
        "run_id",
        "timestamp_utc",
        "operating_system",
        "versions",
        "dependency_lock_sha256",
        "isolation_image_digest",
        "assertions",
    }
)
_VERSION_FIELDS = frozenset(
    {"python", "pytorch", "torchvision", "numpy", "safetensors"}
)
_ASSERTION_FIELDS = frozenset(
    {
        "source_signature_verified",
        "mapping_name_position_agree",
        "strict_load",
        "tensor_readback_equal",
        "legacy_output_equal",
        "portable_output_equal",
        "input_seed",
        "input_sha256",
        "validation_log_sha256",
    }
)
_PROVENANCE_FIELDS = frozenset({"value", "classification", "evidence"})

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")
_VERSION = re.compile(r"^[1-9][0-9]*(?:\.[0-9]+){0,2}$")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{label} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ManifestError(f"{label} keys must be strings")
    return value


def _exact_fields(value: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    missing = expected - set(value)
    unknown = set(value) - expected
    if missing:
        raise ManifestError(f"{label} is missing field(s): {', '.join(sorted(missing))}")
    if unknown:
        raise ManifestError(f"{label} has unknown field(s): {', '.join(sorted(unknown))}")


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ManifestError(f"{label} must be a non-empty, trimmed string")
    if "\x00" in value:
        raise ManifestError(f"{label} must not contain NUL")
    return value


def _identifier(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _IDENTIFIER.fullmatch(result):
        raise ManifestError(f"{label} must be a lowercase portable identifier")
    return result


def _digest(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _HEX64.fullmatch(result):
        raise ManifestError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _git_commit(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _GIT_COMMIT.fullmatch(result):
        raise ManifestError(f"{label} must be a full 40- or 64-character Git object ID")
    return result


def _positive_integer(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ManifestError(f"{label} must be a positive integer")
    return value


def _boolean(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ManifestError(f"{label} must be a boolean")
    return value


def _string_list(value: Any, label: str, *, allow_empty: bool = True) -> Sequence[str]:
    if not isinstance(value, list) or (not allow_empty and not value):
        suffix = "non-empty " if not allow_empty else ""
        raise ManifestError(f"{label} must be a {suffix}list")
    result = [_text(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if len(result) != len(set(result)):
        raise ManifestError(f"{label} must not contain duplicates")
    return result


def _finite_json(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ManifestError(f"{label} must not contain NaN or Infinity")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _finite_json(item, f"{label}[{index}]")
        return
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ManifestError(f"{label} object keys must be strings")
        for key, item in value.items():
            _finite_json(item, f"{label}.{key}")
        return
    raise ManifestError(f"{label} contains unsupported JSON value {type(value).__name__}")


def _validate_provenance(value: Any, label: str) -> None:
    record = _mapping(value, label)
    _exact_fields(record, _PROVENANCE_FIELDS, label)
    if record["classification"] not in PROVENANCE_CLASSIFICATIONS:
        raise ManifestError(
            f"{label}.classification must be one of {', '.join(sorted(PROVENANCE_CLASSIFICATIONS))}"
        )
    _text(record["evidence"], f"{label}.evidence")
    _finite_json(record["value"], f"{label}.value")


def validate_manifest(value: Mapping[str, Any]) -> MutableMapping[str, Any]:
    """Validate and return a primitive copy of a v1 inference manifest."""
    manifest = dict(_mapping(value, "manifest"))
    _exact_fields(manifest, _TOP_LEVEL_FIELDS, "manifest")
    if manifest["schema_version"] != ARTIFACT_SCHEMA:
        raise ManifestError(
            f"Unsupported artifact schema {manifest['schema_version']!r}; expected {ARTIFACT_SCHEMA!r}"
        )
    _identifier(manifest["artifact_id"], "manifest.artifact_id")
    version = _text(manifest["artifact_version"], "manifest.artifact_version")
    if not _VERSION.fullmatch(version):
        raise ManifestError("manifest.artifact_version must be a numeric semantic version")
    if manifest["module"] not in KNOWN_MODULES:
        raise ManifestError(f"Unknown artifact module {manifest['module']!r}")
    if manifest["role"] not in KNOWN_ROLES:
        raise ManifestError(f"Unknown artifact role {manifest['role']!r}")
    if manifest["architecture_profile"] not in KNOWN_ARCHITECTURE_PROFILES:
        raise ManifestError(
            f"Unknown architecture profile {manifest['architecture_profile']!r}"
        )
    if manifest["tensor_keyspace"] not in KNOWN_TENSOR_KEYSPACES:
        raise ManifestError(f"Unknown tensor keyspace {manifest['tensor_keyspace']!r}")
    _positive_integer(manifest["state_entry_count"], "manifest.state_entry_count")

    model = _mapping(manifest["model_contract"], "manifest.model_contract")
    _exact_fields(model, _MODEL_FIELDS, "manifest.model_contract")
    _positive_integer(model["input_channels"], "manifest.model_contract.input_channels")
    _positive_integer(model["output_channels"], "manifest.model_contract.output_channels")
    if model["output_activation_location"] not in ("in_model_sigmoid", "linear_output"):
        raise ManifestError("manifest.model_contract.output_activation_location is unsupported")
    if model["output_structure"] not in ("single_tensor", "single_element_list"):
        raise ManifestError("manifest.model_contract.output_structure is unsupported")
    if model["float_dtype"] != "float32":
        raise ManifestError("Portable v1 models require model_contract.float_dtype='float32'")
    _positive_integer(
        model["spatial_divisibility"], "manifest.model_contract.spatial_divisibility"
    )
    if model["temporal_history"] is not None:
        _positive_integer(
            model["temporal_history"], "manifest.model_contract.temporal_history"
        )

    inference = _mapping(manifest["inference_contract"], "manifest.inference_contract")
    _exact_fields(inference, _INFERENCE_FIELDS, "manifest.inference_contract")
    allowed_profiles = {
        "preprocessing_profile": {
            "legacy_divide_255_v1",
            "legacy_sample_max_v1",
            "legacy_pair_max_v1",
            "legacy_window_max_v1",
        },
        "tiling_profile": {"legacy_sigmoid_stitch_v1", "minimal_cover_v1"},
        "alignment_profile": {"same_size_zero_pad_v1", "source_frame_i_plus_63_v1"},
        "postprocessing_profile": {"probability_output_v1", "scalar_output_v1"},
        "metric_profile": {
            "seg_historical_tolerant_jaccard_v1",
            "bud_legacy_2025_v1",
            "age_masked_mse_v1",
            "synthetic_parity_only_v1",
        },
    }
    for field, allowed in allowed_profiles.items():
        if inference[field] not in allowed:
            raise ManifestError(f"Unknown {field} {inference[field]!r}")

    source = _mapping(manifest["source"], "manifest.source")
    _exact_fields(source, _SOURCE_FIELDS, "manifest.source")
    _identifier(source["delivery_id"], "manifest.source.delivery_id")
    _text(source["path"], "manifest.source.path")
    _digest(source["sha256"], "manifest.source.sha256")
    _positive_integer(source["byte_size"], "manifest.source.byte_size")
    if source["serialization_kind"] not in (
        "torch_serialized_module",
        "torch_state_dict_bundle",
        "synthetic_test",
    ):
        raise ManifestError("manifest.source.serialization_kind is unsupported")
    _boolean(source["cuda_storage_tag"], "manifest.source.cuda_storage_tag")
    _string_list(source["duplicates"], "manifest.source.duplicates")
    _text(
        source["retained_archive_object_id"],
        "manifest.source.retained_archive_object_id",
    )
    snapshots = source["source_snapshots"]
    if not isinstance(snapshots, list) or not snapshots:
        raise ManifestError("manifest.source.source_snapshots must be a non-empty list")
    for index, raw in enumerate(snapshots):
        label = f"manifest.source.source_snapshots[{index}]"
        snapshot = _mapping(raw, label)
        _exact_fields(snapshot, _SOURCE_SNAPSHOT_FIELDS, label)
        _text(snapshot["path"], f"{label}.path")
        _digest(snapshot["sha256"], f"{label}.sha256")
        if snapshot["import_spelling"] is not None:
            _text(snapshot["import_spelling"], f"{label}.import_spelling")
    configs = source["configs"]
    if not isinstance(configs, list):
        raise ManifestError("manifest.source.configs must be a list")
    for index, raw in enumerate(configs):
        label = f"manifest.source.configs[{index}]"
        config = _mapping(raw, label)
        _exact_fields(config, _CONFIG_FIELDS, label)
        _text(config["path"], f"{label}.path")
        _digest(config["sha256"], f"{label}.sha256")
        if config["classification"] not in PROVENANCE_CLASSIFICATIONS:
            raise ManifestError(f"{label}.classification is unsupported")
        _text(config["raw_archive_object_id"], f"{label}.raw_archive_object_id")

    conversion = _mapping(manifest["conversion"], "manifest.conversion")
    _exact_fields(conversion, _CONVERSION_FIELDS, "manifest.conversion")
    _git_commit(conversion["converter_commit"], "manifest.conversion.converter_commit")
    _boolean(conversion["converter_clean"], "manifest.conversion.converter_clean")
    for field in (
        "converter_sha256",
        "recipe_sha256",
        "schema_sha256",
        "dependency_lock_sha256",
    ):
        _digest(conversion[field], f"manifest.conversion.{field}")
    for field in (
        "command",
        "run_id",
        "timestamp_utc",
        "operating_system",
        "isolation_image_digest",
    ):
        _text(conversion[field], f"manifest.conversion.{field}")
    versions = _mapping(conversion["versions"], "manifest.conversion.versions")
    _exact_fields(versions, _VERSION_FIELDS, "manifest.conversion.versions")
    for field in sorted(_VERSION_FIELDS):
        _text(versions[field], f"manifest.conversion.versions.{field}")
    assertions = _mapping(conversion["assertions"], "manifest.conversion.assertions")
    _exact_fields(assertions, _ASSERTION_FIELDS, "manifest.conversion.assertions")
    for field in (
        "source_signature_verified",
        "mapping_name_position_agree",
        "strict_load",
        "tensor_readback_equal",
        "legacy_output_equal",
        "portable_output_equal",
    ):
        if assertions[field] is not True:
            raise ManifestError(f"manifest.conversion.assertions.{field} must be true")
    if type(assertions["input_seed"]) is not int or assertions["input_seed"] < 0:
        raise ManifestError("manifest.conversion.assertions.input_seed must be nonnegative")
    _digest(assertions["input_sha256"], "manifest.conversion.assertions.input_sha256")
    _digest(
        assertions["validation_log_sha256"],
        "manifest.conversion.assertions.validation_log_sha256",
    )

    scientific = _mapping(manifest["scientific_contract"], "manifest.scientific_contract")
    for key, record in scientific.items():
        _identifier(key, f"manifest.scientific_contract key {key!r}")
        _validate_provenance(record, f"manifest.scientific_contract.{key}")
    _text(manifest["allowed_use"], "manifest.allowed_use")
    _boolean(manifest["provisional"], "manifest.provisional")
    _text(manifest["selection_scope"], "manifest.selection_scope")
    _string_list(manifest["known_blockers"], "manifest.known_blockers")
    _finite_json(manifest, "manifest")
    return manifest


def canonical_manifest_json(value: Mapping[str, Any]) -> str:
    """Return the only accepted UTF-8 JSON representation of a manifest."""
    manifest = validate_manifest(value)
    return json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def manifest_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_manifest_json(value).encode("utf-8"))


def parse_canonical_manifest(text: str, *, maximum_bytes: int) -> MutableMapping[str, Any]:
    """Parse a canonical manifest while rejecting duplicate keys and non-finite values."""
    if not isinstance(text, str):
        raise ManifestError("Embedded branch.manifest metadata must be a string")
    encoded = text.encode("utf-8")
    if not encoded or len(encoded) > maximum_bytes:
        raise ManifestError(
            f"Embedded manifest is empty or exceeds the {maximum_bytes}-byte limit"
        )

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ManifestError(f"Embedded manifest contains duplicate key {key!r}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ManifestError(f"Embedded manifest contains forbidden constant {value}")

    try:
        payload = json.loads(
            text,
            object_pairs_hook=pairs,
            parse_constant=invalid_constant,
        )
    except ManifestError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Embedded manifest is invalid UTF-8 JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ManifestError("Embedded manifest must contain a JSON object")
    canonical = canonical_manifest_json(payload)
    if text != canonical:
        raise ManifestError("Embedded manifest JSON is not canonical")
    return dict(payload)
