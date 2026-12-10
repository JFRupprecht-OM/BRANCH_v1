"""Strict recipes, approvals, and image locks for isolated conversion."""

from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
import re
from typing import Any, Mapping, MutableMapping, Optional, Sequence, Union


PathLike = Union[str, Path]
RECIPE_SCHEMA = "branch.legacy-conversion-recipe/v1"
AUTHORIZATION_SCHEMA = "branch.model-conversion-authorization/v1"
IMAGE_LOCK_SCHEMA = "branch.model-conversion-image-lock/v1"
LOAD_CONSUMPTION_LEDGER_SCHEMA = (
    "branch.model-conversion-load-consumption-ledger/v1"
)
LOAD_CONSUMPTION_RECEIPT_SCHEMA = (
    "branch.model-conversion-load-consumption-receipt/v1"
)

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")
_IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_PROVENANCE = frozenset(
    {
        "verified",
        "recorded_but_unverified",
        "contradicted",
        "adapter_default_not_source_claim",
        "unknown",
    }
)

_RECIPE_FIELDS = frozenset(
    {
        "schema_version",
        "artifact_id",
        "artifact_version",
        "module",
        "role",
        "architecture_profile",
        "tensor_keyspace",
        "allowed_use",
        "provisional",
        "selection_scope",
        "known_blockers",
        "source",
        "model_contract",
        "inference_contract",
        "target",
        "parity",
        "scientific_contract",
    }
)
_SOURCE_FIELDS = frozenset(
    {
        "delivery_id",
        "checkpoint_relative_path",
        "sha256",
        "byte_size",
        "serialization_kind",
        "cuda_storage_tag",
        "duplicates",
        "legacy_import_spelling",
        "legacy_class_name",
        "loader_policy",
        "bundle_fields",
        "source_signature",
        "source_snapshots",
        "configs",
    }
)
_SIGNATURE_FIELDS = frozenset(
    {"model_choice", "n_inputs", "n_outputs", "sigmoid", "n_steps"}
)
_SNAPSHOT_FIELDS = frozenset(
    {
        "delivery_relative_path",
        "mount_relative_path",
        "sha256",
        "import_spelling",
        "classification",
    }
)
_CONFIG_FIELDS = frozenset(
    {
        "delivery_relative_path",
        "mount_relative_path",
        "sha256",
        "byte_size",
        "classification",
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
_TARGET_FIELDS = frozenset(
    {"state_entry_count", "parameter_count", "n_inputs", "n_outputs", "sigmoid"}
)
_PARITY_FIELDS = frozenset({"input_seed", "input_shape"})
_PROVENANCE_FIELDS = frozenset({"value", "classification", "evidence"})

_AUTH_FIELDS = frozenset(
    {
        "schema_version",
        "authorization_id",
        "recorded_utc",
        "evidence",
        "authorizing_principal",
        "checkpoint_trust",
        "legacy_source_execution",
        "local_derived_artifacts",
        "retention",
        "isolation",
        "validation_rights",
        "publication",
    }
)
_TRUST_FIELDS = frozenset(
    {"artifact_id", "sha256", "trusted", "allow_pickle_deserialization"}
)
_SOURCE_AUTH_FIELDS = frozenset({"authorized", "scope"})
_DERIVED_FIELDS = frozenset({"authorized", "scope", "redistribution"})
_RETENTION_FIELDS = frozenset(
    {"approved", "archive_id", "access_control", "retention_period", "object_ids"}
)
_ISOLATION_FIELDS = frozenset(
    {
        "approved",
        "platform",
        "image_digest",
        "dependency_lock_sha256",
        "resource_policy",
        "mount_policy",
        "operator",
        "log_retention",
    }
)
_VALIDATION_FIELDS = frozenset({"local_use_authorized", "fixture_retention_authorized", "scope"})
_PUBLICATION_FIELDS = frozenset({"authorized", "scope", "private_host_policy_id"})

_IMAGE_FIELDS = frozenset(
    {
        "schema_version",
        "status",
        "image_reference",
        "image_digest",
        "platform",
        "dependency_lock_path",
        "dependency_lock_sha256",
        "approved_by",
        "approved_at",
    }
)
_LOAD_LEDGER_FIELDS = frozenset(
    {
        "schema_version",
        "ledger_id",
        "recorded_utc",
        "evidence",
        "authorization_id",
        "authorization_sha256",
        "operator",
        "receipt_root",
        "entries",
    }
)
_LOAD_LEDGER_ENTRY_FIELDS = frozenset(
    {
        "artifact_id",
        "source_sha256",
        "state",
        "prior_consumption_record_path",
        "prior_consumption_record_sha256",
    }
)
_LOAD_RECEIPT_FIELDS = frozenset(
    {
        "schema_version",
        "state",
        "ledger_id",
        "ledger_path",
        "ledger_sha256",
        "authorization_id",
        "authorization_path",
        "authorization_sha256",
        "artifact_id",
        "source_sha256",
        "run_id",
        "operator",
        "command_record",
        "orchestrator_started_path",
        "orchestrator_started_sha256",
        "claimed_utc",
    }
)
_LOAD_RECEIPT_ROOT = ("data", "outputs", "model_conversion", "load_consumption")


class RecordError(ValueError):
    """Raised for malformed or incomplete conversion-control records."""


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise RecordError(f"{label} must be an object with string keys")
    return value


def _exact(value: Mapping[str, Any], expected: frozenset[str], label: str) -> None:
    missing = expected - set(value)
    unknown = set(value) - expected
    if missing:
        raise RecordError(f"{label} is missing field(s): {', '.join(sorted(missing))}")
    if unknown:
        raise RecordError(f"{label} has unknown field(s): {', '.join(sorted(unknown))}")


def _text(value: Any, label: str, *, optional: bool = False) -> Optional[str]:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
        raise RecordError(f"{label} must be a non-empty, trimmed string")
    return value


def _identifier(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _IDENTIFIER.fullmatch(result):
        raise RecordError(f"{label} must be a lowercase portable identifier")
    return result


def _digest(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _HEX64.fullmatch(result):
        raise RecordError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise RecordError(f"{label} must be a boolean")
    return value


def _positive(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise RecordError(f"{label} must be a positive integer")
    return value


def _strings(value: Any, label: str) -> list[str]:
    if not isinstance(value, list):
        raise RecordError(f"{label} must be a list")
    result = [_text(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if len(result) != len(set(result)):
        raise RecordError(f"{label} must not contain duplicates")
    return result


def safe_relative_path(value: Any, label: str) -> str:
    result = _text(value, label)
    if chr(92) in result:
        raise RecordError(f"{label} must use forward slashes")
    path = PurePosixPath(result)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise RecordError(f"{label} must be a safe relative path")
    return result


def _finite(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RecordError(f"{label} must not contain NaN or Infinity")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _finite(item, f"{label}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise RecordError(f"{label} keys must be strings")
            _finite(item, f"{label}.{key}")
        return
    raise RecordError(f"{label} contains unsupported JSON value {type(value).__name__}")


def _read_json(path: PathLike, label: str) -> MutableMapping[str, Any]:
    target = Path(path).expanduser().resolve()
    try:
        text = target.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise RecordError(f"{label} was not found: {target}") from exc

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise RecordError(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    def invalid(value):
        raise RecordError(f"{label} contains forbidden constant {value}")

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    except RecordError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RecordError(f"{label} is not valid UTF-8 JSON: {exc}") from exc
    _finite(value, label)
    return dict(_object(value, label))


def _validate_model_contract(value: Any, label: str) -> None:
    item = _object(value, label)
    _exact(item, _MODEL_FIELDS, label)
    _positive(item["input_channels"], f"{label}.input_channels")
    _positive(item["output_channels"], f"{label}.output_channels")
    if item["output_activation_location"] not in ("in_model_sigmoid", "linear_output"):
        raise RecordError(f"{label}.output_activation_location is unsupported")
    if item["output_structure"] not in ("single_tensor", "single_element_list"):
        raise RecordError(f"{label}.output_structure is unsupported")
    if item["float_dtype"] != "float32":
        raise RecordError(f"{label}.float_dtype must be 'float32'")
    _positive(item["spatial_divisibility"], f"{label}.spatial_divisibility")
    if item["temporal_history"] is not None:
        _positive(item["temporal_history"], f"{label}.temporal_history")


def validate_recipe(value: Mapping[str, Any]) -> MutableMapping[str, Any]:
    recipe = dict(_object(value, "recipe"))
    _exact(recipe, _RECIPE_FIELDS, "recipe")
    if recipe["schema_version"] != RECIPE_SCHEMA:
        raise RecordError(f"Unsupported recipe schema {recipe['schema_version']!r}")
    _identifier(recipe["artifact_id"], "recipe.artifact_id")
    _text(recipe["artifact_version"], "recipe.artifact_version")
    if recipe["module"] not in ("branch.seg", "branch.bud", "branch.age"):
        raise RecordError("recipe.module is unsupported")
    for field in ("role", "architecture_profile"):
        _identifier(recipe[field], f"recipe.{field}")
    _text(recipe["tensor_keyspace"], "recipe.tensor_keyspace")
    _text(recipe["allowed_use"], "recipe.allowed_use")
    _bool(recipe["provisional"], "recipe.provisional")
    _text(recipe["selection_scope"], "recipe.selection_scope")
    _strings(recipe["known_blockers"], "recipe.known_blockers")

    source = _object(recipe["source"], "recipe.source")
    _exact(source, _SOURCE_FIELDS, "recipe.source")
    _identifier(source["delivery_id"], "recipe.source.delivery_id")
    safe_relative_path(
        source["checkpoint_relative_path"], "recipe.source.checkpoint_relative_path"
    )
    _digest(source["sha256"], "recipe.source.sha256")
    _positive(source["byte_size"], "recipe.source.byte_size")
    if source["serialization_kind"] not in (
        "torch_serialized_module",
        "torch_state_dict_bundle",
    ):
        raise RecordError("recipe.source.serialization_kind is unsupported")
    _bool(source["cuda_storage_tag"], "recipe.source.cuda_storage_tag")
    _strings(source["duplicates"], "recipe.source.duplicates")
    _text(source["legacy_import_spelling"], "recipe.source.legacy_import_spelling")
    _text(source["legacy_class_name"], "recipe.source.legacy_class_name")
    if source["loader_policy"] not in (
        "trusted_serialized_module",
        "weights_only_state_dict_bundle",
    ):
        raise RecordError("recipe.source.loader_policy is unsupported")
    expected_policy = (
        "trusted_serialized_module"
        if source["serialization_kind"] == "torch_serialized_module"
        else "weights_only_state_dict_bundle"
    )
    if source["loader_policy"] != expected_policy:
        raise RecordError("recipe source serialization_kind and loader_policy disagree")
    bundle_fields = _strings(source["bundle_fields"], "recipe.source.bundle_fields")
    if expected_policy == "weights_only_state_dict_bundle" and not bundle_fields:
        raise RecordError("A state-dict bundle recipe requires exact bundle_fields")
    if expected_policy == "trusted_serialized_module" and bundle_fields:
        raise RecordError("A serialized-module recipe must have empty bundle_fields")
    signature = _object(source["source_signature"], "recipe.source.source_signature")
    _exact(signature, _SIGNATURE_FIELDS, "recipe.source.source_signature")
    if signature["model_choice"] is not None:
        _text(signature["model_choice"], "recipe.source.source_signature.model_choice")
    _positive(signature["n_inputs"], "recipe.source.source_signature.n_inputs")
    _positive(signature["n_outputs"], "recipe.source.source_signature.n_outputs")
    _bool(signature["sigmoid"], "recipe.source.source_signature.sigmoid")
    if signature["n_steps"] is not None:
        _positive(signature["n_steps"], "recipe.source.source_signature.n_steps")

    snapshots = source["source_snapshots"]
    if not isinstance(snapshots, list) or not snapshots:
        raise RecordError("recipe.source.source_snapshots must be a non-empty list")
    snapshot_mounts = []
    for index, raw in enumerate(snapshots):
        label = f"recipe.source.source_snapshots[{index}]"
        snapshot = _object(raw, label)
        _exact(snapshot, _SNAPSHOT_FIELDS, label)
        safe_relative_path(snapshot["delivery_relative_path"], f"{label}.delivery_relative_path")
        snapshot_mounts.append(
            safe_relative_path(snapshot["mount_relative_path"], f"{label}.mount_relative_path")
        )
        _digest(snapshot["sha256"], f"{label}.sha256")
        if snapshot["import_spelling"] is not None:
            _text(snapshot["import_spelling"], f"{label}.import_spelling")
        if snapshot["classification"] not in _PROVENANCE:
            raise RecordError(f"{label}.classification is unsupported")
    if len(snapshot_mounts) != len(set(snapshot_mounts)):
        raise RecordError("recipe source snapshots contain duplicate mount paths")

    configs = source["configs"]
    if not isinstance(configs, list):
        raise RecordError("recipe.source.configs must be a list")
    config_mounts = []
    for index, raw in enumerate(configs):
        label = f"recipe.source.configs[{index}]"
        config = _object(raw, label)
        _exact(config, _CONFIG_FIELDS, label)
        safe_relative_path(config["delivery_relative_path"], f"{label}.delivery_relative_path")
        config_mounts.append(
            safe_relative_path(config["mount_relative_path"], f"{label}.mount_relative_path")
        )
        _digest(config["sha256"], f"{label}.sha256")
        _positive(config["byte_size"], f"{label}.byte_size")
        if config["classification"] not in _PROVENANCE:
            raise RecordError(f"{label}.classification is unsupported")
    if len(config_mounts) != len(set(config_mounts)):
        raise RecordError("recipe configs contain duplicate mount paths")

    _validate_model_contract(recipe["model_contract"], "recipe.model_contract")
    inference = _object(recipe["inference_contract"], "recipe.inference_contract")
    _exact(inference, _INFERENCE_FIELDS, "recipe.inference_contract")
    for field in sorted(_INFERENCE_FIELDS):
        _text(inference[field], f"recipe.inference_contract.{field}")
    target = _object(recipe["target"], "recipe.target")
    _exact(target, _TARGET_FIELDS, "recipe.target")
    for field in ("state_entry_count", "parameter_count", "n_inputs", "n_outputs"):
        _positive(target[field], f"recipe.target.{field}")
    _bool(target["sigmoid"], "recipe.target.sigmoid")
    if target["n_inputs"] != signature["n_inputs"] or target["n_outputs"] != signature["n_outputs"]:
        raise RecordError("recipe target and source input/output signatures disagree")
    if target["sigmoid"] != signature["sigmoid"]:
        raise RecordError("recipe target and source sigmoid signatures disagree")
    parity = _object(recipe["parity"], "recipe.parity")
    _exact(parity, _PARITY_FIELDS, "recipe.parity")
    if type(parity["input_seed"]) is not int or parity["input_seed"] < 0:
        raise RecordError("recipe.parity.input_seed must be nonnegative")
    shape = parity["input_shape"]
    if not isinstance(shape, list) or len(shape) != 4 or any(type(item) is not int or item <= 0 for item in shape):
        raise RecordError("recipe.parity.input_shape must contain four positive integers")
    if shape[0] != 1 or shape[1] != target["n_inputs"]:
        raise RecordError("recipe parity input must be batch 1 with the target input channels")
    divisor = recipe["model_contract"]["spatial_divisibility"]
    if shape[2] % divisor or shape[3] % divisor:
        raise RecordError("recipe parity spatial dimensions violate model divisibility")

    scientific = _object(recipe["scientific_contract"], "recipe.scientific_contract")
    for key, raw in scientific.items():
        _identifier(key, f"recipe.scientific_contract key {key!r}")
        record = _object(raw, f"recipe.scientific_contract.{key}")
        _exact(record, _PROVENANCE_FIELDS, f"recipe.scientific_contract.{key}")
        if record["classification"] not in _PROVENANCE:
            raise RecordError(f"recipe.scientific_contract.{key}.classification is unsupported")
        _text(record["evidence"], f"recipe.scientific_contract.{key}.evidence")
        _finite(record["value"], f"recipe.scientific_contract.{key}.value")
    return recipe


def load_recipe(path: PathLike) -> MutableMapping[str, Any]:
    return validate_recipe(_read_json(path, "conversion recipe"))


def validate_authorization(value: Mapping[str, Any]) -> MutableMapping[str, Any]:
    record = dict(_object(value, "authorization"))
    _exact(record, _AUTH_FIELDS, "authorization")
    if record["schema_version"] != AUTHORIZATION_SCHEMA:
        raise RecordError(f"Unsupported authorization schema {record['schema_version']!r}")
    _identifier(record["authorization_id"], "authorization.authorization_id")
    for field in ("recorded_utc", "evidence", "authorizing_principal"):
        _text(record[field], f"authorization.{field}")
    trust = record["checkpoint_trust"]
    if not isinstance(trust, list) or not trust:
        raise RecordError("authorization.checkpoint_trust must be a non-empty list")
    ids = []
    for index, raw in enumerate(trust):
        label = f"authorization.checkpoint_trust[{index}]"
        item = _object(raw, label)
        _exact(item, _TRUST_FIELDS, label)
        ids.append(_identifier(item["artifact_id"], f"{label}.artifact_id"))
        _digest(item["sha256"], f"{label}.sha256")
        _bool(item["trusted"], f"{label}.trusted")
        _bool(item["allow_pickle_deserialization"], f"{label}.allow_pickle_deserialization")
    if len(ids) != len(set(ids)):
        raise RecordError("authorization.checkpoint_trust contains duplicate artifact IDs")
    for field, fields in (
        ("legacy_source_execution", _SOURCE_AUTH_FIELDS),
        ("local_derived_artifacts", _DERIVED_FIELDS),
        ("retention", _RETENTION_FIELDS),
        ("isolation", _ISOLATION_FIELDS),
        ("validation_rights", _VALIDATION_FIELDS),
        ("publication", _PUBLICATION_FIELDS),
    ):
        item = _object(record[field], f"authorization.{field}")
        _exact(item, fields, f"authorization.{field}")
    _bool(record["legacy_source_execution"]["authorized"], "authorization.legacy_source_execution.authorized")
    _text(record["legacy_source_execution"]["scope"], "authorization.legacy_source_execution.scope")
    _bool(record["local_derived_artifacts"]["authorized"], "authorization.local_derived_artifacts.authorized")
    for field in ("scope", "redistribution"):
        _text(record["local_derived_artifacts"][field], f"authorization.local_derived_artifacts.{field}")
    retention = record["retention"]
    _bool(retention["approved"], "authorization.retention.approved")
    for field in ("archive_id", "access_control", "retention_period"):
        _text(retention[field], f"authorization.retention.{field}", optional=True)
    object_ids = _object(retention["object_ids"], "authorization.retention.object_ids")
    for path, object_id in object_ids.items():
        safe_relative_path(path, f"authorization.retention.object_ids key {path!r}")
        _text(object_id, f"authorization.retention.object_ids[{path!r}]")
    isolation = record["isolation"]
    _bool(isolation["approved"], "authorization.isolation.approved")
    for field in (
        "platform",
        "resource_policy",
        "mount_policy",
        "operator",
        "log_retention",
    ):
        _text(isolation[field], f"authorization.isolation.{field}", optional=True)
    if isolation["image_digest"] is not None and not _IMAGE_DIGEST.fullmatch(isolation["image_digest"]):
        raise RecordError("authorization.isolation.image_digest must be sha256:<64 lowercase hex>")
    if isolation["dependency_lock_sha256"] is not None:
        _digest(isolation["dependency_lock_sha256"], "authorization.isolation.dependency_lock_sha256")
    validation = record["validation_rights"]
    _bool(validation["local_use_authorized"], "authorization.validation_rights.local_use_authorized")
    _bool(validation["fixture_retention_authorized"], "authorization.validation_rights.fixture_retention_authorized")
    _text(validation["scope"], "authorization.validation_rights.scope")
    publication = record["publication"]
    _bool(publication["authorized"], "authorization.publication.authorized")
    _text(publication["scope"], "authorization.publication.scope")
    _text(publication["private_host_policy_id"], "authorization.publication.private_host_policy_id", optional=True)
    return record


def load_authorization(path: PathLike) -> MutableMapping[str, Any]:
    return validate_authorization(_read_json(path, "conversion authorization"))


def validate_image_lock(value: Mapping[str, Any]) -> MutableMapping[str, Any]:
    record = dict(_object(value, "image lock"))
    _exact(record, _IMAGE_FIELDS, "image lock")
    if record["schema_version"] != IMAGE_LOCK_SCHEMA:
        raise RecordError(f"Unsupported image-lock schema {record['schema_version']!r}")
    if record["status"] not in ("pending", "approved", "revoked"):
        raise RecordError("image lock status must be pending, approved, or revoked")
    _text(record["image_reference"], "image_lock.image_reference", optional=True)
    if record["image_digest"] is not None and not _IMAGE_DIGEST.fullmatch(record["image_digest"]):
        raise RecordError("image_lock.image_digest must be sha256:<64 lowercase hex>")
    _text(record["platform"], "image_lock.platform")
    safe_relative_path(record["dependency_lock_path"], "image_lock.dependency_lock_path")
    _digest(record["dependency_lock_sha256"], "image_lock.dependency_lock_sha256")
    _text(record["approved_by"], "image_lock.approved_by", optional=True)
    _text(record["approved_at"], "image_lock.approved_at", optional=True)
    if record["status"] == "approved":
        required = ("image_reference", "image_digest", "approved_by", "approved_at")
        if any(record[field] is None for field in required):
            raise RecordError("An approved image lock requires reference, digest, approver, and time")
        expected_suffix = "@" + record["image_digest"]
        if not record["image_reference"].endswith(expected_suffix):
            raise RecordError("Approved image reference must be pinned to image_digest")
    return record


def load_image_lock(path: PathLike) -> MutableMapping[str, Any]:
    return validate_image_lock(_read_json(path, "conversion image lock"))


def validate_load_consumption_ledger(
    value: Mapping[str, Any],
) -> MutableMapping[str, Any]:
    """Validate an immutable owner-issued checkpoint-load ledger."""
    record = dict(_object(value, "load consumption ledger"))
    _exact(record, _LOAD_LEDGER_FIELDS, "load consumption ledger")
    if record["schema_version"] != LOAD_CONSUMPTION_LEDGER_SCHEMA:
        raise RecordError(
            "Unsupported load-consumption ledger schema "
            f"{record['schema_version']!r}"
        )
    _identifier(record["ledger_id"], "load_consumption_ledger.ledger_id")
    for field in ("recorded_utc", "evidence", "operator"):
        _text(record[field], f"load_consumption_ledger.{field}")
    _identifier(
        record["authorization_id"],
        "load_consumption_ledger.authorization_id",
    )
    _digest(
        record["authorization_sha256"],
        "load_consumption_ledger.authorization_sha256",
    )
    receipt_root = safe_relative_path(
        record["receipt_root"],
        "load_consumption_ledger.receipt_root",
    )
    if PurePosixPath(receipt_root).parts[:4] != _LOAD_RECEIPT_ROOT:
        raise RecordError(
            "load_consumption_ledger.receipt_root must be under "
            "data/outputs/model_conversion/load_consumption"
        )

    entries = record["entries"]
    if not isinstance(entries, list) or not entries:
        raise RecordError(
            "load_consumption_ledger.entries must be a non-empty list"
        )
    artifact_ids = []
    for index, raw in enumerate(entries):
        label = f"load_consumption_ledger.entries[{index}]"
        item = _object(raw, label)
        _exact(item, _LOAD_LEDGER_ENTRY_FIELDS, label)
        artifact_ids.append(_identifier(item["artifact_id"], f"{label}.artifact_id"))
        _digest(item["source_sha256"], f"{label}.source_sha256")
        if item["state"] not in ("available", "consumed"):
            raise RecordError(f"{label}.state must be available or consumed")
        prior_path = _text(
            item["prior_consumption_record_path"],
            f"{label}.prior_consumption_record_path",
            optional=True,
        )
        prior_sha256 = _text(
            item["prior_consumption_record_sha256"],
            f"{label}.prior_consumption_record_sha256",
            optional=True,
        )
        if item["state"] == "available":
            if prior_path is not None or prior_sha256 is not None:
                raise RecordError(
                    f"{label} must not claim prior consumption while available"
                )
        else:
            if prior_path is None or prior_sha256 is None:
                raise RecordError(
                    f"{label} must identify immutable prior-consumption evidence"
                )
            safe_relative_path(prior_path, f"{label}.prior_consumption_record_path")
            _digest(prior_sha256, f"{label}.prior_consumption_record_sha256")
    if len(artifact_ids) != len(set(artifact_ids)):
        raise RecordError(
            "load_consumption_ledger.entries contains duplicate artifact IDs"
        )
    return record


def load_consumption_ledger(path: PathLike) -> MutableMapping[str, Any]:
    return validate_load_consumption_ledger(
        _read_json(path, "load consumption ledger")
    )


def validate_load_consumption_receipt(
    value: Mapping[str, Any],
) -> MutableMapping[str, Any]:
    """Validate an immutable receipt created before a worker launch."""
    record = dict(_object(value, "load consumption receipt"))
    _exact(record, _LOAD_RECEIPT_FIELDS, "load consumption receipt")
    if record["schema_version"] != LOAD_CONSUMPTION_RECEIPT_SCHEMA:
        raise RecordError(
            "Unsupported load-consumption receipt schema "
            f"{record['schema_version']!r}"
        )
    if record["state"] != "consumed":
        raise RecordError("load_consumption_receipt.state must be consumed")
    for field in ("ledger_id", "authorization_id", "artifact_id", "run_id"):
        _identifier(record[field], f"load_consumption_receipt.{field}")
    for field in (
        "ledger_path",
        "authorization_path",
        "orchestrator_started_path",
    ):
        safe_relative_path(record[field], f"load_consumption_receipt.{field}")
    for field in (
        "ledger_sha256",
        "authorization_sha256",
        "source_sha256",
        "orchestrator_started_sha256",
    ):
        _digest(record[field], f"load_consumption_receipt.{field}")
    for field in ("operator", "command_record", "claimed_utc"):
        _text(record[field], f"load_consumption_receipt.{field}")
    return record


def load_consumption_receipt(path: PathLike) -> MutableMapping[str, Any]:
    return validate_load_consumption_receipt(
        _read_json(path, "load consumption receipt")
    )


def load_consumption_blockers(
    recipe: Mapping[str, Any],
    authorization: Mapping[str, Any],
    authorization_sha256: str,
    ledger: Mapping[str, Any],
) -> list[str]:
    """Return blockers that bind one load opportunity to exact controls."""
    blockers: list[str] = []
    if ledger["authorization_id"] != authorization["authorization_id"]:
        blockers.append("load_consumption_authorization_id_mismatch")
    if ledger["authorization_sha256"] != authorization_sha256:
        blockers.append("load_consumption_authorization_digest_mismatch")
    if ledger["operator"] != authorization["isolation"]["operator"]:
        blockers.append("load_consumption_operator_mismatch")
    matches = [
        item
        for item in ledger["entries"]
        if item["artifact_id"] == recipe["artifact_id"]
    ]
    if not matches:
        blockers.append("load_consumption_entry_missing")
    else:
        entry = matches[0]
        if entry["source_sha256"] != recipe["source"]["sha256"]:
            blockers.append("load_consumption_source_digest_mismatch")
        if entry["state"] != "available":
            blockers.append("load_consumption_already_consumed")
    return sorted(set(blockers))


def authorization_blockers(
    recipe: Mapping[str, Any],
    authorization: Mapping[str, Any],
    image_lock: Mapping[str, Any],
) -> list[str]:
    """Return explicit Phase-0 blockers; an empty list authorizes worker launch."""
    blockers: list[str] = []
    trust = [
        item
        for item in authorization["checkpoint_trust"]
        if item["artifact_id"] == recipe["artifact_id"]
    ]
    if not trust:
        blockers.append("checkpoint_trust_record_missing")
    else:
        item = trust[0]
        if item["sha256"] != recipe["source"]["sha256"]:
            blockers.append("checkpoint_trust_digest_mismatch")
        if not item["trusted"]:
            blockers.append("checkpoint_not_trusted")
        if (
            recipe["source"]["loader_policy"] == "trusted_serialized_module"
            and not item["allow_pickle_deserialization"]
        ):
            blockers.append("pickle_deserialization_not_authorized")
    if not authorization["legacy_source_execution"]["authorized"]:
        blockers.append("legacy_source_execution_not_authorized")
    if not authorization["local_derived_artifacts"]["authorized"]:
        blockers.append("local_derived_artifact_not_authorized")
    if not authorization["validation_rights"]["local_use_authorized"]:
        blockers.append("local_validation_use_not_authorized")

    retention = authorization["retention"]
    if not retention["approved"]:
        blockers.append("immutable_retention_not_approved")
    for field in ("archive_id", "access_control", "retention_period"):
        if retention[field] is None:
            blockers.append(f"retention_{field}_missing")
    required_paths = [recipe["source"]["checkpoint_relative_path"]]
    required_paths.extend(
        item["delivery_relative_path"] for item in recipe["source"]["source_snapshots"]
    )
    required_paths.extend(
        item["delivery_relative_path"] for item in recipe["source"]["configs"]
    )
    for path in required_paths:
        if path not in retention["object_ids"]:
            blockers.append(f"retention_object_id_missing:{path}")

    isolation = authorization["isolation"]
    if not isolation["approved"]:
        blockers.append("disposable_runner_not_approved")
    for field in (
        "platform",
        "image_digest",
        "dependency_lock_sha256",
        "resource_policy",
        "mount_policy",
        "operator",
        "log_retention",
    ):
        if isolation[field] is None:
            blockers.append(f"isolation_{field}_missing")
    if image_lock["status"] != "approved":
        blockers.append("conversion_image_not_approved")
    if image_lock["image_digest"] != isolation["image_digest"]:
        blockers.append("authorization_image_digest_mismatch")
    if image_lock["dependency_lock_sha256"] != isolation["dependency_lock_sha256"]:
        blockers.append("authorization_dependency_lock_mismatch")
    return sorted(set(blockers))
