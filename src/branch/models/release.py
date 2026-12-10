"""Strict, science-free records for non-skipping portable-model release gates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import sys
from typing import Any, Dict, Mapping, MutableMapping, Optional, Sequence, Union

import numpy as np
import torch

from .artifact import ArtifactExpectation, VerifiedArtifact, inspect_artifact
from .errors import ReleaseValidationError

PathLike = Union[str, Path]

CONVERSION_COMPLETION_SCHEMA = "branch.model-conversion-run-completed/v1"
WORKER_COMPLETION_SCHEMA = "branch.model-conversion-worker-completed/v1"
FIXTURE_SET_SCHEMA = "branch.model-release-fixture-set/v1"
RELEASE_AUTHORIZATION_SCHEMA = "branch.model-release-authorization/v1"
RELEASE_STARTED_SCHEMA = "branch.model-release-run-started/v1"
RELEASE_COMPLETED_SCHEMA = "branch.model-release-run-completed/v1"
RELEASE_FAILED_SCHEMA = "branch.model-release-run-failed/v1"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")
_RUN_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")


@dataclass(frozen=True)
class ArtifactProfile:
    artifact_id: str
    artifact_version: str
    module: str
    role: str
    architecture_profile: str
    expected_case_count: Optional[int]
    expected_file_keys: tuple[str, ...]
    allowed_use: str
    selection_scope: str
    provisional: bool
    source_sha256: str
    trusted_checkpoint_load_policy: str


ARTIFACT_PROFILES: Mapping[str, ArtifactProfile] = {
    "mep_20260727_seg_skeleton_resnet50_v1": ArtifactProfile(
        artifact_id="mep_20260727_seg_skeleton_resnet50_v1",
        artifact_version="1.0.0",
        module="branch.seg",
        role="skeleton_segmentation",
        architecture_profile="seg_historical_resnet50_v1",
        expected_case_count=34,
        expected_file_keys=("input", "reference_prediction", "truth"),
        allowed_use="private compatibility inference and benchmark validation",
        selection_scope="private_compatibility_only",
        provisional=False,
        source_sha256="cb89e319f4ec7482f1ca420a119c6ba40697fe5cb3dadea8e3a49628b5075a5f",
        trusted_checkpoint_load_policy="trusted_serialized_module_weights_only_false_cpu",
    ),
    "mep_20260727_bud_historical_resnet50_v1": ArtifactProfile(
        artifact_id="mep_20260727_bud_historical_resnet50_v1",
        artifact_version="1.0.0",
        module="branch.bud",
        role="historical_bud_detection",
        architecture_profile="bud_historical_resnet50_v1",
        expected_case_count=26,
        expected_file_keys=("input", "reference_prediction", "skeleton", "truth"),
        allowed_use="legacy_compatibility_only",
        selection_scope="historical_26_movie_characterization_only",
        provisional=True,
        source_sha256="59223183f967c1292ed1ac798ac32d8f69ad8ae47aec3c672dfe16b3e0a54a7c",
        trusted_checkpoint_load_policy="trusted_serialized_module_weights_only_false_cpu",
    ),
    "mep_20260727_age_weighted_resnet50_v1": ArtifactProfile(
        artifact_id="mep_20260727_age_weighted_resnet50_v1",
        artifact_version="1.0.0",
        module="branch.age",
        role="age_estimation",
        architecture_profile="age_historical_resnet50_scalar_v1",
        expected_case_count=33,
        expected_file_keys=("input", "reference_prediction", "truth"),
        allowed_use="provisional_internal_validation_only",
        selection_scope="internal_validation_only",
        provisional=True,
        source_sha256="a9aba9ed5de8256c9bfa9615f7c79d8459918d1586a23008999763ba1e5ae53d",
        trusted_checkpoint_load_policy="weights_only_state_dict_bundle_cpu",
    ),
    "mep_20260727_seg_soma_2025_resnet50_v1": ArtifactProfile(
        artifact_id="mep_20260727_seg_soma_2025_resnet50_v1",
        artifact_version="1.0.0",
        module="branch.seg",
        role="soma_segmentation",
        architecture_profile="seg_historical_resnet50_v1",
        expected_case_count=None,
        expected_file_keys=(),
        allowed_use="conversion parity only",
        selection_scope="conversion_parity_only",
        provisional=True,
        source_sha256="e8f55ff0495972df2a8f47ed1c732aca1a16c7383d768377def5107f39fbde66",
        trusted_checkpoint_load_policy="trusted_serialized_module_weights_only_false_cpu",
    ),
}


@dataclass(frozen=True)
class ConversionRun:
    root: Path
    completion_path: Path
    record: Mapping[str, Any]
    worker_record: Mapping[str, Any]
    profile: ArtifactProfile
    artifact_path: Path
    expectation: ArtifactExpectation
    verified: VerifiedArtifact
    conversion_authorization_id: str


@dataclass(frozen=True)
class FixtureFile:
    store: str
    path: str
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class FixtureCase:
    case_id: str
    files: Mapping[str, FixtureFile]


@dataclass(frozen=True)
class FixtureSet:
    path: Path
    sha256: str
    fixture_set_id: str
    artifact_id: str
    artifact_sha256: str
    artifact_manifest_sha256: str
    conversion_run_id: str
    conversion_authorization_id: str
    release_authorization_id: str
    rights_record_id: str
    retained_fixture_archive_id: str
    dataset_id: str
    reference_environment: Mapping[str, str]
    rtol: float
    atol: float
    cases: tuple[FixtureCase, ...]


@dataclass(frozen=True)
class ReleaseAuthorization:
    path: Path
    record: Mapping[str, Any]


@dataclass(frozen=True)
class ResolvedFixtureCase:
    case_id: str
    files: Mapping[str, Path]
    records: Mapping[str, FixtureFile]


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        raise ReleaseValidationError(f"{label} must be an object with string keys")
    return value


def _exact(value: Mapping[str, Any], fields: Sequence[str], label: str) -> None:
    expected = set(fields)
    missing = expected - set(value)
    unknown = set(value) - expected
    if missing:
        raise ReleaseValidationError(
            f"{label} is missing field(s): {', '.join(sorted(missing))}"
        )
    if unknown:
        raise ReleaseValidationError(
            f"{label} has unknown field(s): {', '.join(sorted(unknown))}"
        )


def _text(value: Any, label: str, *, optional: bool = False) -> Optional[str]:
    if optional and value is None:
        return None
    if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
        raise ReleaseValidationError(f"{label} must be a non-empty, trimmed string")
    return value


def _identifier(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _IDENTIFIER.fullmatch(result):
        raise ReleaseValidationError(f"{label} must be a lowercase portable identifier")
    return result


def _digest(value: Any, label: str) -> str:
    result = _text(value, label)
    if not _HEX64.fullmatch(result):
        raise ReleaseValidationError(f"{label} must be a lowercase SHA-256 digest")
    return result


def _positive(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ReleaseValidationError(f"{label} must be a positive integer")
    return value


def _bool(value: Any, label: str) -> bool:
    if type(value) is not bool:
        raise ReleaseValidationError(f"{label} must be a boolean")
    return value


def _finite(value: Any, label: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ReleaseValidationError(f"{label} must not contain NaN or Infinity")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _finite(item, f"{label}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ReleaseValidationError(f"{label} object keys must be strings")
            _finite(item, f"{label}.{key}")
        return
    raise ReleaseValidationError(
        f"{label} contains unsupported JSON value {type(value).__name__}"
    )


def _read_json(path: PathLike, label: str) -> tuple[Path, MutableMapping[str, Any]]:
    target = Path(path).expanduser().resolve()
    try:
        raw = target.read_bytes()
    except FileNotFoundError as exc:
        raise ReleaseValidationError(f"{label} was not found: {target}") from exc
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ReleaseValidationError(f"{label} is not UTF-8: {exc}") from exc

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ReleaseValidationError(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    def invalid(value):
        raise ReleaseValidationError(f"{label} contains forbidden constant {value}")

    try:
        value = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    except ReleaseValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise ReleaseValidationError(f"{label} is invalid JSON: {exc}") from exc
    _finite(value, label)
    return target, dict(_object(value, label))


def _safe_relative(value: Any, label: str) -> str:
    result = _text(value, label)
    if "\\" in result:
        raise ReleaseValidationError(f"{label} must use forward slashes")
    path = PurePosixPath(result)
    if path.is_absolute() or not path.parts or any(part in ("", ".", "..") for part in path.parts):
        raise ReleaseValidationError(f"{label} must be a safe relative path")
    return result


def _inside(root: Path, relative: str, label: str) -> Path:
    target = (root / Path(*PurePosixPath(relative).parts)).resolve()
    try:
        target.relative_to(root.resolve())
    except ValueError as exc:
        raise ReleaseValidationError(f"{label} escapes its declared root") from exc
    return target


def _require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise ReleaseValidationError(f"{label} was not found: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ReleaseValidationError(
            f"{label} SHA-256 mismatch: expected {expected}, got {actual}"
        )


_CONVERSION_FIELDS = (
    "schema_version", "run_id", "artifact_id", "artifact_version", "state",
    "artifact_path", "artifact_byte_size", "artifact_sha256", "manifest_sha256",
    "worker_completion_sha256", "orchestrator_started_sha256", "stdout_sha256",
    "stderr_sha256", "converter_commit", "converter_clean", "isolation_image_digest",
    "retained_source_archive_id", "registrable", "registered",
    "release_validation_completed", "scientifically_promoted", "skipped",
)

_WORKER_FIELDS = (
    "schema_version", "run_id", "artifact_id", "artifact_version", "artifact_path",
    "artifact_byte_size", "artifact_sha256", "manifest_sha256", "recipe_sha256",
    "authorization_id", "retained_source_archive_id", "converter_commit",
    "converter_clean", "isolation_image_digest", "trusted_checkpoint_sha256",
    "trusted_checkpoint_load_policy", "validation_attestation_sha256",
    "parity_report_sha256", "environment_report_sha256", "worker_events_sha256",
    "registrable",
)


def load_conversion_run(path: PathLike, *, artifact_id: Optional[str] = None) -> ConversionRun:
    """Reverify a clean completed conversion and its retained records without pickle."""
    supplied = Path(path).expanduser().resolve()
    completion_path = supplied / "completed.json" if supplied.is_dir() else supplied
    completion_path, record = _read_json(completion_path, "conversion completion")
    _exact(record, _CONVERSION_FIELDS, "conversion completion")
    if record["schema_version"] != CONVERSION_COMPLETION_SCHEMA:
        raise ReleaseValidationError(
            f"Unsupported conversion completion schema {record['schema_version']!r}"
        )
    run_root = completion_path.parent.resolve()
    run_id = _identifier(record["run_id"], "conversion completion.run_id")
    current_id = _identifier(record["artifact_id"], "conversion completion.artifact_id")
    if artifact_id is not None and current_id != artifact_id:
        raise ReleaseValidationError(
            f"Conversion run artifact ID mismatch: expected {artifact_id!r}, got {current_id!r}"
        )
    profile = ARTIFACT_PROFILES.get(current_id)
    if profile is None:
        raise ReleaseValidationError(f"Unknown conversion artifact profile {current_id!r}")
    if record["artifact_version"] != profile.artifact_version:
        raise ReleaseValidationError("Conversion artifact version disagrees with its fixed profile")
    if record["state"] != "conversion_validated":
        raise ReleaseValidationError("Conversion run is not in conversion_validated state")
    if record["skipped"] != 0:
        raise ReleaseValidationError("Conversion completion must record skipped=0")
    if record["converter_clean"] is not True or record["registrable"] is not True:
        raise ReleaseValidationError("Release validation requires a clean registrable conversion run")
    if record["registered"] is not False or record["release_validation_completed"] is not False:
        raise ReleaseValidationError("Initial conversion completion has an invalid later lifecycle state")
    if record["scientifically_promoted"] is not False:
        raise ReleaseValidationError("Conversion must not imply scientific promotion")
    for field in (
        "artifact_sha256", "manifest_sha256", "worker_completion_sha256",
        "orchestrator_started_sha256", "stdout_sha256", "stderr_sha256",
    ):
        _digest(record[field], f"conversion completion.{field}")
    byte_size = _positive(record["artifact_byte_size"], "conversion completion.artifact_byte_size")
    converter_commit = _text(record["converter_commit"], "conversion completion.converter_commit")
    if not _HEX40.fullmatch(converter_commit):
        raise ReleaseValidationError("Conversion completion.converter_commit must be a lowercase Git commit")
    image_digest = _text(
        record["isolation_image_digest"],
        "conversion completion.isolation_image_digest",
    )
    if not _IMAGE_DIGEST.fullmatch(image_digest):
        raise ReleaseValidationError(
            "Conversion completion.isolation_image_digest must be an immutable sha256 digest"
        )
    retained_archive = _identifier(
        record["retained_source_archive_id"],
        "conversion completion.retained_source_archive_id",
    )
    artifact_relative = _safe_relative(record["artifact_path"], "conversion completion.artifact_path")
    if artifact_relative != "worker/model.safetensors":
        raise ReleaseValidationError("Conversion completion artifact_path must be worker/model.safetensors")

    worker_path = run_root / "worker" / "worker_completed.json"
    _require_hash(worker_path, record["worker_completion_sha256"], "worker completion")
    _, worker = _read_json(worker_path, "worker completion")
    _exact(worker, _WORKER_FIELDS, "worker completion")
    if worker["schema_version"] != WORKER_COMPLETION_SCHEMA:
        raise ReleaseValidationError(
            f"Unsupported worker completion schema {worker['schema_version']!r}"
        )
    matching = {
        "run_id": run_id,
        "artifact_id": current_id,
        "artifact_version": profile.artifact_version,
        "artifact_byte_size": byte_size,
        "artifact_sha256": record["artifact_sha256"],
        "manifest_sha256": record["manifest_sha256"],
        "retained_source_archive_id": record["retained_source_archive_id"],
        "converter_commit": record["converter_commit"],
        "converter_clean": True,
        "isolation_image_digest": record["isolation_image_digest"],
        "registrable": True,
    }
    for field, expected in matching.items():
        if worker[field] != expected:
            raise ReleaseValidationError(
                f"Worker completion {field} mismatch: expected {expected!r}, got {worker[field]!r}"
            )
    if worker["artifact_path"] != "model.safetensors":
        raise ReleaseValidationError("Worker artifact path must be model.safetensors")
    _digest(worker["recipe_sha256"], "worker completion.recipe_sha256")
    trusted_checkpoint_sha256 = _digest(
        worker["trusted_checkpoint_sha256"],
        "worker completion.trusted_checkpoint_sha256",
    )
    if trusted_checkpoint_sha256 != profile.source_sha256:
        raise ReleaseValidationError(
            "Worker completion trusted checkpoint digest disagrees with the fixed artifact profile"
        )
    load_policy = _text(
        worker["trusted_checkpoint_load_policy"],
        "worker completion.trusted_checkpoint_load_policy",
    )
    if load_policy != profile.trusted_checkpoint_load_policy:
        raise ReleaseValidationError(
            "Worker completion trusted checkpoint load policy disagrees with the fixed artifact profile"
        )
    for name, digest_field in (
        ("validation_attestation.json", "validation_attestation_sha256"),
        ("parity_report.json", "parity_report_sha256"),
        ("environment.json", "environment_report_sha256"),
        ("worker_events.jsonl", "worker_events_sha256"),
    ):
        expected = _digest(worker[digest_field], f"worker completion.{digest_field}")
        _require_hash(run_root / "worker" / name, expected, name)
    for name, digest_field in (
        ("orchestrator_started.json", "orchestrator_started_sha256"),
        ("stdout.log", "stdout_sha256"),
        ("stderr.log", "stderr_sha256"),
    ):
        _require_hash(run_root / name, record[digest_field], name)

    artifact_path = _inside(run_root, artifact_relative, "conversion artifact")
    expectation = ArtifactExpectation(
        artifact_id=current_id,
        artifact_version=profile.artifact_version,
        module=profile.module,
        role=profile.role,
        architecture_profile=profile.architecture_profile,
        byte_size=byte_size,
        sha256=record["artifact_sha256"],
        manifest_sha256=record["manifest_sha256"],
    )
    verified = inspect_artifact(
        artifact_path,
        expectation=expectation,
        load_tensors=False,
    )
    if verified.manifest["conversion"]["run_id"] != run_id:
        raise ReleaseValidationError("Artifact manifest run ID disagrees with conversion completion")
    if verified.manifest["conversion"]["converter_clean"] is not True:
        raise ReleaseValidationError("Artifact manifest does not record a clean converter")
    manifest_fixed = {
        "source.sha256": (verified.manifest["source"]["sha256"], profile.source_sha256),
        "source.retained_archive_object_id": (
            verified.manifest["source"]["retained_archive_object_id"],
            retained_archive,
        ),
        "conversion.converter_commit": (
            verified.manifest["conversion"]["converter_commit"],
            converter_commit,
        ),
        "conversion.isolation_image_digest": (
            verified.manifest["conversion"]["isolation_image_digest"],
            image_digest,
        ),
        "allowed_use": (verified.manifest["allowed_use"], profile.allowed_use),
        "selection_scope": (
            verified.manifest["selection_scope"],
            profile.selection_scope,
        ),
        "provisional": (verified.manifest["provisional"], profile.provisional),
    }
    for label, (actual, expected) in manifest_fixed.items():
        if actual != expected:
            raise ReleaseValidationError(
                f"Artifact manifest {label} mismatch: expected {expected!r}, got {actual!r}"
            )
    if (
        verified.manifest["conversion"]["assertions"]["validation_log_sha256"]
        != worker["validation_attestation_sha256"]
    ):
        raise ReleaseValidationError(
            "Artifact manifest does not pin the retained validation attestation"
        )
    return ConversionRun(
        root=run_root,
        completion_path=completion_path,
        record=record,
        worker_record=worker,
        profile=profile,
        artifact_path=artifact_path,
        expectation=expectation,
        verified=verified,
        conversion_authorization_id=_identifier(
            worker["authorization_id"], "worker completion.authorization_id"
        ),
    )


_FIXTURE_TOP_FIELDS = (
    "schema_version", "fixture_set_id", "artifact_id", "artifact_sha256",
    "artifact_manifest_sha256", "conversion_run_id", "conversion_authorization_id",
    "release_authorization_id", "rights_record_id", "retained_fixture_archive_id",
    "dataset_id", "reference_environment", "tolerance", "case_count", "cases",
)
_REFERENCE_ENVIRONMENT_FIELDS = (
    "environment_id", "operating_system", "python", "pytorch", "torchvision",
    "numpy", "safetensors", "device",
)
_CASE_FIELDS = ("case_id", "files")
_FILE_FIELDS = ("store", "path", "byte_size", "sha256")


def load_fixture_set(path: PathLike, conversion: ConversionRun) -> FixtureSet:
    """Load a closed, artifact-pinned case manifest without touching fixture arrays."""
    target, value = _read_json(path, "release fixture set")
    _exact(value, _FIXTURE_TOP_FIELDS, "release fixture set")
    if value["schema_version"] != FIXTURE_SET_SCHEMA:
        raise ReleaseValidationError(
            f"Unsupported release fixture-set schema {value['schema_version']!r}"
        )
    fixture_set_id = _identifier(value["fixture_set_id"], "release fixture set.fixture_set_id")
    fixed = {
        "artifact_id": conversion.profile.artifact_id,
        "artifact_sha256": conversion.expectation.sha256,
        "artifact_manifest_sha256": conversion.expectation.manifest_sha256,
        "conversion_run_id": conversion.record["run_id"],
        "conversion_authorization_id": conversion.conversion_authorization_id,
    }
    for field, expected in fixed.items():
        if value[field] != expected:
            raise ReleaseValidationError(
                f"Release fixture set {field} mismatch: expected {expected!r}, got {value[field]!r}"
            )
    release_authorization_id = _identifier(
        value["release_authorization_id"], "release fixture set.release_authorization_id"
    )
    rights_record_id = _identifier(value["rights_record_id"], "release fixture set.rights_record_id")
    retained_fixture_archive_id = _identifier(
        value["retained_fixture_archive_id"],
        "release fixture set.retained_fixture_archive_id",
    )
    dataset_id = _identifier(value["dataset_id"], "release fixture set.dataset_id")
    environment = _object(value["reference_environment"], "release fixture set.reference_environment")
    _exact(environment, _REFERENCE_ENVIRONMENT_FIELDS, "release fixture set.reference_environment")
    for field in _REFERENCE_ENVIRONMENT_FIELDS:
        _text(environment[field], f"release fixture set.reference_environment.{field}")
    tolerance = _object(value["tolerance"], "release fixture set.tolerance")
    _exact(tolerance, ("rtol", "atol"), "release fixture set.tolerance")
    rtol, atol = tolerance["rtol"], tolerance["atol"]
    if type(rtol) is not float or rtol != 1e-5:
        raise ReleaseValidationError("Release fixture rtol must be exactly 1e-5")
    if type(atol) is not float or atol != 1e-6:
        raise ReleaseValidationError("Release fixture atol must be exactly 1e-6")
    count = _positive(value["case_count"], "release fixture set.case_count")
    expected_count = conversion.profile.expected_case_count
    if expected_count is None:
        raise ReleaseValidationError(
            f"Artifact {conversion.profile.artifact_id!r} has no release-validation path"
        )
    if count != expected_count:
        raise ReleaseValidationError(
            f"Release fixture case count mismatch: expected {expected_count}, got {count}"
        )
    raw_cases = value["cases"]
    if not isinstance(raw_cases, list) or len(raw_cases) != count:
        raise ReleaseValidationError("Release fixture cases must match case_count exactly")
    cases = []
    case_ids = []
    expected_keys = set(conversion.profile.expected_file_keys)
    for index, raw_case in enumerate(raw_cases):
        label = f"release fixture set.cases[{index}]"
        case = _object(raw_case, label)
        _exact(case, _CASE_FIELDS, label)
        case_id = _text(case["case_id"], f"{label}.case_id")
        case_ids.append(case_id)
        raw_files = _object(case["files"], f"{label}.files")
        if set(raw_files) != expected_keys:
            raise ReleaseValidationError(
                f"{label}.files must contain exactly {', '.join(sorted(expected_keys))}"
            )
        files: Dict[str, FixtureFile] = {}
        for key in sorted(raw_files):
            file_label = f"{label}.files.{key}"
            item = _object(raw_files[key], file_label)
            _exact(item, _FILE_FIELDS, file_label)
            store = item["store"]
            if store not in ("dataset", "reference"):
                raise ReleaseValidationError(f"{file_label}.store must be dataset or reference")
            files[key] = FixtureFile(
                store=store,
                path=_safe_relative(item["path"], f"{file_label}.path"),
                byte_size=_positive(item["byte_size"], f"{file_label}.byte_size"),
                sha256=_digest(item["sha256"], f"{file_label}.sha256"),
            )
        cases.append(FixtureCase(case_id=case_id, files=files))
    if len(case_ids) != len(set(case_ids)):
        raise ReleaseValidationError("Release fixture case IDs must be unique")
    if case_ids != sorted(case_ids):
        raise ReleaseValidationError("Release fixture cases must be sorted by case_id")
    return FixtureSet(
        path=target,
        sha256=sha256_file(target),
        fixture_set_id=fixture_set_id,
        artifact_id=value["artifact_id"],
        artifact_sha256=value["artifact_sha256"],
        artifact_manifest_sha256=value["artifact_manifest_sha256"],
        conversion_run_id=value["conversion_run_id"],
        conversion_authorization_id=value["conversion_authorization_id"],
        release_authorization_id=release_authorization_id,
        rights_record_id=rights_record_id,
        retained_fixture_archive_id=retained_fixture_archive_id,
        dataset_id=dataset_id,
        reference_environment=dict(environment),
        rtol=rtol,
        atol=atol,
        cases=tuple(cases),
    )


_RELEASE_AUTH_FIELDS = (
    "schema_version", "authorization_id", "artifact_id", "artifact_sha256",
    "artifact_manifest_sha256", "conversion_run_id", "conversion_authorization_id",
    "rights_record_id", "retained_fixture_archive_id", "validation_authorized",
    "fixture_retention_authorized", "allowed_users", "allowed_use", "redistribution",
    "publication_authorized", "private_host_policy_id", "recorded_by", "recorded_at",
    "evidence",
)


def load_release_authorization(
    path: PathLike,
    conversion: ConversionRun,
    fixtures: FixtureSet,
) -> ReleaseAuthorization:
    target, value = _read_json(path, "model release authorization")
    _exact(value, _RELEASE_AUTH_FIELDS, "model release authorization")
    if value["schema_version"] != RELEASE_AUTHORIZATION_SCHEMA:
        raise ReleaseValidationError(
            f"Unsupported model release authorization schema {value['schema_version']!r}"
        )
    fixed = {
        "authorization_id": fixtures.release_authorization_id,
        "artifact_id": conversion.profile.artifact_id,
        "artifact_sha256": conversion.expectation.sha256,
        "artifact_manifest_sha256": conversion.expectation.manifest_sha256,
        "conversion_run_id": conversion.record["run_id"],
        "conversion_authorization_id": conversion.conversion_authorization_id,
        "rights_record_id": fixtures.rights_record_id,
        "retained_fixture_archive_id": fixtures.retained_fixture_archive_id,
        "allowed_use": conversion.profile.allowed_use,
    }
    for field, expected in fixed.items():
        if value[field] != expected:
            raise ReleaseValidationError(
                f"Model release authorization {field} mismatch: expected {expected!r}, got {value[field]!r}"
            )
    if value["validation_authorized"] is not True:
        raise ReleaseValidationError("Model release validation is not authorized")
    if value["fixture_retention_authorized"] is not True:
        raise ReleaseValidationError("Model-derived fixture retention is not authorized")
    users = value["allowed_users"]
    if not isinstance(users, list) or not users:
        raise ReleaseValidationError("Model release authorization requires allowed_users")
    for index, user in enumerate(users):
        _text(user, f"model release authorization.allowed_users[{index}]")
    if len(users) != len(set(users)):
        raise ReleaseValidationError("Model release authorization allowed_users contains duplicates")
    if value["redistribution"] not in ("none", "private_only"):
        raise ReleaseValidationError("Model release redistribution must be none or private_only")
    _bool(value["publication_authorized"], "model release authorization.publication_authorized")
    host_policy = _text(
        value["private_host_policy_id"],
        "model release authorization.private_host_policy_id",
        optional=True,
    )
    if value["publication_authorized"] and host_policy is None:
        raise ReleaseValidationError("Authorized publication requires a private_host_policy_id")
    for field in ("recorded_by", "recorded_at", "evidence"):
        _text(value[field], f"model release authorization.{field}")
    return ReleaseAuthorization(path=target, record=value)


_CONVERSION_AUTH_FIELDS = (
    "schema_version", "authorization_id", "recorded_utc", "evidence",
    "authorizing_principal", "checkpoint_trust", "legacy_source_execution",
    "local_derived_artifacts", "retention", "isolation", "validation_rights",
    "publication",
)
_CHECKPOINT_TRUST_FIELDS = (
    "artifact_id", "sha256", "trusted", "allow_pickle_deserialization",
)
_RETENTION_FIELDS = (
    "approved", "archive_id", "access_control", "retention_period", "object_ids",
)
_ISOLATION_FIELDS = (
    "approved", "platform", "image_digest", "dependency_lock_sha256",
    "resource_policy", "mount_policy", "operator", "log_retention",
)


def validate_conversion_authorization_for_release(
    path: PathLike,
    conversion: ConversionRun,
) -> Mapping[str, Any]:
    target, value = _read_json(path, "conversion authorization")
    _exact(value, _CONVERSION_AUTH_FIELDS, "conversion authorization")
    if value["schema_version"] != "branch.model-conversion-authorization/v1":
        raise ReleaseValidationError("Conversion authorization schema is unsupported")
    if value["authorization_id"] != conversion.conversion_authorization_id:
        raise ReleaseValidationError("Conversion authorization ID disagrees with worker completion")
    for field in ("recorded_utc", "evidence", "authorizing_principal"):
        _text(value[field], f"conversion authorization.{field}")

    trust = value["checkpoint_trust"]
    if not isinstance(trust, list) or not trust:
        raise ReleaseValidationError("Conversion authorization.checkpoint_trust must be a non-empty list")
    trust_by_id = {}
    for index, raw_item in enumerate(trust):
        label = f"conversion authorization.checkpoint_trust[{index}]"
        item = _object(raw_item, label)
        _exact(item, _CHECKPOINT_TRUST_FIELDS, label)
        item_id = _identifier(item["artifact_id"], f"{label}.artifact_id")
        if item_id in trust_by_id:
            raise ReleaseValidationError("Conversion authorization checkpoint trust IDs must be unique")
        _digest(item["sha256"], f"{label}.sha256")
        _bool(item["trusted"], f"{label}.trusted")
        _bool(item["allow_pickle_deserialization"], f"{label}.allow_pickle_deserialization")
        trust_by_id[item_id] = item
    relevant = trust_by_id.get(conversion.profile.artifact_id)
    if relevant is None:
        raise ReleaseValidationError("Conversion authorization omits the converted artifact trust record")
    if relevant["sha256"] != conversion.profile.source_sha256 or relevant["trusted"] is not True:
        raise ReleaseValidationError("Conversion authorization does not trust the exact converted checkpoint")
    expected_pickle = (
        conversion.profile.trusted_checkpoint_load_policy
        == "trusted_serialized_module_weights_only_false_cpu"
    )
    if relevant["allow_pickle_deserialization"] is not expected_pickle:
        raise ReleaseValidationError(
            "Conversion authorization pickle policy disagrees with the fixed checkpoint load policy"
        )

    source_execution = _object(
        value["legacy_source_execution"],
        "conversion authorization.legacy_source_execution",
    )
    _exact(source_execution, ("authorized", "scope"), "conversion authorization.legacy_source_execution")
    if source_execution["authorized"] is not True:
        raise ReleaseValidationError("Legacy source execution is not authorized")
    _text(source_execution["scope"], "conversion authorization.legacy_source_execution.scope")

    derived = _object(
        value["local_derived_artifacts"],
        "conversion authorization.local_derived_artifacts",
    )
    _exact(
        derived,
        ("authorized", "scope", "redistribution"),
        "conversion authorization.local_derived_artifacts",
    )
    if derived["authorized"] is not True:
        raise ReleaseValidationError("Local derived model artifacts are not authorized")
    _text(derived["scope"], "conversion authorization.local_derived_artifacts.scope")
    if derived["redistribution"] not in ("none", "private_only"):
        raise ReleaseValidationError("Derived-artifact redistribution must be none or private_only")

    rights = _object(value["validation_rights"], "conversion authorization.validation_rights")
    _exact(
        rights,
        ("local_use_authorized", "fixture_retention_authorized", "scope"),
        "conversion authorization.validation_rights",
    )
    if rights["local_use_authorized"] is not True:
        raise ReleaseValidationError("Local validation use is not authorized")
    if rights["fixture_retention_authorized"] is not True:
        raise ReleaseValidationError("Conversion authorization does not permit fixture retention")
    _text(rights["scope"], "conversion authorization.validation_rights.scope")

    retention = _object(value["retention"], "conversion authorization.retention")
    _exact(retention, _RETENTION_FIELDS, "conversion authorization.retention")
    if retention["approved"] is not True:
        raise ReleaseValidationError("Immutable conversion retention is not approved")
    if retention["archive_id"] != conversion.record["retained_source_archive_id"]:
        raise ReleaseValidationError("Retained source archive ID disagrees with conversion completion")
    for field in ("access_control", "retention_period"):
        _text(retention[field], f"conversion authorization.retention.{field}")
    object_ids = _object(retention["object_ids"], "conversion authorization.retention.object_ids")
    if not object_ids:
        raise ReleaseValidationError("Immutable conversion retention requires retained object IDs")
    for key, object_id in object_ids.items():
        _text(key, "conversion authorization.retention.object_ids key")
        _text(object_id, f"conversion authorization.retention.object_ids[{key!r}]")

    isolation = _object(value["isolation"], "conversion authorization.isolation")
    _exact(isolation, _ISOLATION_FIELDS, "conversion authorization.isolation")
    if isolation["approved"] is not True:
        raise ReleaseValidationError("Disposable conversion isolation is not approved")
    if isolation["image_digest"] != conversion.record["isolation_image_digest"]:
        raise ReleaseValidationError("Approved isolation image disagrees with conversion completion")
    dependency_digest = _digest(
        isolation["dependency_lock_sha256"],
        "conversion authorization.isolation.dependency_lock_sha256",
    )
    if dependency_digest != conversion.verified.manifest["conversion"]["dependency_lock_sha256"]:
        raise ReleaseValidationError("Approved dependency lock disagrees with the artifact manifest")
    for field in ("platform", "resource_policy", "mount_policy", "operator", "log_retention"):
        _text(isolation[field], f"conversion authorization.isolation.{field}")

    publication = _object(value["publication"], "conversion authorization.publication")
    _exact(
        publication,
        ("authorized", "scope", "private_host_policy_id"),
        "conversion authorization.publication",
    )
    _bool(publication["authorized"], "conversion authorization.publication.authorized")
    _text(publication["scope"], "conversion authorization.publication.scope")
    publication_policy = _text(
        publication["private_host_policy_id"],
        "conversion authorization.publication.private_host_policy_id",
        optional=True,
    )
    if publication["authorized"] and publication_policy is None:
        raise ReleaseValidationError("Authorized publication requires a private host policy")
    return {
        "path": str(target),
        "sha256": sha256_file(target),
        "authorization_id": value["authorization_id"],
    }


def resolve_fixture_cases(
    fixtures: FixtureSet,
    *,
    dataset_root: PathLike,
    reference_root: Optional[PathLike],
) -> tuple[ResolvedFixtureCase, ...]:
    """Resolve and hash every declared input before model loading; no case may skip."""
    dataset = Path(dataset_root).expanduser().resolve()
    if not dataset.is_dir():
        raise ReleaseValidationError(f"Release dataset root was not found: {dataset}")
    reference = None if reference_root is None else Path(reference_root).expanduser().resolve()
    if reference is not None and not reference.is_dir():
        raise ReleaseValidationError(f"Release reference root was not found: {reference}")
    resolved = []
    for case in fixtures.cases:
        files: Dict[str, Path] = {}
        for key, record in case.files.items():
            root = dataset if record.store == "dataset" else reference
            if root is None:
                raise ReleaseValidationError(
                    f"Fixture case {case.case_id!r} file {key!r} requires --reference-root"
                )
            target = _inside(root, record.path, f"fixture case {case.case_id!r} file {key!r}")
            if target.is_symlink() or not target.is_file():
                raise ReleaseValidationError(
                    f"Fixture case {case.case_id!r} file {key!r} is not a regular non-symlink file: {target}"
                )
            actual_size = target.stat().st_size
            if actual_size != record.byte_size:
                raise ReleaseValidationError(
                    f"Fixture case {case.case_id!r} file {key!r} size mismatch: "
                    f"expected {record.byte_size}, got {actual_size}"
                )
            _require_hash(target, record.sha256, f"fixture case {case.case_id!r} file {key!r}")
            files[key] = target
        resolved.append(ResolvedFixtureCase(case.case_id, files, case.files))
    if len(resolved) != len(fixtures.cases):
        raise ReleaseValidationError("Fixture resolution skipped one or more cases")
    return tuple(resolved)


def compare_float32(
    actual: np.ndarray,
    reference: np.ndarray,
    *,
    rtol: float,
    atol: float,
    label: str,
) -> Mapping[str, Any]:
    left = np.asarray(actual)
    right = np.asarray(reference)
    if left.dtype != np.float32 or right.dtype != np.float32:
        raise ReleaseValidationError(
            f"{label} requires float32 outputs, got {left.dtype} and {right.dtype}"
        )
    if left.shape != right.shape:
        raise ReleaseValidationError(
            f"{label} shape mismatch: generated {left.shape}, reference {right.shape}"
        )
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ReleaseValidationError(f"{label} contains NaN or infinite values")
    difference = np.abs(left - right)
    denominator = np.maximum(np.abs(right), np.finfo(np.float32).tiny)
    maximum_absolute = float(np.max(difference)) if difference.size else 0.0
    maximum_relative = float(np.max(difference / denominator)) if difference.size else 0.0
    passed = bool(np.allclose(left, right, rtol=rtol, atol=atol, equal_nan=False))
    result = {
        "passed": passed,
        "rtol": float(rtol),
        "atol": float(atol),
        "maximum_absolute_difference": maximum_absolute,
        "maximum_relative_difference": maximum_relative,
        "shape": list(left.shape),
        "dtype": "float32",
    }
    if not passed:
        raise ReleaseValidationError(
            f"{label} exceeds rtol={rtol} and atol={atol}; "
            f"max_abs={maximum_absolute}, max_rel={maximum_relative}"
        )
    return result


def runtime_environment(device: str) -> Mapping[str, Any]:
    def version(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return "unavailable"

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "operating_system": platform.platform(),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "pytorch": torch.__version__,
        "torchvision": version("torchvision"),
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "scikit_image": version("scikit-image"),
        "tifffile": version("tifffile"),
        "safetensors": version("safetensors"),
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def write_json_exclusive(path: PathLike, value: Mapping[str, Any]) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    _finite(value, str(target))
    encoded = (
        json.dumps(dict(value), sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    with target.open("xb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return target


def create_release_run(
    output_root: PathLike,
    run_id: str,
    *,
    dataset_root: PathLike,
    reference_root: Optional[PathLike],
) -> Path:
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ReleaseValidationError("Release run ID must be a lowercase portable identifier")
    output = Path(output_root).expanduser().resolve()
    dataset = Path(dataset_root).expanduser().resolve()
    reference = None if reference_root is None else Path(reference_root).expanduser().resolve()
    for input_root, label in ((dataset, "dataset"), (reference, "reference")):
        if input_root is None:
            continue
        try:
            output.relative_to(input_root)
        except ValueError:
            pass
        else:
            raise ReleaseValidationError(
                f"Release output root must not be inside the read-only {label} root"
            )
        try:
            input_root.relative_to(output)
        except ValueError:
            pass
        else:
            raise ReleaseValidationError(
                f"Read-only {label} root must not be inside the release output root"
            )
    output.mkdir(parents=True, exist_ok=True)
    run_root = output / run_id
    try:
        run_root.mkdir()
    except FileExistsError as exc:
        raise ReleaseValidationError(
            f"Release run ID {run_id!r} already exists and is never resumed or overwritten"
        ) from exc
    return run_root


def write_release_failure(
    run_root: PathLike,
    *,
    run_id: str,
    artifact_id: str,
    error: BaseException,
) -> Path:
    root = Path(run_root).expanduser().resolve()
    return write_json_exclusive(
        root / "failed.json",
        {
            "schema_version": RELEASE_FAILED_SCHEMA,
            "run_id": run_id,
            "artifact_id": artifact_id,
            "error_type": type(error).__name__,
            "error": str(error),
            "skipped": 0,
        },
    )
