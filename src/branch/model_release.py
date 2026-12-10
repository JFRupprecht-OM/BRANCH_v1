"""Owning-module dispatcher for transactional, non-skipping model release validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Union

import torch

from branch.models.errors import ReleaseValidationError
from branch.models.release import (
    RELEASE_COMPLETED_SCHEMA,
    RELEASE_STARTED_SCHEMA,
    create_release_run,
    load_conversion_run,
    load_fixture_set,
    load_release_authorization,
    resolve_fixture_cases,
    runtime_environment,
    sha256_file,
    validate_conversion_authorization_for_release,
    write_json_exclusive,
    write_release_failure,
)

PathLike = Union[str, Path]


def _module_gate(
    artifact_id: str,
    *,
    conversion,
    fixtures,
    cases,
    dataset_root: PathLike,
    predictions: Path,
    device: str,
    allow_provisional: bool,
) -> Mapping[str, Any]:
    if artifact_id == "mep_20260727_seg_skeleton_resnet50_v1":
        from branch.seg.portable import load_seg_artifact
        from branch.seg.release import validate_seg_release

        predictor = load_seg_artifact(
            conversion.artifact_path,
            device=device,
            expectation=conversion.expectation,
        )
        return validate_seg_release(
            predictor=predictor,
            cases=cases,
            fixtures=fixtures,
            dataset_root=dataset_root,
            prediction_directory=predictions,
        )
    if artifact_id == "mep_20260727_bud_historical_resnet50_v1":
        from branch.bud.historical import load_historical_bud_artifact
        from branch.bud.release import validate_bud_release

        predictor = load_historical_bud_artifact(
            conversion.artifact_path,
            device=device,
            expectation=conversion.expectation,
        )
        return validate_bud_release(
            predictor=predictor,
            cases=cases,
            fixtures=fixtures,
            dataset_root=dataset_root,
            prediction_directory=predictions,
        )
    if artifact_id == "mep_20260727_age_weighted_resnet50_v1":
        if not allow_provisional:
            raise ReleaseValidationError(
                "AGE release validation requires explicit --allow-provisional; "
                "selection_scope='internal_validation_only'"
            )
        from branch.age.portable import load_age_artifact
        from branch.age.release import validate_age_release

        predictor = load_age_artifact(
            conversion.artifact_path,
            device=device,
            allow_provisional=True,
            expectation=conversion.expectation,
        )
        return validate_age_release(
            predictor=predictor,
            cases=cases,
            fixtures=fixtures,
            dataset_root=dataset_root,
            prediction_directory=predictions,
        )
    if artifact_id == "mep_20260727_seg_soma_2025_resnet50_v1":
        raise ReleaseValidationError(
            "The promoted 2025 soma artifact uses its dedicated hash-pinned promotion record; "
            "the older generic conversion release transaction cannot validate that evidence"
        )
    raise ReleaseValidationError(f"Unknown release artifact {artifact_id!r}")


def run_release_validation(
    *,
    artifact_id: str,
    conversion_run: PathLike,
    fixture_manifest: PathLike,
    release_authorization: PathLike,
    conversion_authorization: PathLike,
    dataset_root: PathLike,
    reference_root: Optional[PathLike],
    output_root: PathLike,
    run_id: str,
    device: str = "cpu",
    allow_provisional: bool = False,
) -> Mapping[str, Any]:
    """Execute every integrity, cross-version, and module gate without skips."""
    if device not in ("cpu", "cuda"):
        raise ReleaseValidationError("Release device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ReleaseValidationError("CUDA release validation was requested but is unavailable")
    conversion = load_conversion_run(conversion_run, artifact_id=artifact_id)
    if conversion.profile.expected_case_count is None:
        raise ReleaseValidationError(
            f"Artifact {artifact_id!r} is conversion-parity-only and cannot enter release validation"
        )
    fixtures = load_fixture_set(fixture_manifest, conversion)
    authorization = load_release_authorization(
        release_authorization,
        conversion,
        fixtures,
    )
    conversion_authorization_record = validate_conversion_authorization_for_release(
        conversion_authorization,
        conversion,
    )
    run_root = create_release_run(
        output_root,
        run_id,
        dataset_root=dataset_root,
        reference_root=reference_root,
    )
    started_path = write_json_exclusive(
        run_root / "started.json",
        {
            "schema_version": RELEASE_STARTED_SCHEMA,
            "run_id": run_id,
            "artifact_id": artifact_id,
            "artifact_sha256": conversion.expectation.sha256,
            "manifest_sha256": conversion.expectation.manifest_sha256,
            "conversion_run_id": conversion.record["run_id"],
            "conversion_completion_sha256": sha256_file(conversion.completion_path),
            "fixture_set_id": fixtures.fixture_set_id,
            "fixture_manifest_sha256": fixtures.sha256,
            "release_authorization_id": authorization.record["authorization_id"],
            "release_authorization_sha256": sha256_file(authorization.path),
            "conversion_authorization": conversion_authorization_record,
            "dataset_root": str(Path(dataset_root).expanduser().resolve()),
            "reference_root": None if reference_root is None else str(Path(reference_root).expanduser().resolve()),
            "output_root": str(Path(output_root).expanduser().resolve()),
            "device": device,
            "allow_provisional": bool(allow_provisional),
            "expected_case_count": conversion.profile.expected_case_count,
            "skipped": 0,
        },
    )
    try:
        cases = resolve_fixture_cases(
            fixtures,
            dataset_root=dataset_root,
            reference_root=reference_root,
        )
        module_report = _module_gate(
            artifact_id,
            conversion=conversion,
            fixtures=fixtures,
            cases=cases,
            dataset_root=dataset_root,
            predictions=run_root / "predictions",
            device=device,
            allow_provisional=allow_provisional,
        )
        if module_report.get("skipped") != 0:
            raise ReleaseValidationError("Owning module release report must record skipped=0")
        if module_report.get("case_count") != conversion.profile.expected_case_count:
            raise ReleaseValidationError("Owning module release report case count is incomplete")
        environment = runtime_environment(device)
        report = {
            "schema_version": "branch.model-release-report/v1",
            "run_id": run_id,
            "artifact": {
                "artifact_id": artifact_id,
                "artifact_version": conversion.profile.artifact_version,
                "path": str(conversion.artifact_path),
                "byte_size": conversion.expectation.byte_size,
                "sha256": conversion.expectation.sha256,
                "manifest_sha256": conversion.expectation.manifest_sha256,
                "integrity_verified": True,
            },
            "conversion": {
                "run_id": conversion.record["run_id"],
                "completion_path": str(conversion.completion_path),
                "completion_sha256": sha256_file(conversion.completion_path),
                "conversion_validated": True,
                "converter_clean": True,
                "registrable": True,
                "same_runtime_cpu_exact": True,
                "skipped": 0,
            },
            "fixtures": {
                "fixture_set_id": fixtures.fixture_set_id,
                "manifest_path": str(fixtures.path),
                "manifest_sha256": fixtures.sha256,
                "case_count": len(cases),
                "rights_record_id": fixtures.rights_record_id,
                "retained_fixture_archive_id": fixtures.retained_fixture_archive_id,
                "reference_environment": dict(fixtures.reference_environment),
                "integrity_verified": True,
                "skipped": 0,
            },
            "authorization": {
                "release_authorization_id": authorization.record["authorization_id"],
                "release_authorization_sha256": sha256_file(authorization.path),
                "conversion_authorization": conversion_authorization_record,
                "validation_authorized": True,
                "fixture_retention_authorized": True,
                "publication_authorized": authorization.record["publication_authorized"],
                "private_host_policy_id": authorization.record["private_host_policy_id"],
            },
            "gates": [
                {"name": "conversion_equivalence", "passed": True, "skipped": 0},
                {"name": "artifact_integrity", "passed": True, "skipped": 0},
                {"name": "fixture_integrity_and_rights", "passed": True, "skipped": 0},
                {"name": "cross_version_regression", "passed": True, "skipped": 0},
                {"name": "owning_module_release", "passed": True, "skipped": 0},
            ],
            "module_report": module_report,
            "runtime": environment,
            "case_count": len(cases),
            "skipped": 0,
            "release_validated": True,
            "allowed_use": conversion.profile.allowed_use,
            "selection_scope": conversion.profile.selection_scope,
            "provisional": conversion.profile.provisional,
            "scientifically_promoted": False,
            "production_alias": None,
        }
        report_path = write_json_exclusive(run_root / "release_report.json", report)
        publication_ready = bool(
            authorization.record["publication_authorized"]
            and authorization.record["private_host_policy_id"]
        )
        completed = {
            "schema_version": RELEASE_COMPLETED_SCHEMA,
            "run_id": run_id,
            "artifact_id": artifact_id,
            "artifact_sha256": conversion.expectation.sha256,
            "manifest_sha256": conversion.expectation.manifest_sha256,
            "conversion_run_id": conversion.record["run_id"],
            "fixture_set_id": fixtures.fixture_set_id,
            "release_authorization_id": authorization.record["authorization_id"],
            "state": "release_validated",
            "release_report_path": "release_report.json",
            "release_report_sha256": sha256_file(report_path),
            "started_sha256": sha256_file(started_path),
            "case_count": len(cases),
            "skipped": 0,
            "conversion_validated": True,
            "release_validated": True,
            "private_registry_publication_authorized": publication_ready,
            "registry_enable_permitted": publication_ready,
            "registered": False,
            "scientifically_promoted": False,
            "production_alias": None,
        }
        completed_path = write_json_exclusive(run_root / "completed.json", completed)
        return {**completed, "completed_path": str(completed_path)}
    except BaseException as exc:
        try:
            write_release_failure(
                run_root,
                run_id=run_id,
                artifact_id=artifact_id,
                error=exc,
            )
        except BaseException:
            pass
        raise
