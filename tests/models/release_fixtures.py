from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import torch

from branch.models.release import (
    ARTIFACT_PROFILES,
    CONVERSION_COMPLETION_SCHEMA,
    FIXTURE_SET_SCHEMA,
    RELEASE_AUTHORIZATION_SCHEMA,
    WORKER_COMPLETION_SCHEMA,
    load_conversion_run,
    sha256_file,
)
from models.fixtures import expectation, synthetic_manifest, write_artifact


ROOT = Path(__file__).resolve().parents[2]
AUTHORIZATION = ROOT / "config" / "model_conversion_authorization.json"
SEG_ID = "mep_20260727_seg_skeleton_resnet50_v1"
AUTHORIZATION_ID = "codex_thread_owner_20260729_local_conversion_v1"
RUN_ID = "synthetic-release-conversion"
ARCHIVE_ID = "synthetic-retained-source-v1"
IMAGE_DIGEST = "sha256:" + "a" * 64
DEPENDENCY_DIGEST = "b" * 64
CONVERTER_COMMIT = "c" * 40


def write_json(path: Path, value: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + chr(10),
        encoding="utf-8",
    )
    return path


def write_conversion_run(root: Path, artifact_id: str = SEG_ID):
    profile = ARTIFACT_PROFILES[artifact_id]
    worker = root / "worker"
    worker.mkdir(parents=True)
    retained = {
        "validation_attestation.json": b'{"validated":true}' + bytes([10]),
        "parity_report.json": b'{"same_runtime_cpu":true}' + bytes([10]),
        "environment.json": b'{"environment":"synthetic"}' + bytes([10]),
        "worker_events.jsonl": b'{"event":"worker_success"}' + bytes([10]),
    }
    for name, payload in retained.items():
        (worker / name).write_bytes(payload)
    (root / "orchestrator_started.json").write_bytes(b'{"started":true}' + bytes([10]))
    (root / "stdout.log").write_bytes(b"synthetic stdout" + bytes([10]))
    (root / "stderr.log").write_bytes(b"synthetic stderr" + bytes([10]))

    tensors = {"weight": torch.ones((1,), dtype=torch.float32)}
    manifest = synthetic_manifest(tensors, artifact_id=artifact_id)
    manifest.update(
        {
            "module": profile.module,
            "role": profile.role,
            "architecture_profile": profile.architecture_profile,
            "allowed_use": profile.allowed_use,
            "selection_scope": profile.selection_scope,
            "provisional": profile.provisional,
        }
    )
    manifest["source"].update(
        {
            "sha256": profile.source_sha256,
            "retained_archive_object_id": ARCHIVE_ID,
        }
    )
    manifest["conversion"].update(
        {
            "run_id": RUN_ID,
            "converter_commit": CONVERTER_COMMIT,
            "converter_clean": True,
            "isolation_image_digest": IMAGE_DIGEST,
            "dependency_lock_sha256": DEPENDENCY_DIGEST,
        }
    )
    manifest["conversion"]["assertions"]["validation_log_sha256"] = sha256_file(
        worker / "validation_attestation.json"
    )
    artifact = write_artifact(worker / "model.safetensors", manifest, tensors)
    expected = expectation(artifact, manifest)
    worker_record = {
        "schema_version": WORKER_COMPLETION_SCHEMA,
        "run_id": RUN_ID,
        "artifact_id": artifact_id,
        "artifact_version": profile.artifact_version,
        "artifact_path": "model.safetensors",
        "artifact_byte_size": expected.byte_size,
        "artifact_sha256": expected.sha256,
        "manifest_sha256": expected.manifest_sha256,
        "recipe_sha256": "d" * 64,
        "authorization_id": AUTHORIZATION_ID,
        "retained_source_archive_id": ARCHIVE_ID,
        "converter_commit": CONVERTER_COMMIT,
        "converter_clean": True,
        "isolation_image_digest": IMAGE_DIGEST,
        "trusted_checkpoint_sha256": profile.source_sha256,
        "trusted_checkpoint_load_policy": profile.trusted_checkpoint_load_policy,
        "validation_attestation_sha256": sha256_file(worker / "validation_attestation.json"),
        "parity_report_sha256": sha256_file(worker / "parity_report.json"),
        "environment_report_sha256": sha256_file(worker / "environment.json"),
        "worker_events_sha256": sha256_file(worker / "worker_events.jsonl"),
        "registrable": True,
    }
    worker_completion = write_json(worker / "worker_completed.json", worker_record)
    completion = {
        "schema_version": CONVERSION_COMPLETION_SCHEMA,
        "run_id": RUN_ID,
        "artifact_id": artifact_id,
        "artifact_version": profile.artifact_version,
        "state": "conversion_validated",
        "artifact_path": "worker/model.safetensors",
        "artifact_byte_size": expected.byte_size,
        "artifact_sha256": expected.sha256,
        "manifest_sha256": expected.manifest_sha256,
        "worker_completion_sha256": sha256_file(worker_completion),
        "orchestrator_started_sha256": sha256_file(root / "orchestrator_started.json"),
        "stdout_sha256": sha256_file(root / "stdout.log"),
        "stderr_sha256": sha256_file(root / "stderr.log"),
        "converter_commit": CONVERTER_COMMIT,
        "converter_clean": True,
        "isolation_image_digest": IMAGE_DIGEST,
        "retained_source_archive_id": ARCHIVE_ID,
        "registrable": True,
        "registered": False,
        "release_validation_completed": False,
        "scientifically_promoted": False,
        "skipped": 0,
    }
    write_json(root / "completed.json", completion)
    return load_conversion_run(root, artifact_id=artifact_id)


def _file_record(root: Path, relative: str, payload: bytes) -> dict:
    target = root / Path(*relative.split("/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return {
        "store": "dataset",
        "path": relative,
        "byte_size": target.stat().st_size,
        "sha256": sha256_file(target),
    }


def write_fixture_set(base: Path, conversion):
    dataset = base / "dataset"
    reference = base / "reference"
    cases = []
    for index in range(34):
        case_id = f"case-{index:03d}.tif"
        input_record = _file_record(dataset, f"inputs/{case_id}", f"input-{index}".encode())
        truth_record = _file_record(dataset, f"truth/{case_id}", f"truth-{index}".encode())
        reference_record = _file_record(
            reference,
            f"predictions/{case_id}",
            f"prediction-{index}".encode(),
        )
        reference_record["store"] = "reference"
        cases.append(
            {
                "case_id": case_id,
                "files": {
                    "input": input_record,
                    "reference_prediction": reference_record,
                    "truth": truth_record,
                },
            }
        )
    value = {
        "schema_version": FIXTURE_SET_SCHEMA,
        "fixture_set_id": "synthetic-seg-fixtures-v1",
        "artifact_id": conversion.profile.artifact_id,
        "artifact_sha256": conversion.expectation.sha256,
        "artifact_manifest_sha256": conversion.expectation.manifest_sha256,
        "conversion_run_id": conversion.record["run_id"],
        "conversion_authorization_id": conversion.conversion_authorization_id,
        "release_authorization_id": "synthetic-seg-release-auth-v1",
        "rights_record_id": "synthetic-fixture-rights-v1",
        "retained_fixture_archive_id": "synthetic-fixture-archive-v1",
        "dataset_id": "synthetic-seg-dataset-v1",
        "reference_environment": {
            "environment_id": "synthetic-reference-env-v1",
            "operating_system": "synthetic",
            "python": "3.10",
            "pytorch": "2.5.1",
            "torchvision": "0.20.1",
            "numpy": "1.26.4",
            "safetensors": "0.8.0",
            "device": "cpu",
        },
        "tolerance": {"rtol": 1e-5, "atol": 1e-6},
        "case_count": len(cases),
        "cases": cases,
    }
    path = write_json(base / "fixture_set.json", value)
    return path, dataset, reference, value


def write_release_authorization(base: Path, conversion, fixtures_value: dict) -> Path:
    value = {
        "schema_version": RELEASE_AUTHORIZATION_SCHEMA,
        "authorization_id": fixtures_value["release_authorization_id"],
        "artifact_id": conversion.profile.artifact_id,
        "artifact_sha256": conversion.expectation.sha256,
        "artifact_manifest_sha256": conversion.expectation.manifest_sha256,
        "conversion_run_id": conversion.record["run_id"],
        "conversion_authorization_id": conversion.conversion_authorization_id,
        "rights_record_id": fixtures_value["rights_record_id"],
        "retained_fixture_archive_id": fixtures_value["retained_fixture_archive_id"],
        "validation_authorized": True,
        "fixture_retention_authorized": True,
        "allowed_users": ["synthetic-test-operator"],
        "allowed_use": conversion.profile.allowed_use,
        "redistribution": "none",
        "publication_authorized": False,
        "private_host_policy_id": None,
        "recorded_by": "synthetic-test-owner",
        "recorded_at": "2026-07-29T00:00:00Z",
        "evidence": "synthetic release parser unit test",
    }
    return write_json(base / "release_authorization.json", value)


def write_conversion_authorization(base: Path) -> Path:
    value = deepcopy(json.loads(AUTHORIZATION.read_text(encoding="utf-8")))
    value["retention"].update(
        {
            "approved": True,
            "archive_id": ARCHIVE_ID,
            "access_control": "synthetic-test-only",
            "retention_period": "synthetic-test-duration",
            "object_ids": {"synthetic/source": "synthetic-object-v1"},
        }
    )
    value["isolation"].update(
        {
            "approved": True,
            "image_digest": IMAGE_DIGEST,
            "dependency_lock_sha256": DEPENDENCY_DIGEST,
            "operator": "synthetic-test-operator",
        }
    )
    value["validation_rights"]["fixture_retention_authorized"] = True
    return write_json(base / "conversion_authorization.json", value)
