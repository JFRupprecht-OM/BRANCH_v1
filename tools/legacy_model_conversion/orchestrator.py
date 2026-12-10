"""Host-side launcher for fresh, tightly bounded conversion containers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from typing import Any, Mapping, Optional, Sequence

from branch.models.artifact import ArtifactExpectation, inspect_artifact

from .provenance import (
    is_within,
    require_file_identity,
    sha256_file,
    write_json_atomic_new,
    write_json_exclusive,
)
from .records import (
    LOAD_CONSUMPTION_RECEIPT_SCHEMA,
    authorization_blockers,
    load_authorization,
    load_consumption_blockers,
    load_consumption_ledger,
    load_image_lock,
    load_recipe,
    validate_load_consumption_receipt,
)


_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_RUN_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")
_EXPECTED_WORKER_FILES = frozenset(
    {
        "environment.json",
        "model.safetensors",
        "parity_report.json",
        "validation_attestation.json",
        "worker_completed.json",
        "worker_events.jsonl",
    }
)


class OrchestrationError(RuntimeError):
    """The host cannot safely launch or finalize an isolated conversion."""


@dataclass(frozen=True)
class PreflightContext:
    repository_root: Path
    recipe_path: Path
    authorization_path: Path
    image_lock_path: Path
    delivery_root: Path
    output_root: Path
    recipe: Mapping[str, Any]
    authorization: Mapping[str, Any]
    image_lock: Mapping[str, Any]
    converter_commit: Optional[str]
    converter_clean: bool
    docker_server_version: Optional[str]
    blockers: tuple[str, ...]
    load_ledger_path: Optional[Path] = None
    load_ledger: Optional[Mapping[str, Any]] = None
    load_ledger_sha256: Optional[str] = None
    load_receipt_path: Optional[Path] = None

    @property
    def ready(self) -> bool:
        return not self.blockers

    def as_dict(self) -> dict[str, Any]:
        entry_state = None
        if self.load_ledger is not None:
            entry_state = next(
                (
                    item["state"]
                    for item in self.load_ledger["entries"]
                    if item["artifact_id"] == self.recipe["artifact_id"]
                ),
                None,
            )
        return {
            "schema_version": "branch.model-conversion-preflight/v2",
            "artifact_id": self.recipe["artifact_id"],
            "ready": self.ready,
            "blockers": list(self.blockers),
            "converter_commit": self.converter_commit,
            "converter_clean": self.converter_clean,
            "docker_server_version": self.docker_server_version,
            "image_status": self.image_lock["status"],
            "image_reference": self.image_lock["image_reference"],
            "source_sha256": self.recipe["source"]["sha256"],
            "authorization_id": self.authorization["authorization_id"],
            "retention_archive_id": self.authorization["retention"]["archive_id"],
            "publication_authorized": self.authorization["publication"]["authorized"],
            "load_consumption_ledger_id": (
                self.load_ledger["ledger_id"]
                if self.load_ledger is not None
                else None
            ),
            "load_consumption_ledger_sha256": self.load_ledger_sha256,
            "load_consumption_entry_state": entry_state,
        }


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_delivery_root() -> Path:
    return repository_root() / "data" / "2026_07_27_MEP_data_and_neural_networks_method"


def default_output_root() -> Path:
    return repository_root() / "data" / "outputs" / "model_conversion" / "runs"


def default_authorization_path() -> Path:
    return repository_root() / "config" / "model_conversion_authorization.json"


def default_image_lock_path() -> Path:
    return (
        repository_root()
        / "tools"
        / "legacy_model_conversion"
        / "container"
        / "image.lock.json"
    )


def recipe_path_for(artifact_id: str) -> Path:
    if not _RUN_ID.fullmatch(artifact_id):
        raise OrchestrationError(f"Malformed artifact ID {artifact_id!r}")
    return repository_root() / "tools" / "legacy_model_conversion" / "recipes" / f"{artifact_id}.json"


def _git_state(root: Path) -> tuple[Optional[str], bool, Optional[str]]:
    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        status_result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, False, f"git_inspection_failed:{type(exc).__name__}"
    if commit_result.returncode or status_result.returncode:
        return None, False, "git_inspection_failed"
    commit = commit_result.stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", commit):
        return None, False, "git_commit_is_not_full_object_id"
    return commit, not bool(status_result.stdout.strip()), None


def _docker_state(root: Path, image_lock: Mapping[str, Any]) -> tuple[Optional[str], list[str]]:
    blockers: list[str] = []
    executable = shutil.which("docker")
    if executable is None:
        return None, ["docker_client_unavailable"]
    docker_config = root / "data" / "cache" / "docker"
    docker_config.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["DOCKER_CONFIG"] = str(docker_config)
    try:
        result = subprocess.run(
            [executable, "version", "--format", "{{.Server.Version}}"],
            cwd=root,
            env=environment,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, ["docker_daemon_unavailable"]
    if result.returncode:
        return None, ["docker_daemon_unavailable"]
    server = result.stdout.strip()
    if not server:
        blockers.append("docker_server_version_missing")
    if image_lock["status"] == "approved" and image_lock["image_reference"]:
        inspect_result = subprocess.run(
            [
                executable,
                "image",
                "inspect",
                "--format",
                "{{json .RepoDigests}}",
                image_lock["image_reference"],
            ],
            cwd=root,
            env=environment,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if inspect_result.returncode:
            blockers.append("approved_conversion_image_not_present_locally")
        elif image_lock["image_digest"] not in inspect_result.stdout:
            blockers.append("local_conversion_image_digest_mismatch")
    return server or None, blockers


def _fixed_recipe_path(path: Path, recipe: Mapping[str, Any], root: Path) -> Optional[str]:
    recipes_root = root / "tools" / "legacy_model_conversion" / "recipes"
    expected = recipes_root / f"{recipe['artifact_id']}.json"
    if path != expected.resolve() or not is_within(path, recipes_root):
        return "recipe_is_not_the_tracked_fixed_artifact_recipe"
    return None


def _verify_host_inputs(
    recipe: Mapping[str, Any],
    delivery_root: Path,
) -> list[str]:
    blockers: list[str] = []
    source = recipe["source"]
    checkpoint = delivery_root / source["checkpoint_relative_path"]
    try:
        require_file_identity(
            checkpoint,
            byte_size=source["byte_size"],
            sha256=source["sha256"],
            label=f"checkpoint {recipe['artifact_id']}",
        )
    except (OSError, ValueError) as exc:
        blockers.append(f"checkpoint_identity_failed:{type(exc).__name__}")
    for item in source["source_snapshots"]:
        path = delivery_root / item["delivery_relative_path"]
        try:
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                blockers.append(f"source_snapshot_identity_failed:{item['delivery_relative_path']}")
        except OSError:
            blockers.append(f"source_snapshot_identity_failed:{item['delivery_relative_path']}")
    for item in source["configs"]:
        path = delivery_root / item["delivery_relative_path"]
        try:
            require_file_identity(
                path,
                byte_size=item["byte_size"],
                sha256=item["sha256"],
                label=f"config {item['delivery_relative_path']}",
            )
        except (OSError, ValueError):
            blockers.append(f"config_identity_failed:{item['delivery_relative_path']}")
    return blockers


def _consumed_evidence_blockers(
    root: Path,
    ledger: Mapping[str, Any],
) -> list[str]:
    blockers = []
    for entry in ledger["entries"]:
        if entry["state"] != "consumed":
            continue
        relative = PurePosixPath(entry["prior_consumption_record_path"])
        evidence_path = root.joinpath(*relative.parts)
        artifact_id = entry["artifact_id"]
        if (
            not is_within(evidence_path, root)
            or evidence_path.is_symlink()
            or not evidence_path.is_file()
        ):
            blockers.append(
                f"load_consumption_prior_evidence_missing:{artifact_id}"
            )
        elif sha256_file(evidence_path) != entry["prior_consumption_record_sha256"]:
            blockers.append(
                f"load_consumption_prior_evidence_digest_mismatch:{artifact_id}"
            )
    return blockers


def collect_preflight(
    *,
    recipe_path: Path,
    authorization_path: Path,
    image_lock_path: Path,
    delivery_root: Path,
    output_root: Path,
    load_ledger_path: Optional[Path] = None,
    allow_dirty_debug: bool = False,
    check_docker: bool = True,
    verify_inputs: bool = True,
) -> PreflightContext:
    root = repository_root().resolve()
    recipe_path = recipe_path.resolve()
    authorization_path = authorization_path.resolve()
    image_lock_path = image_lock_path.resolve()
    delivery_root = delivery_root.resolve()
    output_root = output_root.resolve()
    recipe = load_recipe(recipe_path)
    authorization = load_authorization(authorization_path)
    image_lock = load_image_lock(image_lock_path)
    blockers = authorization_blockers(recipe, authorization, image_lock)
    authorization_sha256 = sha256_file(authorization_path)
    load_ledger = None
    load_ledger_sha256 = None
    load_receipt_path = None
    if load_ledger_path is None:
        blockers.append("load_consumption_ledger_missing")
    else:
        supplied_load_ledger_path = load_ledger_path.expanduser()
        load_ledger_path = supplied_load_ledger_path.resolve()
        if supplied_load_ledger_path.is_symlink():
            blockers.append("load_consumption_ledger_must_not_be_symlink")
        elif not is_within(load_ledger_path, root):
            blockers.append("load_consumption_ledger_outside_repository")
        else:
            load_ledger = load_consumption_ledger(load_ledger_path)
            load_ledger_sha256 = sha256_file(load_ledger_path)
            blockers.extend(
                load_consumption_blockers(
                    recipe,
                    authorization,
                    authorization_sha256,
                    load_ledger,
                )
            )
            blockers.extend(_consumed_evidence_blockers(root, load_ledger))
            receipt_relative = (
                PurePosixPath(load_ledger["receipt_root"])
                / load_ledger["ledger_id"]
                / recipe["artifact_id"]
                / f"{recipe['source']['sha256']}.json"
            )
            load_receipt_path = root.joinpath(*receipt_relative.parts)
            if not is_within(load_receipt_path, root):
                blockers.append("load_consumption_receipt_outside_repository")
                load_receipt_path = None
            elif load_receipt_path.exists() or load_receipt_path.is_symlink():
                blockers.append("load_consumption_receipt_already_exists")
    fixed_error = _fixed_recipe_path(recipe_path, recipe, root)
    if fixed_error:
        blockers.append(fixed_error)
    for path, label in (
        (authorization_path, "authorization_record_outside_repository"),
        (image_lock_path, "image_lock_outside_repository"),
        (delivery_root, "delivery_root_outside_repository"),
        (output_root, "output_root_outside_repository"),
    ):
        if not is_within(path, root):
            blockers.append(label)
    dependency_lock = root / image_lock["dependency_lock_path"]
    if not dependency_lock.is_file():
        blockers.append("dependency_lock_missing")
    elif sha256_file(dependency_lock) != image_lock["dependency_lock_sha256"]:
        blockers.append("dependency_lock_digest_mismatch")
    if verify_inputs and is_within(delivery_root, root):
        blockers.extend(_verify_host_inputs(recipe, delivery_root))
    commit, clean, git_error = _git_state(root)
    if git_error:
        blockers.append(git_error)
    if not clean and not allow_dirty_debug:
        blockers.append("converter_tree_not_clean")
    docker_server = None
    if check_docker:
        docker_server, docker_blockers = _docker_state(root, image_lock)
        blockers.extend(docker_blockers)
    return PreflightContext(
        repository_root=root,
        recipe_path=recipe_path,
        authorization_path=authorization_path,
        image_lock_path=image_lock_path,
        delivery_root=delivery_root,
        output_root=output_root,
        recipe=recipe,
        authorization=authorization,
        image_lock=image_lock,
        converter_commit=commit,
        converter_clean=clean,
        docker_server_version=docker_server,
        blockers=tuple(sorted(set(blockers))),
        load_ledger_path=load_ledger_path,
        load_ledger=load_ledger,
        load_ledger_sha256=load_ledger_sha256,
        load_receipt_path=load_receipt_path,
    )


def _mount_argument(source: Path, target: str, *, readonly: bool) -> str:
    source_text = str(source.resolve())
    if any(character in source_text for character in (",", chr(10), chr(13))):
        raise OrchestrationError(f"Docker bind source contains an unsafe character: {source}")
    if not target.startswith("/") or any(
        character in target for character in (",", chr(10), chr(13))
    ):
        raise OrchestrationError(f"Docker bind target is unsafe: {target!r}")
    result = f"type=bind,source={source_text},target={target}"
    if readonly:
        result += ",readonly"
    return result


def build_docker_command(
    context: PreflightContext,
    *,
    worker_output: Path,
    run_id: str,
    command_record: str,
    allow_dirty_debug: bool = False,
) -> tuple[list[str], str]:
    if not context.ready:
        raise OrchestrationError(
            "Conversion preflight is not ready: " + ", ".join(context.blockers)
        )
    if not _RUN_ID.fullmatch(run_id):
        raise OrchestrationError("run_id must be a lowercase portable identifier")
    if not worker_output.is_dir() or list(worker_output.iterdir()):
        raise OrchestrationError("Worker output mount must be a new empty directory")
    image = context.image_lock["image_reference"]
    digest = context.image_lock["image_digest"]
    if not image or not digest or not image.endswith("@" + digest):
        raise OrchestrationError("Approved image reference is not digest-pinned")
    operator = context.authorization["isolation"]["operator"]
    if not operator:
        raise OrchestrationError("Approved conversion operator is missing")
    if not context.converter_commit:
        raise OrchestrationError("Converter commit could not be resolved")
    if not context.converter_clean and not allow_dirty_debug:
        raise OrchestrationError("Registrable conversion requires a clean converter tree")

    docker = shutil.which("docker")
    if docker is None:
        raise OrchestrationError("Docker client is unavailable")
    container_name = "branch-model-convert-" + hashlib.sha256(
        run_id.encode("utf-8")
    ).hexdigest()[:20]
    command = [
        docker,
        "run",
        "--rm",
        "--pull",
        "never",
        "--name",
        container_name,
        "--platform",
        context.image_lock["platform"],
        "--network",
        "none",
        "--read-only",
        "--user",
        "65532:65532",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "64",
        "--cpus",
        "2",
        "--memory",
        "12g",
        "--memory-swap",
        "12g",
        "--ulimit",
        "fsize=8589934592:8589934592",
        "--stop-timeout",
        "10",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=2147483648",
    ]
    environment = {
        "BRANCH_CONVERTER_COMMIT": context.converter_commit,
        "BRANCH_CONVERTER_CLEAN": "true" if context.converter_clean else "false",
        "BRANCH_ISOLATION_IMAGE_DIGEST": digest,
        "BRANCH_CONVERSION_COMMAND": command_record,
        "BRANCH_CONVERSION_OPERATOR": operator,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/pyc",
    }
    if not context.converter_clean:
        environment["BRANCH_ALLOW_DIRTY_DEBUG"] = "1"
    for key in sorted(environment):
        command.extend(["--env", f"{key}={environment[key]}"])

    source = context.recipe["source"]
    checkpoint = context.delivery_root / source["checkpoint_relative_path"]
    mounts = [
        (context.recipe_path, "/inputs/recipe.json", True),
        (context.authorization_path, "/inputs/authorization.json", True),
        (context.image_lock_path, "/inputs/image.lock.json", True),
        (checkpoint, "/inputs/checkpoint.pth", True),
        (worker_output, "/output", False),
    ]
    for item in source["source_snapshots"]:
        mounts.append(
            (
                context.delivery_root / item["delivery_relative_path"],
                "/inputs/legacy_source/" + item["mount_relative_path"],
                True,
            )
        )
    for item in source["configs"]:
        mounts.append(
            (
                context.delivery_root / item["delivery_relative_path"],
                "/inputs/configs/" + item["mount_relative_path"],
                True,
            )
        )
    targets = [target for _, target, _ in mounts]
    if len(targets) != len(set(targets)):
        raise OrchestrationError("Conversion bind mounts contain duplicate targets")
    for source_path, target, readonly in mounts:
        if not source_path.exists():
            raise OrchestrationError(f"Conversion bind source is missing: {source_path}")
        command.extend(
            ["--mount", _mount_argument(source_path, target, readonly=readonly)]
        )
    command.extend(
        [
            image,
            "--recipe",
            "/inputs/recipe.json",
            "--authorization",
            "/inputs/authorization.json",
            "--image-lock",
            "/inputs/image.lock.json",
            "--checkpoint",
            "/inputs/checkpoint.pth",
            "--legacy-source-root",
            "/inputs/legacy_source",
            "--config-root",
            "/inputs/configs",
            "--output",
            "/output",
            "--run-id",
            run_id,
        ]
    )
    return command, container_name


def _read_small_json(path: Path, label: str, *, maximum_bytes: int = 1024 * 1024) -> dict:
    if path.is_symlink() or not path.is_file():
        raise OrchestrationError(f"{label} must be a regular file: {path}")
    size = path.stat().st_size
    if size <= 0 or size > maximum_bytes:
        raise OrchestrationError(f"{label} size {size} is outside safe bounds")
    raw = path.read_bytes()

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise OrchestrationError(f"{label} contains duplicate key {key!r}")
            result[key] = value
        return result

    def invalid(value):
        raise OrchestrationError(f"{label} contains forbidden constant {value}")

    try:
        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=pairs,
            parse_constant=invalid,
        )
    except OrchestrationError:
        raise
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise OrchestrationError(f"{label} is invalid UTF-8 JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise OrchestrationError(f"{label} must contain an object")
    return dict(value)


def _validate_worker_completion(
    context: PreflightContext,
    worker_directory: Path,
    run_id: str,
    *,
    allow_dirty_debug: bool,
) -> tuple[dict, Any]:
    entries = list(worker_directory.iterdir())
    names = {entry.name for entry in entries}
    if names != _EXPECTED_WORKER_FILES:
        raise OrchestrationError(
            f"Worker output file set mismatch: expected={sorted(_EXPECTED_WORKER_FILES)}, "
            f"actual={sorted(names)}"
        )
    for entry in entries:
        if entry.is_symlink() or not entry.is_file():
            raise OrchestrationError(f"Worker output is not a regular file: {entry.name}")
    completion = _read_small_json(
        worker_directory / "worker_completed.json", "worker completion"
    )
    if completion.get("schema_version") != "branch.model-conversion-worker-completed/v1":
        raise OrchestrationError("Worker completion schema is unsupported")
    for field, expected in (
        ("run_id", run_id),
        ("artifact_id", context.recipe["artifact_id"]),
        ("artifact_version", context.recipe["artifact_version"]),
        ("artifact_path", "model.safetensors"),
        ("trusted_checkpoint_sha256", context.recipe["source"]["sha256"]),
        ("authorization_id", context.authorization["authorization_id"]),
        ("converter_commit", context.converter_commit),
        ("converter_clean", context.converter_clean),
        ("isolation_image_digest", context.image_lock["image_digest"]),
    ):
        if completion.get(field) != expected:
            raise OrchestrationError(
                f"Worker completion {field} mismatch: expected {expected!r}, "
                f"got {completion.get(field)!r}"
            )
    if completion.get("registrable") != context.converter_clean:
        raise OrchestrationError("Worker registrable flag disagrees with converter cleanliness")
    if not context.converter_clean and not allow_dirty_debug:
        raise OrchestrationError("Dirty worker output is debugging-only")
    byte_size = completion.get("artifact_byte_size")
    if type(byte_size) is not int or byte_size <= 0 or byte_size > 6 * 1024**3:
        raise OrchestrationError("Worker artifact byte size is outside safe limits")
    for field in (
        "artifact_sha256",
        "manifest_sha256",
        "validation_attestation_sha256",
        "parity_report_sha256",
        "environment_report_sha256",
        "worker_events_sha256",
    ):
        if not isinstance(completion.get(field), str) or not _HEX64.fullmatch(completion[field]):
            raise OrchestrationError(f"Worker completion {field} is not a SHA-256 digest")
    expected_hashes = {
        "validation_attestation.json": completion["validation_attestation_sha256"],
        "parity_report.json": completion["parity_report_sha256"],
        "environment.json": completion["environment_report_sha256"],
        "worker_events.jsonl": completion["worker_events_sha256"],
    }
    for name, expected in expected_hashes.items():
        actual = sha256_file(worker_directory / name)
        if actual != expected:
            raise OrchestrationError(
                f"Worker record {name} SHA-256 mismatch: expected {expected}, got {actual}"
            )
    expectation = ArtifactExpectation(
        artifact_id=context.recipe["artifact_id"],
        artifact_version=context.recipe["artifact_version"],
        module=context.recipe["module"],
        role=context.recipe["role"],
        architecture_profile=context.recipe["architecture_profile"],
        byte_size=byte_size,
        sha256=completion["artifact_sha256"],
        manifest_sha256=completion["manifest_sha256"],
    )
    verified = inspect_artifact(
        worker_directory / "model.safetensors",
        expectation=expectation,
        load_tensors=False,
    )
    manifest = verified.manifest
    if manifest["source"]["sha256"] != context.recipe["source"]["sha256"]:
        raise OrchestrationError("Artifact source digest disagrees with fixed recipe")
    if manifest["conversion"]["run_id"] != run_id:
        raise OrchestrationError("Artifact run ID disagrees with host run")
    if manifest["conversion"]["converter_commit"] != context.converter_commit:
        raise OrchestrationError("Artifact converter commit disagrees with host preflight")
    if manifest["conversion"]["converter_clean"] != context.converter_clean:
        raise OrchestrationError("Artifact converter cleanliness disagrees with host preflight")
    if (
        manifest["conversion"]["assertions"]["validation_log_sha256"]
        != completion["validation_attestation_sha256"]
    ):
        raise OrchestrationError("Artifact does not pin the retained validation attestation")
    return completion, verified


def _failure_record(
    run_root: Path,
    *,
    run_id: str,
    artifact_id: str,
    error: str,
    return_code: Optional[int],
    cleanup_return_code: Optional[int] = None,
) -> None:
    stdout = run_root / "stdout.log"
    stderr = run_root / "stderr.log"
    value = {
        "schema_version": "branch.model-conversion-run-failed/v1",
        "run_id": run_id,
        "artifact_id": artifact_id,
        "error": error,
        "return_code": return_code,
        "cleanup_return_code": cleanup_return_code,
        "stdout_sha256": sha256_file(stdout) if stdout.is_file() else None,
        "stderr_sha256": sha256_file(stderr) if stderr.is_file() else None,
    }
    write_json_atomic_new(run_root / "failed.json", value)


def _repository_relative(path: Path, root: Path, label: str) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise OrchestrationError(f"{label} escapes the repository") from exc


def _claim_load_consumption(
    context: PreflightContext,
    *,
    run_id: str,
    command_record: str,
    started_path: Path,
) -> Path:
    """Atomically consume the exact ledger opportunity before Docker starts."""
    if (
        context.load_ledger_path is None
        or context.load_ledger is None
        or context.load_ledger_sha256 is None
        or context.load_receipt_path is None
    ):
        raise OrchestrationError(
            "A validated load-consumption ledger is required before worker launch"
        )
    if context.load_ledger_path.is_symlink():
        raise OrchestrationError("Load-consumption ledger must not be a symlink")
    current_ledger_sha256 = sha256_file(context.load_ledger_path)
    if current_ledger_sha256 != context.load_ledger_sha256:
        raise OrchestrationError(
            "Load-consumption ledger changed after preflight"
        )
    current_authorization_sha256 = sha256_file(context.authorization_path)
    blockers = load_consumption_blockers(
        context.recipe,
        context.authorization,
        current_authorization_sha256,
        context.load_ledger,
    )
    if blockers:
        raise OrchestrationError(
            "Load-consumption controls changed or are not available: "
            + ", ".join(blockers)
        )
    evidence_blockers = _consumed_evidence_blockers(
        context.repository_root,
        context.load_ledger,
    )
    if evidence_blockers:
        raise OrchestrationError(
            "Prior load-consumption evidence changed after preflight: "
            + ", ".join(evidence_blockers)
        )
    receipt_relative = (
        PurePosixPath(context.load_ledger["receipt_root"])
        / context.load_ledger["ledger_id"]
        / context.recipe["artifact_id"]
        / f"{context.recipe['source']['sha256']}.json"
    )
    expected_receipt = context.repository_root.joinpath(*receipt_relative.parts)
    if expected_receipt.resolve() != context.load_receipt_path.resolve():
        raise OrchestrationError(
            "Load-consumption receipt path changed after preflight"
        )
    receipt = {
        "schema_version": LOAD_CONSUMPTION_RECEIPT_SCHEMA,
        "state": "consumed",
        "ledger_id": context.load_ledger["ledger_id"],
        "ledger_path": _repository_relative(
            context.load_ledger_path,
            context.repository_root,
            "load-consumption ledger",
        ),
        "ledger_sha256": context.load_ledger_sha256,
        "authorization_id": context.authorization["authorization_id"],
        "authorization_path": _repository_relative(
            context.authorization_path,
            context.repository_root,
            "conversion authorization",
        ),
        "authorization_sha256": current_authorization_sha256,
        "artifact_id": context.recipe["artifact_id"],
        "source_sha256": context.recipe["source"]["sha256"],
        "run_id": run_id,
        "operator": context.authorization["isolation"]["operator"],
        "command_record": command_record,
        "orchestrator_started_path": _repository_relative(
            started_path,
            context.repository_root,
            "orchestrator-started record",
        ),
        "orchestrator_started_sha256": sha256_file(started_path),
        "claimed_utc": datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
    }
    validate_load_consumption_receipt(receipt)
    try:
        return write_json_exclusive(context.load_receipt_path, receipt)
    except FileExistsError as exc:
        raise OrchestrationError(
            "Load authorization was already consumed for artifact "
            f"{context.recipe['artifact_id']} and source "
            f"{context.recipe['source']['sha256']}"
        ) from exc


def run_container(
    context: PreflightContext,
    *,
    run_id: str,
    command_record: str,
    allow_dirty_debug: bool = False,
    wall_time_seconds: int = 3600,
) -> Path:
    if not context.ready:
        raise OrchestrationError(
            "Conversion preflight is not ready: " + ", ".join(context.blockers)
        )
    if not _RUN_ID.fullmatch(run_id):
        raise OrchestrationError("run_id must be a lowercase portable identifier")
    if type(wall_time_seconds) is not int or wall_time_seconds <= 0 or wall_time_seconds > 3600:
        raise OrchestrationError("Wall time must be a positive integer no greater than 3600")
    if (
        context.load_ledger is None
        or context.load_ledger_sha256 is None
        or context.load_receipt_path is None
    ):
        raise OrchestrationError(
            "A validated load-consumption ledger is required before worker launch"
        )
    context.output_root.mkdir(parents=True, exist_ok=True)
    run_root = context.output_root / run_id
    try:
        run_root.mkdir()
    except FileExistsError as exc:
        raise OrchestrationError(
            f"Run ID {run_id!r} already exists and is never resumed or overwritten"
        ) from exc
    worker_directory = run_root / "worker"
    worker_directory.mkdir()
    command, container_name = build_docker_command(
        context,
        worker_output=worker_directory,
        run_id=run_id,
        command_record=command_record,
        allow_dirty_debug=allow_dirty_debug,
    )
    started = {
        "schema_version": "branch.model-conversion-orchestrator-started/v2",
        "run_id": run_id,
        "artifact_id": context.recipe["artifact_id"],
        "preflight": context.as_dict(),
        "command": command,
        "command_record": command_record,
        "container_name": container_name,
        "wall_time_seconds": wall_time_seconds,
        "load_consumption": {
            "ledger_id": context.load_ledger["ledger_id"],
            "ledger_sha256": context.load_ledger_sha256,
            "receipt_path": _repository_relative(
                context.load_receipt_path,
                context.repository_root,
                "load-consumption receipt",
            ),
        },
    }
    started_path = write_json_exclusive(run_root / "orchestrator_started.json", started)
    try:
        _claim_load_consumption(
            context,
            run_id=run_id,
            command_record=command_record,
            started_path=started_path,
        )
    except BaseException as exc:
        _failure_record(
            run_root,
            run_id=run_id,
            artifact_id=context.recipe["artifact_id"],
            error=f"load_consumption_claim_failed:{type(exc).__name__}:{exc}",
            return_code=None,
        )
        raise
    docker_config = context.repository_root / "data" / "cache" / "docker"
    docker_config.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["DOCKER_CONFIG"] = str(docker_config)
    stdout_path = run_root / "stdout.log"
    stderr_path = run_root / "stderr.log"
    return_code: Optional[int] = None
    cleanup_return_code: Optional[int] = None
    try:
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            result = subprocess.run(
                command,
                cwd=context.repository_root,
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                timeout=wall_time_seconds,
                check=False,
            )
            return_code = result.returncode
    except subprocess.TimeoutExpired:
        cleanup = subprocess.run(
            [shutil.which("docker") or "docker", "rm", "--force", container_name],
            cwd=context.repository_root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
        cleanup_return_code = cleanup.returncode
        _failure_record(
            run_root,
            run_id=run_id,
            artifact_id=context.recipe["artifact_id"],
            error="conversion_wall_time_exceeded",
            return_code=None,
            cleanup_return_code=cleanup_return_code,
        )
        raise OrchestrationError(
            f"Conversion exceeded {wall_time_seconds} seconds; exact worker cleanup "
            f"returned {cleanup_return_code}"
        )
    except BaseException as exc:
        _failure_record(
            run_root,
            run_id=run_id,
            artifact_id=context.recipe["artifact_id"],
            error=f"container_launch_failed:{type(exc).__name__}:{exc}",
            return_code=return_code,
        )
        raise
    if return_code != 0:
        _failure_record(
            run_root,
            run_id=run_id,
            artifact_id=context.recipe["artifact_id"],
            error="conversion_worker_failed",
            return_code=return_code,
        )
        raise OrchestrationError(
            f"Disposable conversion worker failed with return code {return_code}; "
            f"the unique failed run is retained at {run_root}"
        )
    try:
        worker_completion, verified = _validate_worker_completion(
            context,
            worker_directory,
            run_id,
            allow_dirty_debug=allow_dirty_debug,
        )
    except BaseException as exc:
        _failure_record(
            run_root,
            run_id=run_id,
            artifact_id=context.recipe["artifact_id"],
            error=f"host_finalization_failed:{type(exc).__name__}:{exc}",
            return_code=return_code,
        )
        raise
    completed = {
        "schema_version": "branch.model-conversion-run-completed/v1",
        "run_id": run_id,
        "artifact_id": context.recipe["artifact_id"],
        "artifact_version": context.recipe["artifact_version"],
        "state": "conversion_validated",
        "artifact_path": "worker/model.safetensors",
        "artifact_byte_size": verified.byte_size,
        "artifact_sha256": verified.sha256,
        "manifest_sha256": verified.manifest_sha256,
        "worker_completion_sha256": sha256_file(
            worker_directory / "worker_completed.json"
        ),
        "orchestrator_started_sha256": sha256_file(started_path),
        "stdout_sha256": sha256_file(stdout_path),
        "stderr_sha256": sha256_file(stderr_path),
        "converter_commit": context.converter_commit,
        "converter_clean": context.converter_clean,
        "isolation_image_digest": context.image_lock["image_digest"],
        "retained_source_archive_id": context.authorization["retention"]["archive_id"],
        "registrable": worker_completion["registrable"],
        "registered": False,
        "release_validation_completed": False,
        "scientifically_promoted": False,
        "skipped": 0,
    }
    write_json_atomic_new(run_root / "completed.json", completed)
    return run_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Preflight or launch one legacy model in a fresh no-network conversion container"
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run"):
        command = subparsers.add_parser(name)
        command.add_argument("artifact_id")
        command.add_argument("--authorization", type=Path, default=default_authorization_path())
        command.add_argument("--image-lock", type=Path, default=default_image_lock_path())
        command.add_argument(
            "--load-ledger",
            type=Path,
            default=None,
            help=(
                "Explicit immutable v1 load-consumption ledger; omission blocks "
                "all checkpoint loads"
            ),
        )
        command.add_argument("--delivery-root", type=Path, default=default_delivery_root())
        command.add_argument("--output-root", type=Path, default=default_output_root())
        command.add_argument(
            "--allow-dirty-debug",
            action="store_true",
            help="Permit a non-registrable development run; never bypasses any Phase-0 approval",
        )
        if name == "run":
            command.add_argument("--run-id", required=True)
            command.add_argument("--wall-time-seconds", type=int, default=3600)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        recipe_path = recipe_path_for(args.artifact_id)
        context = collect_preflight(
            recipe_path=recipe_path,
            authorization_path=args.authorization,
            image_lock_path=args.image_lock,
            delivery_root=args.delivery_root,
            output_root=args.output_root,
            load_ledger_path=args.load_ledger,
            allow_dirty_debug=args.allow_dirty_debug,
            check_docker=True,
            verify_inputs=True,
        )
        if args.command == "preflight":
            print(json.dumps(context.as_dict(), sort_keys=True, indent=2))
            return 0 if context.ready else 2
        if not context.ready:
            print(json.dumps(context.as_dict(), sort_keys=True, indent=2), file=sys.stderr)
            return 2
        invoked = list(argv) if argv is not None else sys.argv[1:]
        command_record = subprocess.list2cmdline(
            [sys.executable, "-m", "tools.legacy_model_conversion", *invoked]
        )
        run_root = run_container(
            context,
            run_id=args.run_id,
            command_record=command_record,
            allow_dirty_debug=args.allow_dirty_debug,
            wall_time_seconds=args.wall_time_seconds,
        )
    except (OSError, ValueError, OrchestrationError) as exc:
        parser.error(str(exc))
    print(str(run_root))
    return 0
