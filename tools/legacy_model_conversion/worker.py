"""One-model conversion worker; execute only inside the approved disposable image.

The repository package is not a sandbox. This module repeats every trust,
hash, retention, image, mapping, and parity check after the orchestrator has
placed it in a fresh no-network worker. The sole authorized unsafe legacy load
in the repository is intentionally visible in ``_load_serialized_module``.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import traceback
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torchvision
from safetensors import __version__ as safetensors_version
from safetensors.torch import save_file

from branch.models.artifact import ArtifactExpectation, inspect_artifact
from branch.models.manifest import canonical_manifest_json, manifest_sha256

from .mapping import map_state_dict
from .provenance import (
    ensure_empty_directory,
    hash_file_set,
    require_file_identity,
    sha256_file,
    write_json_atomic_new,
    write_json_exclusive,
)
from .records import (
    authorization_blockers,
    load_authorization,
    load_image_lock,
    load_recipe,
)


_COMMIT = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")
_IMAGE_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_ZERO_DIGEST = "0" * 64


class ConversionFailure(RuntimeError):
    """A non-relaxable conversion invariant failed."""


class _EventLog:
    def __init__(self, path: Path):
        self.path = path
        descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self._stream = os.fdopen(descriptor, "w", encoding="utf-8", newline=chr(10))
        self._sealed = False

    def append(self, event: str, **fields: Any) -> None:
        if self._sealed:
            raise RuntimeError("Worker event log is already sealed")
        payload = {"event": event, **fields}
        line = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        self._stream.write(line + chr(10))
        self._stream.flush()
        os.fsync(self._stream.fileno())

    def seal(self) -> str:
        if self._sealed:
            return sha256_file(self.path)
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._stream.close()
        self._sealed = True
        return sha256_file(self.path)


def _required_environment() -> dict[str, Any]:
    values = {
        "converter_commit": os.environ.get("BRANCH_CONVERTER_COMMIT", ""),
        "converter_clean": os.environ.get("BRANCH_CONVERTER_CLEAN", ""),
        "image_digest": os.environ.get("BRANCH_ISOLATION_IMAGE_DIGEST", ""),
        "command": os.environ.get("BRANCH_CONVERSION_COMMAND", ""),
        "operator": os.environ.get("BRANCH_CONVERSION_OPERATOR", ""),
    }
    if not _COMMIT.fullmatch(values["converter_commit"]):
        raise ConversionFailure("BRANCH_CONVERTER_COMMIT must be a full clean commit ID")
    if values["converter_clean"] not in ("true", "false"):
        raise ConversionFailure("BRANCH_CONVERTER_CLEAN must be exactly true or false")
    values["converter_clean"] = values["converter_clean"] == "true"
    if not values["converter_clean"] and os.environ.get("BRANCH_ALLOW_DIRTY_DEBUG") != "1":
        raise ConversionFailure(
            "Dirty conversion code is debugging-only and requires BRANCH_ALLOW_DIRTY_DEBUG=1"
        )
    if not _IMAGE_DIGEST.fullmatch(values["image_digest"]):
        raise ConversionFailure("BRANCH_ISOLATION_IMAGE_DIGEST must be sha256:<64 hex>")
    if not values["command"].strip():
        raise ConversionFailure("BRANCH_CONVERSION_COMMAND is required for provenance")
    if not values["operator"].strip():
        raise ConversionFailure("BRANCH_CONVERSION_OPERATOR is required for provenance")
    return values


def _verify_bundled_recipe(recipe_path: Path, recipe: Mapping[str, Any]) -> None:
    bundled = Path(__file__).resolve().parent / "recipes" / f"{recipe['artifact_id']}.json"
    if not bundled.is_file():
        raise ConversionFailure(
            f"Worker image does not contain a fixed recipe for {recipe['artifact_id']!r}"
        )
    actual = sha256_file(recipe_path)
    expected = sha256_file(bundled)
    if actual != expected:
        raise ConversionFailure(
            f"Mounted recipe digest {actual} does not match image recipe digest {expected}"
        )


def _verify_control_records(
    recipe_path: Path,
    authorization_path: Path,
    image_lock_path: Path,
    environment: Mapping[str, Any],
) -> tuple[dict, dict, dict]:
    recipe = load_recipe(recipe_path)
    authorization = load_authorization(authorization_path)
    image_lock = load_image_lock(image_lock_path)
    _verify_bundled_recipe(recipe_path, recipe)
    blockers = authorization_blockers(recipe, authorization, image_lock)
    if blockers:
        raise ConversionFailure(
            "Conversion authorization is incomplete: " + ", ".join(blockers)
        )
    isolation = authorization["isolation"]
    if image_lock["image_digest"] != environment["image_digest"]:
        raise ConversionFailure("Running image digest disagrees with the approved image lock")
    if isolation["operator"] != environment["operator"]:
        raise ConversionFailure("Running operator disagrees with the approved isolation record")
    return recipe, authorization, image_lock


def _verify_inputs(
    recipe: Mapping[str, Any],
    authorization: Mapping[str, Any],
    *,
    checkpoint: Path,
    legacy_source_root: Path,
    config_root: Path,
) -> dict[str, Any]:
    require_file_identity(
        checkpoint,
        byte_size=recipe["source"]["byte_size"],
        sha256=recipe["source"]["sha256"],
        label=f"checkpoint {recipe['artifact_id']}",
    )
    source_hashes = []
    for snapshot in recipe["source"]["source_snapshots"]:
        path = legacy_source_root / snapshot["mount_relative_path"]
        if not path.is_file():
            raise ConversionFailure(f"Mounted legacy source was not found: {path}")
        actual = sha256_file(path)
        if actual != snapshot["sha256"]:
            raise ConversionFailure(
                f"Legacy source {snapshot['mount_relative_path']!r} SHA-256 mismatch: "
                f"expected {snapshot['sha256']}, got {actual}"
            )
        source_hashes.append({"path": snapshot["mount_relative_path"], "sha256": actual})
    config_hashes = []
    for config in recipe["source"]["configs"]:
        path = config_root / config["mount_relative_path"]
        require_file_identity(
            path,
            byte_size=config["byte_size"],
            sha256=config["sha256"],
            label=f"source/config record {config['mount_relative_path']}",
        )
        config_hashes.append(
            {"path": config["mount_relative_path"], "sha256": config["sha256"]}
        )
    retained = authorization["retention"]["object_ids"]
    required = [recipe["source"]["checkpoint_relative_path"]]
    required.extend(
        item["delivery_relative_path"] for item in recipe["source"]["source_snapshots"]
    )
    required.extend(
        item["delivery_relative_path"] for item in recipe["source"]["configs"]
    )
    missing = [path for path in required if path not in retained]
    if missing:
        raise ConversionFailure(f"Immutable archive object IDs are missing: {missing}")
    return {"source_files": source_hashes, "config_files": config_hashes}


@contextmanager
def _legacy_import_root(root: Path, import_spelling: str):
    root_text = str(root.resolve())
    if root_text in sys.path:
        raise ConversionFailure("Legacy source root unexpectedly already appears on sys.path")
    top_level = import_spelling.split(".", 1)[0]
    stale = [
        name
        for name in sys.modules
        if name == top_level or name.startswith(top_level + ".")
    ]
    if stale:
        raise ConversionFailure(f"Legacy import namespace is not fresh: {stale}")
    sys.path.insert(0, root_text)
    try:
        yield
    finally:
        if sys.path[0] != root_text:
            raise ConversionFailure("Legacy import root ordering changed during conversion")
        del sys.path[0]
        for name in list(sys.modules):
            if name == top_level or name.startswith(top_level + "."):
                del sys.modules[name]


def _import_legacy_class(recipe: Mapping[str, Any]):
    spelling = recipe["source"]["legacy_import_spelling"]
    module = importlib.import_module(spelling)
    class_name = recipe["source"]["legacy_class_name"]
    candidate = getattr(module, class_name, None)
    if not isinstance(candidate, type) or candidate.__module__ != spelling:
        raise ConversionFailure(
            f"Legacy class {spelling}.{class_name} is absent or has the wrong module identity"
        )
    return candidate


def _load_serialized_module(checkpoint: Path) -> torch.nn.Module:
    """The sole approved unsafe load; the caller already verified all controls."""
    value = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if not isinstance(value, torch.nn.Module):
        raise ConversionFailure(
            f"Trusted serialized-module checkpoint produced {type(value).__name__}, not nn.Module"
        )
    return value


def _numpy_safe_globals() -> tuple[list[Any], list[str]]:
    values = [
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.float64)),
    ]
    names = [f"{value.__module__}.{value.__qualname__}" for value in values]
    expected = [
        "numpy.core.multiarray._reconstruct",
        "numpy.ndarray",
        "numpy.dtype",
        "numpy.dtypes.Float64DType",
    ]
    if names != expected:
        raise ConversionFailure(
            f"Numpy safe-global identity changed: expected {expected}, got {names}"
        )
    return values, names


def _load_state_bundle(
    checkpoint: Path,
    recipe: Mapping[str, Any],
) -> tuple[Mapping[str, torch.Tensor], Mapping[str, Any], list[str]]:
    safe_values, safe_names = _numpy_safe_globals()
    with torch.serialization.safe_globals(safe_values):
        value = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    if not isinstance(value, Mapping):
        raise ConversionFailure("AGE weights-only checkpoint is not a mapping")
    expected_fields = set(recipe["source"]["bundle_fields"])
    actual_fields = set(value)
    if actual_fields != expected_fields:
        raise ConversionFailure(
            f"AGE bundle fields mismatch: expected={sorted(expected_fields)}, "
            f"actual={sorted(actual_fields)}"
        )
    signature = recipe["source"]["source_signature"]
    for field in ("model_choice", "n_inputs", "n_outputs", "sigmoid", "n_steps"):
        if value[field] != signature[field]:
            raise ConversionFailure(
                f"AGE source signature {field} mismatch: expected {signature[field]!r}, "
                f"got {value[field]!r}"
            )
    state = value["model_state_dict"]
    if not isinstance(state, Mapping):
        raise ConversionFailure("AGE bundle model_state_dict is not a mapping")
    metadata = {
        "bundle_fields": sorted(value),
        "model_choice": value["model_choice"],
        "n_inputs": value["n_inputs"],
        "n_outputs": value["n_outputs"],
        "sigmoid": value["sigmoid"],
        "n_steps": value["n_steps"],
        "train_loss_history_type": type(value["train_loss_history"]).__name__,
    }
    return state, metadata, safe_names


def _source_signature(
    model: torch.nn.Module,
    recipe: Mapping[str, Any],
) -> OrderedDict[str, torch.Tensor]:
    spelling = recipe["source"]["legacy_import_spelling"]
    class_name = recipe["source"]["legacy_class_name"]
    if model.__class__.__module__ != spelling or model.__class__.__name__ != class_name:
        raise ConversionFailure(
            f"Loaded class mismatch: expected {spelling}.{class_name}, got "
            f"{model.__class__.__module__}.{model.__class__.__name__}"
        )
    model.cpu()
    model.eval()
    state = model.state_dict()
    if len(state) != recipe["target"]["state_entry_count"]:
        raise ConversionFailure(
            f"Legacy state-entry count mismatch: expected "
            f"{recipe['target']['state_entry_count']}, got {len(state)}"
        )
    if "input_block.0.weight" not in state or "out.weight" not in state:
        raise ConversionFailure("Legacy state lacks fixed input or output signature tensors")
    actual_inputs = int(state["input_block.0.weight"].shape[1])
    actual_outputs = int(state["out.weight"].shape[0])
    expected = recipe["source"]["source_signature"]
    if actual_inputs != expected["n_inputs"] or actual_outputs != expected["n_outputs"]:
        raise ConversionFailure(
            f"Legacy channel signature mismatch: expected "
            f"{expected['n_inputs']}->{expected['n_outputs']}, "
            f"got {actual_inputs}->{actual_outputs}"
        )
    for field, actual in (
        ("n_inputs", getattr(model, "n_inputs", actual_inputs)),
        ("n_outputs", getattr(model, "n_outputs", actual_outputs)),
        ("sigmoid", getattr(model, "sigmoid", None)),
    ):
        if actual != expected[field]:
            raise ConversionFailure(
                f"Loaded source attribute {field} mismatch: expected {expected[field]!r}, "
                f"got {actual!r}"
            )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != recipe["target"]["parameter_count"]:
        raise ConversionFailure(
            f"Legacy parameter count mismatch: expected "
            f"{recipe['target']['parameter_count']}, got {parameter_count}"
        )
    return OrderedDict(state.items())


def _construct_legacy_from_bundle(
    legacy_class,
    state: Mapping[str, torch.Tensor],
    recipe: Mapping[str, Any],
) -> torch.nn.Module:
    signature = recipe["source"]["source_signature"]
    model = legacy_class(
        n_inputs=signature["n_inputs"],
        n_outputs=signature["n_outputs"],
        sigmoid=signature["sigmoid"],
    )
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ConversionFailure(f"AGE legacy source strict load failed: {exc}") from exc
    return model


def _construct_target(recipe: Mapping[str, Any]) -> torch.nn.Module:
    owner = recipe["module"]
    if owner == "branch.seg":
        from branch.seg.models import UNetWithResnet50Encoder

        model = UNetWithResnet50Encoder(
            n_inputs=recipe["target"]["n_inputs"],
            n_outputs=recipe["target"]["n_outputs"],
            sigmoid=recipe["target"]["sigmoid"],
        )
    elif owner == "branch.bud":
        from branch.bud.historical import HistoricalResNet50Bud

        model = HistoricalResNet50Bud()
    elif owner == "branch.age":
        from branch.age.models import HistoricalResNet50Scalar
        from branch.age.portable import historical_age_config

        model = HistoricalResNet50Scalar(historical_age_config().model)
    else:
        raise ConversionFailure(f"Unsupported target owner {owner!r}")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != recipe["target"]["parameter_count"]:
        raise ConversionFailure(
            f"Target parameter count mismatch: expected "
            f"{recipe['target']['parameter_count']}, got {parameter_count}"
        )
    if len(model.state_dict()) != recipe["target"]["state_entry_count"]:
        raise ConversionFailure("Target state-entry count invariant failed")
    model.cpu()
    model.eval()
    return model


def _normalize_output(value: Any, label: str) -> torch.Tensor:
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ConversionFailure(f"{label} output container must contain exactly one tensor")
        value = value[0]
    if not isinstance(value, torch.Tensor):
        raise ConversionFailure(f"{label} output is {type(value).__name__}, not a tensor")
    if (
        value.device.type != "cpu"
        or value.dtype != torch.float32
        or value.layout != torch.strided
    ):
        raise ConversionFailure(f"{label} output must be a dense CPU float32 tensor")
    if not torch.isfinite(value).all():
        raise ConversionFailure(f"{label} output contains NaN or Infinity")
    return value.detach().contiguous()


def _input_tensor(recipe: Mapping[str, Any]) -> tuple[torch.Tensor, str]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(recipe["parity"]["input_seed"])
    value = torch.rand(
        tuple(recipe["parity"]["input_shape"]),
        dtype=torch.float32,
        device="cpu",
        generator=generator,
    ).contiguous()
    digest = hashlib.sha256(value.numpy().tobytes(order="C")).hexdigest()
    return value, digest


def _outputs_equal(
    legacy_model: torch.nn.Module,
    target_model: torch.nn.Module,
    inputs: torch.Tensor,
) -> torch.Tensor:
    with torch.inference_mode():
        legacy = _normalize_output(legacy_model(inputs), "legacy model")
        target = _normalize_output(target_model(inputs), "owning target model")
    if legacy.shape != target.shape or not torch.equal(legacy, target):
        maximum = None
        if legacy.shape == target.shape:
            maximum = float(torch.max(torch.abs(legacy - target)).item())
        raise ConversionFailure(
            f"Same-runtime CPU output parity failed: legacy={tuple(legacy.shape)}, "
            f"target={tuple(target.shape)}, maximum_absolute_difference={maximum}"
        )
    return legacy.detach().clone().contiguous()


def _converter_digest() -> tuple[str, str, str]:
    repository = Path(__file__).resolve().parents[2]
    converter_files = [
        str(path.relative_to(repository)).replace(os.sep, "/")
        for path in (repository / "tools" / "legacy_model_conversion").rglob("*.py")
        if "__pycache__" not in path.parts
    ]
    converter_sha = hash_file_set(repository, converter_files)
    schema_path = repository / "src" / "branch" / "models" / "manifest.py"
    lock_path = (
        repository
        / "tools"
        / "legacy_model_conversion"
        / "container"
        / "requirements.lock"
    )
    return converter_sha, sha256_file(schema_path), sha256_file(lock_path)


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "safetensors": safetensors_version,
    }


def _manifest(
    recipe: Mapping[str, Any],
    authorization: Mapping[str, Any],
    environment: Mapping[str, Any],
    *,
    recipe_sha256: str,
    converter_sha256: str,
    schema_sha256: str,
    dependency_lock_sha256: str,
    run_id: str,
    input_sha256: str,
    validation_log_sha256: str,
    timestamp_utc: str,
) -> dict[str, Any]:
    retained = authorization["retention"]
    object_ids = retained["object_ids"]
    source = recipe["source"]
    return {
        "schema_version": "branch.inference-artifact/v1",
        "artifact_id": recipe["artifact_id"],
        "artifact_version": recipe["artifact_version"],
        "module": recipe["module"],
        "role": recipe["role"],
        "architecture_profile": recipe["architecture_profile"],
        "tensor_keyspace": recipe["tensor_keyspace"],
        "state_entry_count": recipe["target"]["state_entry_count"],
        "model_contract": dict(recipe["model_contract"]),
        "inference_contract": dict(recipe["inference_contract"]),
        "source": {
            "delivery_id": source["delivery_id"],
            "path": source["checkpoint_relative_path"],
            "sha256": source["sha256"],
            "byte_size": source["byte_size"],
            "serialization_kind": source["serialization_kind"],
            "cuda_storage_tag": source["cuda_storage_tag"],
            "duplicates": list(source["duplicates"]),
            "retained_archive_object_id": retained["archive_id"],
            "source_snapshots": [
                {
                    "path": item["delivery_relative_path"],
                    "sha256": item["sha256"],
                    "import_spelling": item["import_spelling"],
                }
                for item in source["source_snapshots"]
            ],
            "configs": [
                {
                    "path": item["delivery_relative_path"],
                    "sha256": item["sha256"],
                    "classification": item["classification"],
                    "raw_archive_object_id": object_ids[item["delivery_relative_path"]],
                }
                for item in source["configs"]
            ],
        },
        "conversion": {
            "converter_commit": environment["converter_commit"],
            "converter_clean": environment["converter_clean"],
            "converter_sha256": converter_sha256,
            "recipe_sha256": recipe_sha256,
            "schema_sha256": schema_sha256,
            "command": environment["command"],
            "run_id": run_id,
            "timestamp_utc": timestamp_utc,
            "operating_system": platform.platform(),
            "versions": _versions(),
            "dependency_lock_sha256": dependency_lock_sha256,
            "isolation_image_digest": environment["image_digest"],
            "assertions": {
                "source_signature_verified": True,
                "mapping_name_position_agree": True,
                "strict_load": True,
                "tensor_readback_equal": True,
                "legacy_output_equal": True,
                "portable_output_equal": True,
                "input_seed": recipe["parity"]["input_seed"],
                "input_sha256": input_sha256,
                "validation_log_sha256": validation_log_sha256,
            },
        },
        "scientific_contract": dict(recipe["scientific_contract"]),
        "allowed_use": recipe["allowed_use"],
        "provisional": recipe["provisional"],
        "selection_scope": recipe["selection_scope"],
        "known_blockers": list(recipe["known_blockers"]),
    }


def _save_artifact(
    path: Path,
    tensors: Mapping[str, torch.Tensor],
    manifest: Mapping[str, Any],
) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite safetensors output: {path}")
    canonical = canonical_manifest_json(manifest)
    metadata = {
        "branch.manifest": canonical,
        "branch.manifest_sha256": hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest(),
    }
    save_file(dict(tensors), str(path), metadata=metadata)
    with path.open("rb+") as stream:
        os.fsync(stream.fileno())


def _expectation(path: Path, manifest: Mapping[str, Any]) -> ArtifactExpectation:
    return ArtifactExpectation(
        artifact_id=manifest["artifact_id"],
        artifact_version=manifest["artifact_version"],
        module=manifest["module"],
        role=manifest["role"],
        architecture_profile=manifest["architecture_profile"],
        byte_size=path.stat().st_size,
        sha256=sha256_file(path),
        manifest_sha256=manifest_sha256(manifest),
    )


def _owner_model_from_artifact(
    path: Path,
    expectation: ArtifactExpectation,
    recipe: Mapping[str, Any],
) -> torch.nn.Module:
    if recipe["module"] == "branch.seg":
        from branch.seg.portable import load_seg_artifact

        return load_seg_artifact(path, expectation=expectation, device="cpu").model
    if recipe["module"] == "branch.bud":
        from branch.bud.historical import load_historical_bud_artifact

        return load_historical_bud_artifact(
            path, expectation=expectation, device="cpu"
        ).model
    if recipe["module"] == "branch.age":
        from branch.age.portable import load_age_artifact

        return load_age_artifact(
            path,
            expectation=expectation,
            device="cpu",
            allow_provisional=True,
        ).model
    raise ConversionFailure(f"Unsupported owner {recipe['module']!r}")


def _verify_written_artifact(
    path: Path,
    manifest: Mapping[str, Any],
    mapped: Mapping[str, torch.Tensor],
    inputs: torch.Tensor,
    legacy_output: torch.Tensor,
    recipe: Mapping[str, Any],
) -> dict[str, Any]:
    expectation = _expectation(path, manifest)
    verified = inspect_artifact(
        path,
        expectation=expectation,
        load_tensors=True,
    )
    if verified.tensors is None or set(verified.tensors) != set(mapped):
        raise ConversionFailure("Production reader tensor keyspace disagrees after read-back")
    for key, source in mapped.items():
        loaded = verified.tensors[key]
        if (
            source.shape != loaded.shape
            or source.dtype != loaded.dtype
            or not torch.equal(source, loaded)
        ):
            raise ConversionFailure(
                f"Exact safetensors read-back failed for tensor {key!r}"
            )
    del verified
    gc.collect()
    owner_model = _owner_model_from_artifact(path, expectation, recipe)
    owner_model.cpu()
    owner_model.eval()
    with torch.inference_mode():
        output = _normalize_output(owner_model(inputs), "portable owner adapter")
    if output.shape != legacy_output.shape or not torch.equal(output, legacy_output):
        maximum = None
        if output.shape == legacy_output.shape:
            maximum = float(torch.max(torch.abs(output - legacy_output)).item())
        raise ConversionFailure(
            "Portable owner-adapter output parity failed; "
            f"maximum_absolute_difference={maximum}"
        )
    del owner_model
    gc.collect()
    return {
        "byte_size": expectation.byte_size,
        "sha256": expectation.sha256,
        "manifest_sha256": expectation.manifest_sha256,
        "tensor_count": len(mapped),
        "tensor_readback_equal": True,
        "portable_output_equal": True,
    }


def convert_one(
    *,
    recipe_path: Path,
    authorization_path: Path,
    image_lock_path: Path,
    checkpoint: Path,
    legacy_source_root: Path,
    config_root: Path,
    output_directory: Path,
    run_id: str,
) -> dict[str, Any]:
    output = ensure_empty_directory(output_directory)
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,127}", run_id):
        raise ConversionFailure("run_id must be a lowercase portable identifier")
    event_log = _EventLog(output / "worker_events.jsonl")
    event_log.append("worker_started", run_id=run_id)
    environment = _required_environment()
    recipe, authorization, image_lock = _verify_control_records(
        recipe_path, authorization_path, image_lock_path, environment
    )
    event_log.append("control_records_verified", artifact_id=recipe["artifact_id"])
    input_records = _verify_inputs(
        recipe,
        authorization,
        checkpoint=checkpoint,
        legacy_source_root=legacy_source_root,
        config_root=config_root,
    )
    event_log.append("immutable_inputs_verified", **input_records)
    environment_report = {
        "schema_version": "branch.model-conversion-environment/v1",
        "run_id": run_id,
        "artifact_id": recipe["artifact_id"],
        "converter_commit": environment["converter_commit"],
        "converter_clean": environment["converter_clean"],
        "isolation_image_digest": environment["image_digest"],
        "operating_system": platform.platform(),
        "versions": _versions(),
        "numpy_safe_globals": [],
    }

    safe_global_names: list[str] = []
    bundle_metadata: Optional[Mapping[str, Any]] = None
    with _legacy_import_root(
        legacy_source_root, recipe["source"]["legacy_import_spelling"]
    ):
        legacy_class = _import_legacy_class(recipe)
        if recipe["source"]["loader_policy"] == "trusted_serialized_module":
            legacy_model = _load_serialized_module(checkpoint)
            source_state = _source_signature(legacy_model, recipe)
            load_policy = "trusted_serialized_module_weights_only_false_cpu"
        else:
            source_state, bundle_metadata, safe_global_names = _load_state_bundle(
                checkpoint, recipe
            )
            legacy_model = _construct_legacy_from_bundle(
                legacy_class, source_state, recipe
            )
            source_state = _source_signature(legacy_model, recipe)
            load_policy = "weights_only_state_dict_bundle_cpu"
        event_log.append(
            "trusted_checkpoint_loaded",
            artifact_id=recipe["artifact_id"],
            checkpoint_sha256=recipe["source"]["sha256"],
            load_policy=load_policy,
            safe_globals=safe_global_names,
        )
        environment_report["numpy_safe_globals"] = safe_global_names
        if bundle_metadata is not None:
            environment_report["bundle_metadata"] = dict(bundle_metadata)
        write_json_exclusive(output / "environment.json", environment_report)

        target_model = _construct_target(recipe)
        mapped = map_state_dict(
            source_state,
            target_model.state_dict(),
            owner=recipe["module"],
        )
        try:
            target_model.load_state_dict(mapped, strict=True)
        except RuntimeError as exc:
            raise ConversionFailure(f"Owning target strict state load failed: {exc}") from exc
        event_log.append(
            "mapping_and_strict_load_verified",
            tensor_count=len(mapped),
            parameter_count=recipe["target"]["parameter_count"],
        )
        inputs, input_sha = _input_tensor(recipe)
        legacy_output = _outputs_equal(legacy_model, target_model, inputs)
        event_log.append(
            "same_runtime_output_equal",
            input_seed=recipe["parity"]["input_seed"],
            input_sha256=input_sha,
            output_shape=list(legacy_output.shape),
        )
        del legacy_model
        del target_model
        gc.collect()

    converter_sha, schema_sha, lock_sha = _converter_digest()
    if lock_sha != image_lock["dependency_lock_sha256"]:
        raise ConversionFailure(
            f"Image dependency lock hash mismatch: expected "
            f"{image_lock['dependency_lock_sha256']}, got {lock_sha}"
        )
    recipe_sha = sha256_file(recipe_path)
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    probe_manifest = _manifest(
        recipe,
        authorization,
        environment,
        recipe_sha256=recipe_sha,
        converter_sha256=converter_sha,
        schema_sha256=schema_sha,
        dependency_lock_sha256=lock_sha,
        run_id=run_id,
        input_sha256=input_sha,
        validation_log_sha256=_ZERO_DIGEST,
        timestamp_utc=timestamp,
    )
    probe_path = output / "model.probe.safetensors"
    _save_artifact(probe_path, mapped, probe_manifest)
    probe_result = _verify_written_artifact(
        probe_path, probe_manifest, mapped, inputs, legacy_output, recipe
    )
    event_log.append("probe_artifact_verified", **probe_result)

    attestation = {
        "schema_version": "branch.model-conversion-attestation/v1",
        "run_id": run_id,
        "artifact_id": recipe["artifact_id"],
        "source_sha256": recipe["source"]["sha256"],
        "recipe_sha256": recipe_sha,
        "input_seed": recipe["parity"]["input_seed"],
        "input_shape": recipe["parity"]["input_shape"],
        "input_sha256": input_sha,
        "source_signature_verified": True,
        "mapping_name_position_agree": True,
        "strict_load": True,
        "legacy_output_equal": True,
        "tensor_readback_equal": True,
        "portable_output_equal": True,
        "probe_artifact": probe_result,
    }
    attestation_path = write_json_exclusive(
        output / "validation_attestation.json", attestation
    )
    attestation_sha = sha256_file(attestation_path)
    final_manifest = _manifest(
        recipe,
        authorization,
        environment,
        recipe_sha256=recipe_sha,
        converter_sha256=converter_sha,
        schema_sha256=schema_sha,
        dependency_lock_sha256=lock_sha,
        run_id=run_id,
        input_sha256=input_sha,
        validation_log_sha256=attestation_sha,
        timestamp_utc=timestamp,
    )
    partial_path = output / "model.safetensors.partial"
    _save_artifact(partial_path, mapped, final_manifest)
    final_result = _verify_written_artifact(
        partial_path, final_manifest, mapped, inputs, legacy_output, recipe
    )
    final_path = output / "model.safetensors"
    if final_path.exists():
        raise FileExistsError(f"Refusing to overwrite final artifact: {final_path}")
    os.replace(str(partial_path), str(final_path))
    final_verified = inspect_artifact(
        final_path,
        expectation=_expectation(final_path, final_manifest),
        load_tensors=False,
    )
    if final_verified.sha256 != final_result["sha256"]:
        raise ConversionFailure("Atomic artifact publication changed its SHA-256")
    event_log.append("final_artifact_verified_and_published", **final_result)
    probe_path.unlink()
    event_log.append(
        "probe_artifact_removed_after_final_verification",
        probe_sha256=probe_result["sha256"],
    )
    parity_report = {
        "schema_version": "branch.model-conversion-parity/v1",
        "run_id": run_id,
        "artifact_id": recipe["artifact_id"],
        "load_policy": load_policy,
        "safe_globals": safe_global_names,
        "same_runtime_cpu": True,
        "tolerance": "torch.equal",
        "tensor_readback_equal": True,
        "portable_output_equal": True,
        "input_seed": recipe["parity"]["input_seed"],
        "input_sha256": input_sha,
        "probe_artifact": probe_result,
        "final_artifact": final_result,
        "validation_attestation_sha256": attestation_sha,
    }
    parity_path = write_json_exclusive(output / "parity_report.json", parity_report)
    event_log.append("worker_success_record_ready")
    event_log_sha = event_log.seal()
    worker_completion = {
        "schema_version": "branch.model-conversion-worker-completed/v1",
        "run_id": run_id,
        "artifact_id": recipe["artifact_id"],
        "artifact_version": recipe["artifact_version"],
        "artifact_path": "model.safetensors",
        "artifact_byte_size": final_result["byte_size"],
        "artifact_sha256": final_result["sha256"],
        "manifest_sha256": final_result["manifest_sha256"],
        "recipe_sha256": recipe_sha,
        "authorization_id": authorization["authorization_id"],
        "retained_source_archive_id": authorization["retention"]["archive_id"],
        "converter_commit": environment["converter_commit"],
        "converter_clean": environment["converter_clean"],
        "isolation_image_digest": environment["image_digest"],
        "trusted_checkpoint_sha256": recipe["source"]["sha256"],
        "trusted_checkpoint_load_policy": load_policy,
        "validation_attestation_sha256": attestation_sha,
        "parity_report_sha256": sha256_file(parity_path),
        "environment_report_sha256": sha256_file(output / "environment.json"),
        "worker_events_sha256": event_log_sha,
        "registrable": bool(environment["converter_clean"]),
    }
    write_json_atomic_new(output / "worker_completed.json", worker_completion)
    return worker_completion


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one pre-authorized legacy conversion inside a disposable worker"
    )
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--image-lock", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--legacy-source-root", required=True, type=Path)
    parser.add_argument("--config-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = convert_one(
            recipe_path=args.recipe.resolve(),
            authorization_path=args.authorization.resolve(),
            image_lock_path=args.image_lock.resolve(),
            checkpoint=args.checkpoint.resolve(),
            legacy_source_root=args.legacy_source_root.resolve(),
            config_root=args.config_root.resolve(),
            output_directory=args.output.resolve(),
            run_id=args.run_id,
        )
    except BaseException as exc:
        traceback.print_exc()
        try:
            output = args.output.resolve()
            if output.is_dir() and not (output / "worker_completed.json").exists():
                write_json_atomic_new(
                    output / "failed.json",
                    {
                        "schema_version": "branch.model-conversion-worker-failed/v1",
                        "run_id": args.run_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
        except BaseException:
            traceback.print_exc()
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
