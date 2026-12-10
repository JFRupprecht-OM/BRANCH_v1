"""Strict, atomic, status-aware checkpoints for Branch.Age."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import numbers
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch

from branch.shared.paths import DataPathError, resolve_checkpoint
from .config import AgeConfig
from .contracts import CHECKPOINT_SCHEMA, MAX_AGE_FRAMES, RESULT_SCHEMA, TEMPORAL_HISTORY
from .models import build_model, model_signature
from .targets import AMBIGUITY_RING_R2_FOOTPRINT

PathLike = Union[str, Path]


def _primitive_metadata(value: Any, path: str = "metadata") -> Any:
    """Copy metadata into weights-only-safe exact built-in primitives."""

    if value is None or type(value) in (bool, int, str):
        return value
    if isinstance(value, str):
        return str(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        converted = float(value)
        if not math.isfinite(converted):
            raise ValueError(f"AGE checkpoint {path} must be finite")
        return converted
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"AGE checkpoint {path} keys must be strings")
            result[str(key)] = _primitive_metadata(item, f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _primitive_metadata(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise ValueError(
        f"AGE checkpoint {path} contains unsupported metadata type "
        f"{type(value).__name__}"
    )

def _validate_optional_sha256(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    digest = str(value).lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"AGE checkpoint {name} must be null or a SHA-256 digest")
    return digest

def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_file(path: PathLike) -> Path:
    target = Path(path).expanduser().resolve()
    if target.is_dir():
        target = resolve_checkpoint(target)
    return target


def _torch_load_weights(path: Path) -> Mapping[str, Any]:
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise DataPathError(
            "This PyTorch build lacks safe weights-only loading required by Branch.Age"
        ) from exc
    except Exception as exc:
        raise DataPathError(f"Could not safely load AGE checkpoint {path}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise DataPathError("Branch.Age checkpoints must be dictionaries, not serialized modules")
    return payload


@dataclass
class AgePredictor:
    model: torch.nn.Module
    device: str
    config: AgeConfig
    checkpoint_path: Optional[Path] = None
    checkpoint_sha256: Optional[str] = None
    checkpoint_metadata: Mapping[str, Any] = None

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda"):
            raise ValueError("AGE predictor device must be cpu or cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        self.model.to(self.device)
        self.model.eval()
        self.checkpoint_metadata = dict(self.checkpoint_metadata or {})

    @property
    def provisional(self) -> bool:
        return bool(self.checkpoint_metadata.get("provisional", False))

    @property
    def promoted(self) -> bool:
        return bool(self.checkpoint_metadata.get("promoted", False))


def save_age_checkpoint(
    model: torch.nn.Module,
    path: PathLike,
    config: AgeConfig,
    *,
    step: int = 0,
    epoch: int = 0,
    metrics: Optional[Mapping[str, Any]] = None,
    calibration: Optional[Mapping[str, Any]] = None,
    training_provenance: Optional[Mapping[str, Any]] = None,
    supervision_statistics: Optional[Mapping[str, Any]] = None,
    dataset_manifest_sha256: Optional[str] = None,
    split_manifest_sha256: Optional[str] = None,
    wall_time_seconds: Optional[float] = None,
    peak_memory_bytes: Optional[int] = None,
) -> Path:
    target = Path(path).expanduser().resolve()
    if target.suffix.lower() != ".pth":
        target = target / "model.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    training = config.training
    if type(step) is not int or step < 0:
        raise ValueError("AGE checkpoint step must be a nonnegative integer")
    if type(epoch) is not int or epoch < 0:
        raise ValueError("AGE checkpoint epoch must be a nonnegative integer")
    if wall_time_seconds is not None:
        wall_time_seconds = float(wall_time_seconds)
        if not math.isfinite(wall_time_seconds) or wall_time_seconds < 0:
            raise ValueError(
                "AGE checkpoint wall_time_seconds must be finite and nonnegative"
            )
    if peak_memory_bytes is not None:
        if isinstance(peak_memory_bytes, bool) or not isinstance(
            peak_memory_bytes, numbers.Integral
        ):
            raise ValueError("AGE checkpoint peak_memory_bytes must be an integer")
        peak_memory_bytes = int(peak_memory_bytes)
        if peak_memory_bytes < 0:
            raise ValueError(
                "AGE checkpoint peak_memory_bytes must be finite and nonnegative"
            )
    dataset_manifest_sha256 = _validate_optional_sha256(
        dataset_manifest_sha256, "dataset_manifest_sha256"
    )
    split_manifest_sha256 = _validate_optional_sha256(
        split_manifest_sha256, "split_manifest_sha256"
    )
    payload: Dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA,
        "result_schema_version": RESULT_SCHEMA,
        "temporal_history": TEMPORAL_HISTORY,
        "max_age_frames": MAX_AGE_FRAMES,
        "preprocessing_profile": config.preprocessing.profile,
        "tiling_profile": config.tiling.profile,
        "model_signature": _primitive_metadata(
            model_signature(config.model), "model_signature"
        ),
        "config": _primitive_metadata(config.to_dict(), "config"),
        "model_state_dict": model.state_dict(),
        "step": int(step),
        "epoch": int(epoch),
        "metrics": _primitive_metadata(dict(metrics or {}), "metrics"),
        "calibration": _primitive_metadata(dict(calibration or {}), "calibration"),
        "training_provenance": _primitive_metadata(
            dict(training_provenance or {}), "training_provenance"
        ),
        "supervision_statistics": _primitive_metadata(
            dict(supervision_statistics or {}), "supervision_statistics"
        ),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "wall_time_seconds": None if wall_time_seconds is None else float(wall_time_seconds),
        "peak_memory_bytes": None if peak_memory_bytes is None else int(peak_memory_bytes),
        "target_base": training.target_base,
        "age_target_profile": training.age_target_profile,
        "support_rule": training.support_rule,
        "support_ring_footprint": (
            AMBIGUITY_RING_R2_FOOTPRINT.astype(int).tolist()
            if training.support_rule == "ambiguity_ring_r2_provisional"
            else None
        ),
        "provisional": bool(training.provisional),
        "promoted": bool(training.promoted),
        "selection_scope": training.selection_scope,
        "source_independence_verified": bool(training.source_independence_verified),
    }
    temporary = target.with_name(target.name + ".tmp")
    try:
        torch.save(payload, str(temporary))
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def read_age_checkpoint(path: PathLike) -> tuple[Path, Mapping[str, Any], AgeConfig]:
    target = _checkpoint_file(path)
    if not target.is_file():
        raise DataPathError(f"Branch.Age checkpoint was not found: {target}")
    payload = _torch_load_weights(target)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA:
        raise DataPathError(
            f"Checkpoint {target} is not a {CHECKPOINT_SCHEMA} checkpoint "
            f"(schema={payload.get('schema_version', 'missing')!r})"
        )
    required = {
        "model_signature",
        "config",
        "model_state_dict",
        "result_schema_version",
        "temporal_history",
        "max_age_frames",
        "preprocessing_profile",
        "tiling_profile",
        "target_base",
        "age_target_profile",
        "support_rule",
        "provisional",
        "promoted",
        "selection_scope",
        "source_independence_verified",
        "support_ring_footprint",
        "step",
        "epoch",
        "metrics",
        "calibration",
        "training_provenance",
        "supervision_statistics",
        "dataset_manifest_sha256",
        "split_manifest_sha256",
        "wall_time_seconds",
        "peak_memory_bytes",
    }
    missing = required - set(payload)
    if missing:
        raise DataPathError(f"AGE checkpoint is missing fields: {', '.join(sorted(missing))}")
    try:
        _primitive_metadata(
            {
                name: payload[name]
                for name in required
                if name != "model_state_dict"
            },
            "checkpoint_metadata",
        )
    except ValueError as exc:
        raise DataPathError(str(exc)) from exc
    try:
        config = AgeConfig.from_dict(payload["config"])
    except (TypeError, ValueError) as exc:
        raise DataPathError(f"AGE checkpoint has invalid configuration: {exc}") from exc
    if dict(payload["model_signature"]) != model_signature(config.model):
        raise DataPathError("AGE checkpoint model signature does not match its configuration")
    locked = {
        "target_base": config.training.target_base,
        "age_target_profile": config.training.age_target_profile,
        "support_rule": config.training.support_rule,
        "provisional": config.training.provisional,
        "promoted": config.training.promoted,
        "selection_scope": config.training.selection_scope,
        "source_independence_verified": config.training.source_independence_verified,
    }
    fixed_contract = {
        "result_schema_version": RESULT_SCHEMA,
        "temporal_history": TEMPORAL_HISTORY,
        "max_age_frames": MAX_AGE_FRAMES,
        "preprocessing_profile": config.preprocessing.profile,
        "tiling_profile": config.tiling.profile,
    }
    for name, expected in fixed_contract.items():
        if payload[name] != expected:
            raise DataPathError(f"AGE checkpoint field {name!r} disagrees with its locked contract")
    if not isinstance(payload.get("supervision_statistics", {}), Mapping):
        raise DataPathError("AGE checkpoint supervision_statistics must be a mapping")
    for name, expected in locked.items():
        if payload[name] != expected:
            raise DataPathError(f"AGE checkpoint field {name!r} disagrees with its locked configuration")
    expected_footprint = (
        AMBIGUITY_RING_R2_FOOTPRINT.astype(int).tolist()
        if config.training.support_rule == "ambiguity_ring_r2_provisional"
        else None
    )
    if payload["support_ring_footprint"] != expected_footprint:
        raise DataPathError(
            "AGE checkpoint support_ring_footprint disagrees with its support rule"
        )
    for name in ("dataset_manifest_sha256", "split_manifest_sha256"):
        try:
            _validate_optional_sha256(payload[name], name)
        except ValueError as exc:
            raise DataPathError(str(exc)) from exc
    for name in ("step", "epoch"):
        if type(payload[name]) is not int or payload[name] < 0:
            raise DataPathError(f"AGE checkpoint {name} must be a nonnegative integer")
    for name in ("wall_time_seconds", "peak_memory_bytes"):
        value = payload[name]
        if value is not None and (
            not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
        ):
            raise DataPathError(f"AGE checkpoint {name} must be null or finite and nonnegative")
    for name in ("metrics", "training_provenance"):
        if not isinstance(payload[name], Mapping):
            raise DataPathError(f"AGE checkpoint {name} must be a mapping")
    calibration = payload.get("calibration", {})
    if not isinstance(calibration, Mapping):
        raise DataPathError("AGE checkpoint calibration must be a mapping")
    for name in ("support_temperature", "age_temperature"):
        value = float(calibration.get(name, 1.0))
        if not torch.isfinite(torch.tensor(value)) or value <= 0:
            raise DataPathError(f"AGE checkpoint calibration {name} must be finite and positive")
    threshold = float(calibration.get("support_threshold", config.inference.support_threshold))
    if not 0 <= threshold <= 1:
        raise DataPathError("AGE checkpoint support threshold must be in [0,1]")
    return target, payload, config


def load_age_checkpoint(
    path: PathLike,
    device: str = "cpu",
    *,
    allow_provisional: bool = False,
) -> AgePredictor:
    target, payload, config = read_age_checkpoint(path)
    if bool(payload["provisional"]) and not allow_provisional:
        raise DataPathError(
            "AGE checkpoint is provisional and requires allow_provisional=True; "
            f"selection_scope={payload['selection_scope']!r}"
        )
    model = build_model(config.model)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise DataPathError(f"AGE checkpoint model weights are incompatible: {exc}") from exc
    metadata = {
        key: payload.get(key)
        for key in (
            "schema_version",
            "step",
            "epoch",
            "metrics",
            "calibration",
            "training_provenance",
            "result_schema_version",
            "temporal_history",
            "max_age_frames",
            "preprocessing_profile",
            "tiling_profile",
            "supervision_statistics",
            "dataset_manifest_sha256",
            "split_manifest_sha256",
            "wall_time_seconds",
            "peak_memory_bytes",
            "target_base",
            "age_target_profile",
            "support_rule",
            "support_ring_footprint",
            "provisional",
            "promoted",
            "selection_scope",
            "source_independence_verified",
        )
    }
    return AgePredictor(
        model=model,
        device=device,
        config=config,
        checkpoint_path=target,
        checkpoint_sha256=sha256_file(target),
        checkpoint_metadata=metadata,
    )
