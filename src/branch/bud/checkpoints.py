"""Validated, atomic Branch.Bud checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import random
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np
import torch

from branch.shared.paths import DataPathError, resolve_checkpoint
from .config import BudConfig
from .contracts import CHECKPOINT_SCHEMA
from .models import build_model, model_signature

PathLike = Union[str, Path]


def sha256_file(path: PathLike) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: Optional[Mapping[str, Any]]) -> bool:
    if not state:
        return False
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    return True


def _torch_load(path: Path) -> Mapping[str, Any]:
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(str(path), map_location="cpu")
    if not isinstance(payload, Mapping):
        raise DataPathError("Branch.Bud checkpoints must contain a dictionary, not a serialized module")
    return payload


@dataclass
class BudPredictor:
    model: torch.nn.Module
    device: str
    config: BudConfig
    checkpoint_path: Optional[Path] = None
    checkpoint_sha256: Optional[str] = None
    checkpoint_metadata: Mapping[str, Any] = None

    def __post_init__(self) -> None:
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        self.model.to(self.device)
        self.model.eval()
        self.checkpoint_metadata = dict(self.checkpoint_metadata or {})


def save_bud_checkpoint(
    model: torch.nn.Module,
    path: PathLike,
    config: BudConfig,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    step: int = 0,
    metrics: Optional[Mapping[str, Any]] = None,
    training_provenance: Optional[Mapping[str, Any]] = None,
    calibration: Optional[Mapping[str, Any]] = None,
    rng_state: Optional[Mapping[str, Any]] = None,
) -> Path:
    target = Path(path).expanduser().resolve()
    if target.suffix != ".pth":
        target = target / "model.pth"
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": CHECKPOINT_SCHEMA,
        "model_signature": model_signature(config.model),
        "config": config.to_dict(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
        "epoch": int(epoch),
        "step": int(step),
        "metrics": dict(metrics or {}),
        "training_provenance": dict(training_provenance or {}),
        "calibration": dict(calibration or {}),
        "rng_state": dict(rng_state or capture_rng_state()),
    }
    temporary = target.with_name(target.name + ".tmp")
    try:
        torch.save(payload, str(temporary))
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def refresh_bud_checkpoint_provenance(
    path: PathLike,
    training_provenance: Mapping[str, Any],
) -> Path:
    """Atomically refresh durable run history without changing best-epoch weights or metrics."""
    target, payload, _ = read_bud_checkpoint(path)
    updated = dict(payload)
    updated["training_provenance"] = dict(training_provenance)
    temporary = target.with_name(target.name + ".tmp")
    try:
        torch.save(updated, str(temporary))
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def read_bud_checkpoint(path: PathLike) -> tuple:
    target = Path(path).expanduser().resolve()
    if target.is_dir():
        target = resolve_checkpoint(target)
    if not target.is_file():
        raise DataPathError(f"Branch.Bud checkpoint was not found: {target}")
    payload = _torch_load(target)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA:
        found = payload.get("schema_version", "missing")
        raise DataPathError(
            f"Checkpoint {target} is not a {CHECKPOINT_SCHEMA} checkpoint (schema={found!r}); "
            "SEG and legacy serialized checkpoints are not accepted"
        )
    required = {"model_signature", "config", "model_state_dict"}
    missing = required - set(payload)
    if missing:
        raise DataPathError(f"Checkpoint {target} is missing field(s): {', '.join(sorted(missing))}")
    try:
        config = BudConfig.from_dict(payload["config"])
    except (TypeError, ValueError) as exc:
        raise DataPathError(f"Checkpoint {target} has invalid Branch.Bud configuration: {exc}") from exc
    expected = model_signature(config.model)
    if dict(payload["model_signature"]) != expected:
        raise DataPathError("Checkpoint model signature does not match its configuration")
    return target, payload, config


def load_bud_checkpoint(path: PathLike, device: str = "cpu") -> BudPredictor:
    target, payload, config = read_bud_checkpoint(path)
    model = build_model(config.model)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except (RuntimeError, TypeError) as exc:
        raise DataPathError(f"Checkpoint model weights are incompatible: {exc}") from exc
    return BudPredictor(
        model=model,
        device=device,
        config=config,
        checkpoint_path=target,
        checkpoint_sha256=sha256_file(target),
        checkpoint_metadata={
            "schema_version": payload["schema_version"],
            "epoch": payload.get("epoch"),
            "step": payload.get("step"),
            "metrics": payload.get("metrics", {}),
            "training_provenance": payload.get("training_provenance", {}),
            "calibration": payload.get("calibration", {}),
        },
    )
