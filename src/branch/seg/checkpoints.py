"""Deterministic SEG checkpoint loading and reference-compatible saving."""

from __future__ import annotations

import os
from pathlib import Path
import random
from typing import Optional, Union

import numpy as np
import torch

from branch.shared.paths import DataPathError, resolve_checkpoint
from .models import create_model

PathLike = Union[str, Path]


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    folder: PathLike,
    n_steps: int,
    loss_history,
    model_choice: str,
    scheduler: Optional[object] = None,
    *,
    run_id: Optional[str] = None,
    sampling: Optional[str] = None,
    rng_states: Optional[dict] = None,
    atomic: bool = True,
    runtime_seconds: Optional[float] = None,
) -> Path:
    """Save ``states_dicts.pth`` using the established reference fields."""
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_choice": model_choice,
        "n_inputs": model.n_inputs,
        "n_outputs": model.n_outputs,
        "sigmoid": model.sigmoid,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "train_loss_history": loss_history,
        "n_steps": n_steps,
        "checkpoint_version": 2,
        "completed_steps": n_steps,
        "run_id": run_id,
        "sampling": sampling,
        "rng_states": capture_rng_states() if rng_states is None else rng_states,
        "runtime_seconds": runtime_seconds,
    }
    if hasattr(model, "window_size"):
        checkpoint["window_size"] = model.window_size
    target = directory / "states_dicts.pth"
    if atomic:
        temporary = directory / "states_dicts.pth.tmp"
        try:
            torch.save(checkpoint, str(temporary))
            os.replace(str(temporary), str(target))
        finally:
            if temporary.exists():
                temporary.unlink()
    else:
        torch.save(checkpoint, str(target))
    return target


def capture_rng_states() -> dict:
    result = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        result["torch_cuda"] = torch.cuda.get_rng_state_all()
    return result


def restore_rng_states(states: Optional[dict]) -> bool:
    """Restore all RNG streams; return False for a legacy checkpoint."""
    if not states:
        return False
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if states.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["torch_cuda"])
    return True


def _torch_load(target: Path):
    """Deserialize a SEG checkpoint with the full pickle loader.

    A SEG checkpoint holds NumPy random states next to the weights, and
    ``model.pth`` is a whole pickled module, so the restricted loader cannot
    read either. PyTorch 2.6 made that restricted loader the default; the
    argument is stated so that every PyTorch version behaves the same. The full
    loader executes code from the file: load only checkpoints you trust.
    """
    return torch.load(str(target), map_location="cpu", weights_only=False)


def read_checkpoint(path: PathLike) -> tuple:
    """Return the resolved path and raw state-dict checkpoint metadata."""
    target = Path(path).expanduser().resolve()
    if target.is_dir():
        target = resolve_checkpoint(target)
    if target.name != "states_dicts.pth" or not target.is_file():
        raise DataPathError(f"A resumable checkpoint must be an existing states_dicts.pth: {target}")
    return target, _torch_load(target)


def load_checkpoint(path: PathLike, load_optimizer: bool = False):
    """Load exactly one supported checkpoint and reconstruct its SEG model."""
    target = Path(path).expanduser().resolve()
    if target.is_dir():
        target = resolve_checkpoint(target)
    if not target.is_file():
        raise DataPathError(f"Checkpoint was not found: {target}")
    if target.name == "model.pth":
        model = _torch_load(target)
        return model, None, None, None, None
    if target.name != "states_dicts.pth":
        raise DataPathError(f"Unsupported checkpoint name {target.name!r}; expected model.pth or states_dicts.pth")
    checkpoint = _torch_load(target)
    required = {"model_choice", "n_inputs", "n_outputs", "sigmoid", "model_state_dict"}
    missing = required - set(checkpoint)
    if missing:
        raise DataPathError(f"Checkpoint {target} is missing field(s): {', '.join(sorted(missing))}")
    model = create_model(
        checkpoint["model_choice"],
        checkpoint["n_inputs"],
        checkpoint["n_outputs"],
        checkpoint["sigmoid"],
        checkpoint.get("window_size"),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = None
    if load_optimizer and checkpoint.get("optimizer_state_dict") is not None:
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return (
        model,
        optimizer,
        None,
        checkpoint.get("n_steps"),
        checkpoint.get("train_loss_history"),
    )
