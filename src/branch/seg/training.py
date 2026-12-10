"""SEG training flow adapted from the reference trainer."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Iterable, Optional
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoints import read_checkpoint, restore_rng_states, save_checkpoint
from .data import ReferenceBatchSampler
from .losses import dice_loss


def _model_output(model: torch.nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    output = model(inputs)
    return output[0] if isinstance(output, (list, tuple)) else output


def train_one_step(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    loss_mode: str = "separated_dice",
) -> float:
    """Run one reference-equivalent optimizer step on CPU or the model device."""
    model.train()
    optimizer.zero_grad()
    prediction = _model_output(model, inputs.float())
    targets = targets.float()
    if loss_mode == "separated_dice":
        losses = [dice_loss(prediction[:, index : index + 1], targets[:, index : index + 1]) for index in range(targets.shape[1])]
        loss = sum(losses) / len(losses)
    elif loss_mode == "volumetric_dice":
        loss = dice_loss(prediction, targets)
    else:
        raise ValueError(f"Unsupported SEG loss mode {loss_mode!r}")
    detached = float(loss.detach())
    if not torch.isfinite(loss).item() or not 0.0 <= detached <= 1.0 + 1e-6:
        raise RuntimeError(f"SEG loss is non-finite or outside [0, 1]: {detached}")
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())


def train(
    model: torch.nn.Module,
    dataset,
    output_directory: Path,
    *,
    model_choice: str,
    num_steps: int = 10000,
    batch_size: int = 5,
    learning_rate: float = 1e-4,
    loss_mode: str = "separated_dice",
    device: str = "cpu",
    parameters: Optional[dict] = None,
    seed: int = 20260721,
    sampling: str = "reference",
    run_id: Optional[str] = None,
    checkpoint_interval: int = 1000,
    resume: Optional[Path] = None,
    artifact_directory: Optional[Path] = None,
) -> np.ndarray:
    """Train SEG for a fixed number of steps and save established artifacts."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval must be positive")
    if sampling not in ("reference", "indexed"):
        raise ValueError("sampling must be 'reference' or 'indexed'")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    completed_steps = 0
    history_values = []
    previous_runtime = 0.0
    if resume is not None:
        _, checkpoint = read_checkpoint(resume)
        model.load_state_dict(checkpoint["model_state_dict"])
        if checkpoint.get("optimizer_state_dict") is None:
            raise ValueError("Resume checkpoint does not contain optimizer state")
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        completed_steps = int(checkpoint.get("completed_steps", checkpoint.get("n_steps", 0)) or 0)
        previous_runtime = float(checkpoint.get("runtime_seconds") or 0.0)
        stored_history = checkpoint.get("train_loss_history", [])
        history_values = [float(value) for value in np.asarray(stored_history).reshape(-1)[:completed_steps]]
        if len(history_values) != completed_steps:
            raise ValueError("Resume checkpoint loss history is shorter than its completed step count")
        checkpoint_sampling = checkpoint.get("sampling")
        if checkpoint_sampling and checkpoint_sampling != sampling:
            raise ValueError(
                f"Resume checkpoint used sampling={checkpoint_sampling!r}, not requested {sampling!r}"
            )
        if not restore_rng_states(checkpoint.get("rng_states")):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
    if completed_steps > num_steps:
        raise ValueError(
            f"Resume checkpoint already completed {completed_steps} steps, beyond requested {num_steps}"
        )

    if sampling == "reference":
        reference_sampler = ReferenceBatchSampler(dataset, batch_size)
        next_batch = reference_sampler.next_batch
    else:
        generator = torch.Generator()
        generator.manual_seed(seed)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
        iterator: Iterable = iter(loader)

        def next_batch():
            nonlocal iterator
            try:
                return next(iterator)
            except StopIteration:
                iterator = iter(loader)
                return next(iterator)

    started = time.perf_counter()
    for step in range(completed_steps, num_steps):
        inputs, targets = next_batch()
        value = train_one_step(model, inputs.to(device), targets.to(device), optimizer, loss_mode)
        history_values.append(value)
        just_completed = step + 1
        if just_completed % checkpoint_interval == 0 or just_completed == num_steps:
            elapsed = time.perf_counter() - started
            save_checkpoint(
                model,
                optimizer,
                output_directory,
                just_completed,
                np.asarray(history_values, dtype=np.float64),
                model_choice,
                run_id=run_id,
                sampling=sampling,
                runtime_seconds=previous_runtime + elapsed,
            )
            print(
                f"step={just_completed}/{num_steps} loss={value:.8f} "
                f"steps_per_second={(just_completed - completed_steps) / max(elapsed, 1e-12):.4f}",
                flush=True,
            )
    history = np.asarray(history_values, dtype=np.float64)
    elapsed = time.perf_counter() - started
    with (output_directory / "loss.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["loss"])
        writer.writerows((float(value),) for value in history)
    with (output_directory / "param.json").open("w", encoding="utf-8") as stream:
        json.dump(parameters or {}, stream, sort_keys=True, indent=2)
    summary = {
        "run_id": run_id,
        "seed": seed,
        "sampling": sampling,
        "completed_steps": num_steps,
        "resumed_from_step": completed_steps,
        "runtime_seconds_this_invocation": elapsed,
        "runtime_seconds_total": previous_runtime + elapsed,
        "steps_per_second_this_invocation": (num_steps - completed_steps) / max(elapsed, 1e-12),
        "steps_per_second_total": num_steps / max(previous_runtime + elapsed, 1e-12),
        "final_loss": float(history[-1]) if len(history) else None,
    }
    destinations = [output_directory / "training_summary.json"]
    if artifact_directory is not None:
        artifact_directory = Path(artifact_directory)
        artifact_directory.mkdir(parents=True, exist_ok=True)
        destinations.append(artifact_directory / "training_summary.json")
        with (artifact_directory / "loss.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["loss"])
            writer.writerows((float(value),) for value in history)
    for destination in destinations:
        with destination.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, sort_keys=True, indent=2)
    return history
