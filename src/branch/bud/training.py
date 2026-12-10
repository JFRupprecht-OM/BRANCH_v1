"""Seeded Branch.Bud training with event-metric checkpoint selection."""

from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from skimage import measure

from .config import BudConfig
from .metrics import component_event_metrics

import torch
from torch.utils.data import DataLoader

from .checkpoints import (
    read_bud_checkpoint,
    refresh_bud_checkpoint_provenance,
    restore_rng_state,
    save_bud_checkpoint,
)
from .data import BudDataset, balanced_sampler, compute_pos_weight
from .inference import predict_logits_tiled
from .losses import bud_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _reset_trainable_module(module: torch.nn.Module) -> None:
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()


def train_one_step(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    config: BudConfig,
    pos_weight: float,
) -> Dict[str, float]:
    model.train()
    optimizer.zero_grad()
    logits = model(inputs.float())
    losses = bud_loss(
        logits, targets.float(), valid.float(), pos_weight=pos_weight,
        bce_weight=config.training.bce_weight, dice_weight=config.training.dice_weight,
    )
    if not torch.isfinite(losses["total"]):
        raise RuntimeError("Branch.Bud training loss became non-finite")
    losses["total"].backward()
    if config.training.gradient_clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_norm)
    optimizer.step()
    return {name: float(value.detach().cpu()) for name, value in losses.items()}


def _component_events(mask: np.ndarray, probability: Optional[np.ndarray] = None) -> Tuple[Sequence[Any], np.ndarray]:
    labels = measure.label(mask, connectivity=2).astype(np.uint32)[None, ...]
    events = []
    for region in measure.regionprops(labels[0]):
        component = labels[0] == region.label
        confidence = 1.0 if probability is None else float(np.asarray(probability)[component].mean())
        events.append(SimpleNamespace(
            event_id=f"component:{region.label}", label_id=int(region.label),
            transition_index=0, confidence=confidence,
        ))
    return events, labels


def validate_model(
    model: torch.nn.Module,
    dataset: BudDataset,
    config: BudConfig,
    device: str,
    pos_weight: float,
) -> Dict[str, Any]:
    """Validate every reviewed transition on its complete image grid using tiled inference."""
    if dataset.training:
        raise ValueError("Full-transition validation requires a BudDataset with training=False")
    threshold = config.postprocessing.probability_threshold
    if threshold is None:
        raise ValueError("Training validation requires an explicit probability_threshold")
    model.eval()
    losses = []
    per_sequence = []
    tp = fp = fn = 0
    for index in range(len(dataset)):
        inputs, targets, valid = dataset[index]
        logits_np = predict_logits_tiled(
            model,
            inputs.detach().cpu().numpy()[None],
            config.tiling,
            device=device,
        )[0]
        logits = torch.from_numpy(logits_np)[None, None]
        target_tensor = targets.detach().cpu().float()[None]
        valid_tensor = valid.detach().cpu().float()[None]
        batch_losses = bud_loss(
            logits, target_tensor, valid_tensor, pos_weight=pos_weight,
            bce_weight=config.training.bce_weight, dice_weight=config.training.dice_weight,
        )
        loss = float(batch_losses["total"].detach().cpu())
        if not math.isfinite(loss):
            raise RuntimeError("Branch.Bud validation loss became non-finite")
        losses.append(loss)
        probability = torch.sigmoid(torch.from_numpy(logits_np)).numpy()
        target = targets.detach().cpu().numpy()[0] > 0.5
        scorable = valid.detach().cpu().numpy()[0] > 0.5
        result = component_event_metrics(
            (probability >= threshold) & scorable,
            target & scorable,
            config.evaluation.spatial_tolerance_px,
            connectivity=config.postprocessing.connectivity,
        )
        tp += int(result["tp"])
        fp += int(result["fp"])
        fn += int(result["fn"])
        identity = dataset.sample_identity(index)
        per_sequence.append({
            **identity,
            "loss": loss,
            "event_tp": int(result["tp"]),
            "event_fp": int(result["fp"]),
            "event_fn": int(result["fn"]),
            "event_precision": float(result["precision"]),
            "event_recall": float(result["recall"]),
            "event_f1": float(result["f1"]),
            "image_shape": [int(value) for value in probability.shape],
        })
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "event_tp": tp, "event_fp": fp, "event_fn": fn,
        "event_precision": precision, "event_recall": recall, "event_f1": f1,
        "per_sequence": per_sequence,
    }


def _finite_or(value: Any, fallback: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if math.isfinite(result) else fallback


def checkpoint_rank(record: Mapping[str, Any]) -> Tuple[float, float, float, float, float]:
    """Return the exact F1/recall/FP/loss/epoch checkpoint comparison tuple."""
    return (
        _finite_or(record.get("event_f1"), -float("inf")),
        _finite_or(record.get("event_recall"), -float("inf")),
        -_finite_or(record.get("event_fp"), float("inf")),
        -_finite_or(record.get("loss"), float("inf")),
        -_finite_or(record.get("epoch"), float("inf")),
    )


def is_better_checkpoint(candidate: Mapping[str, Any], incumbent: Optional[Mapping[str, Any]]) -> bool:
    return incumbent is None or checkpoint_rank(candidate) > checkpoint_rank(incumbent)


def select_best_record(records: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    best = None
    for record in records:
        if is_better_checkpoint(record, best):
            best = dict(record)
    return best


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _json_text(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _write_run_artifacts(
    output: Path,
    config: BudConfig,
    history: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> None:
    _atomic_write_text(output / "config.json", _json_text(config.to_dict()))
    metrics = "".join(json.dumps(dict(record), sort_keys=True, allow_nan=False) + "\n" for record in history)
    _atomic_write_text(output / "metrics.jsonl", metrics)
    buffer = io.StringIO(newline="")
    fieldnames = (
        "epoch", "training_loss", "loss", "event_tp", "event_fp", "event_fn",
        "event_precision", "event_recall", "event_f1", "train_seconds",
        "validation_seconds", "epoch_trainer_seconds", "cumulative_trainer_seconds",
        "stop_reason",
    )
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for record in history:
        writer.writerow({name: record.get(name) for name in fieldnames})
    _atomic_write_text(output / "loss.csv", buffer.getvalue())
    _atomic_write_text(output / "training_summary.json", _json_text(summary))


def _resume_signature(config: BudConfig) -> Dict[str, Any]:
    payload = config.to_dict()
    payload["training"] = dict(payload["training"])
    payload["training"].pop("epochs", None)
    return payload


def _training_summary(
    output: Path,
    config: BudConfig,
    history: Sequence[Mapping[str, Any]],
    resumed_from_epoch: int,
    best_record: Optional[Mapping[str, Any]],
    pos_weight: float,
    max_training_hours: Optional[float],
    stop_reason: str,
) -> Dict[str, Any]:
    completed_epochs = int(history[-1]["epoch"]) if history else 0
    train_seconds = sum(_finite_or(record.get("train_seconds"), 0.0) for record in history)
    validation_seconds = sum(_finite_or(record.get("validation_seconds"), 0.0) for record in history)
    cumulative = _finite_or(
        history[-1].get("cumulative_trainer_seconds") if history else 0.0,
        train_seconds + validation_seconds,
    )
    selected = dict(best_record or {})
    return {
        "schema_version": "branch.bud.training-summary/v1",
        "completed_epochs": completed_epochs,
        "resumed_from_epoch": int(resumed_from_epoch),
        "epoch_ceiling": int(config.training.epochs),
        "stop_reason": stop_reason,
        "max_training_hours": max_training_hours,
        "max_training_seconds": None if max_training_hours is None else max_training_hours * 3600.0,
        "total_train_seconds": train_seconds,
        "total_validation_seconds": validation_seconds,
        "cumulative_trainer_seconds": cumulative,
        "budget_remaining_seconds": None if max_training_hours is None else max(
            0.0, max_training_hours * 3600.0 - cumulative
        ),
        "budget_overrun_seconds": None if max_training_hours is None else max(
            0.0, cumulative - max_training_hours * 3600.0
        ),
        "invocation_trainer_seconds": sum(
            _finite_or(record.get("epoch_trainer_seconds"), 0.0)
            for record in history if int(record.get("epoch", 0)) > resumed_from_epoch
        ),
        "best_metric_name": config.training.checkpoint_metric,
        "best_metric": selected.get(config.training.checkpoint_metric),
        "best_epoch": selected.get("epoch"),
        "best_metrics": {
            name: selected.get(name)
            for name in (
                "event_tp", "event_fp", "event_fn", "event_precision",
                "event_recall", "event_f1", "loss",
            )
        } if selected else None,
        "checkpoint_comparator": [
            "higher event_f1", "higher event_recall", "fewer event_fp",
            "lower validation loss", "earlier epoch",
        ],
        "seed": config.training.seed,
        "pos_weight": pos_weight,
        "best_checkpoint": str(output / "best" / "model.pth"),
        "last_checkpoint": str(output / "last" / "model.pth"),
    }


def train(
    model: torch.nn.Module,
    train_dataset: BudDataset,
    validation_dataset: BudDataset,
    output_directory: Path,
    config: BudConfig,
    *,
    device: str = "cpu",
    resume: Optional[Path] = None,
    training_provenance: Optional[Dict[str, Any]] = None,
    max_training_hours: Optional[float] = None,
    _clock: Callable[[], float] = time.perf_counter,
) -> Dict[str, Any]:
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if max_training_hours is not None:
        max_training_hours = float(max_training_hours)
        if not math.isfinite(max_training_hours) or max_training_hours <= 0:
            raise ValueError("max_training_hours must be finite and positive")
    max_training_seconds = None if max_training_hours is None else max_training_hours * 3600.0
    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config.training.seed)
    if resume is None:
        model.apply(_reset_trainable_module)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay
    )
    start_epoch = 0
    completed_steps = 0
    history = []
    best_record = None
    if resume is not None:
        _, payload, resume_config = read_bud_checkpoint(resume)
        if _resume_signature(resume_config) != _resume_signature(config):
            raise ValueError("Resume checkpoint configuration differs beyond the allowed total epoch extension")
        model.load_state_dict(payload["model_state_dict"])
        if payload.get("optimizer_state_dict") is None:
            raise ValueError("Resume checkpoint does not contain optimizer state")
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        start_epoch = int(payload.get("epoch", 0))
        completed_steps = int(payload.get("step", 0))
        stored_provenance = dict(payload.get("training_provenance", {}))
        history = [dict(item) for item in stored_provenance.get("history", [])]
        if history and int(history[-1].get("epoch", -1)) != start_epoch:
            raise ValueError("Resume checkpoint history does not end at its recorded epoch")
        if not history and start_epoch:
            history = [dict(payload.get("metrics", {}))]
            if int(history[-1].get("epoch", -1)) != start_epoch:
                raise ValueError("Resume checkpoint is missing durable epoch history")
        best_record = stored_provenance.get("best_record") or select_best_record(history)
        restore_rng_state(payload.get("rng_state"))
    pos_weight = compute_pos_weight(train_dataset)
    cumulative_seconds = _finite_or(
        history[-1].get("cumulative_trainer_seconds") if history else 0.0,
        sum(
            _finite_or(record.get("train_seconds"), 0.0)
            + _finite_or(record.get("validation_seconds"), 0.0)
            for record in history
        ),
    )
    if max_training_seconds is not None and cumulative_seconds >= max_training_seconds:
        stop_reason = "max_training_hours"
    elif start_epoch >= config.training.epochs:
        stop_reason = "epoch_limit"
    else:
        stop_reason = "in_progress"
    summary = _training_summary(
        output, config, history, start_epoch, best_record, pos_weight,
        max_training_hours, stop_reason,
    )
    _write_run_artifacts(output, config, history, summary)
    if stop_reason != "in_progress":
        return summary

    for epoch in range(start_epoch, config.training.epochs):
        train_dataset.set_epoch(epoch)
        sampler = balanced_sampler(train_dataset)
        train_loader = DataLoader(
            train_dataset, batch_size=config.training.batch_size, sampler=sampler,
            num_workers=config.training.num_workers,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        train_started = _clock()
        epoch_losses = []
        for inputs, targets, valid in train_loader:
            values = train_one_step(
                model, inputs.to(device), targets.to(device), valid.to(device), optimizer, config, pos_weight
            )
            epoch_losses.append(values["total"])
        if device == "cuda":
            torch.cuda.synchronize()
        train_seconds = max(0.0, float(_clock() - train_started))

        if device == "cuda":
            torch.cuda.synchronize()
        validation_started = _clock()
        validation = validate_model(model, validation_dataset, config, device, pos_weight)
        if device == "cuda":
            torch.cuda.synchronize()
        validation_seconds = max(0.0, float(_clock() - validation_started))
        epoch_trainer_seconds = train_seconds + validation_seconds
        cumulative_seconds += epoch_trainer_seconds
        prior_epoch_durations = [
            _finite_or(item.get("epoch_trainer_seconds"), 0.0)
            for item in history
        ]
        projected_next_epoch_seconds = max(prior_epoch_durations + [epoch_trainer_seconds])
        budget_remaining_seconds = (
            None if max_training_seconds is None else max_training_seconds - cumulative_seconds
        )
        if max_training_seconds is not None and (
            cumulative_seconds >= max_training_seconds
            or budget_remaining_seconds <= projected_next_epoch_seconds
        ):
            epoch_stop_reason = "max_training_hours"
        elif epoch + 1 >= config.training.epochs:
            epoch_stop_reason = "epoch_limit"
        else:
            epoch_stop_reason = None
        record = {
            "epoch": epoch + 1,
            "training_loss": float(np.mean(epoch_losses)) if epoch_losses else None,
            **validation,
            "train_seconds": train_seconds,
            "validation_seconds": validation_seconds,
            "epoch_trainer_seconds": epoch_trainer_seconds,
            "cumulative_trainer_seconds": cumulative_seconds,
            "budget_remaining_seconds": budget_remaining_seconds,
            "stop_reason": epoch_stop_reason,
        }
        history.append(record)
        improved = is_better_checkpoint(record, best_record)
        if improved:
            best_record = dict(record)
        completed_steps += len(train_loader)
        provenance = {
            **dict(training_provenance or {}),
            "config_sha256": config.sha256,
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "pos_weight": pos_weight,
            "best_metric": None if best_record is None else best_record.get(config.training.checkpoint_metric),
            "best_record": None if best_record is None else dict(best_record),
            "cumulative_trainer_seconds": cumulative_seconds,
            "max_training_hours": max_training_hours,
            "history": [dict(item) for item in history],
        }
        save_bud_checkpoint(
            model, output / "last" / "model.pth", config, optimizer=optimizer,
            epoch=epoch + 1, step=completed_steps, metrics=record,
            training_provenance=provenance,
        )
        if improved:
            save_bud_checkpoint(
                model, output / "best" / "model.pth", config, optimizer=optimizer,
                epoch=epoch + 1, step=completed_steps, metrics=record,
                training_provenance=provenance,
            )
        else:
            refresh_bud_checkpoint_provenance(output / "best" / "model.pth", provenance)
        stop_reason = epoch_stop_reason or "in_progress"
        summary = _training_summary(
            output, config, history, start_epoch, best_record, pos_weight,
            max_training_hours, stop_reason,
        )
        _write_run_artifacts(output, config, history, summary)
        if epoch_stop_reason is not None:
            break
    return summary
