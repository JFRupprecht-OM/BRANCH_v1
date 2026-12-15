"""Deterministic, wall-clock-bounded training and calibration for Branch.Age."""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from branch.shared.paths import require_checkout
from .baselines import evaluate_training_marginal_baseline
from .checkpoints import read_age_checkpoint, save_age_checkpoint, sha256_file
from .config import AgeConfig
from .data import (
    MAX_CROP_RESAMPLE_ATTEMPTS,
    AgeCropDataset,
    AgePairRecord,
    validate_splits,
)
from .losses import (
    inverse_sqrt_class_weights,
    legacy_masked_mse,
    legacy_weighted_masked_mse,
    support_aware_age_loss,
)
from .metrics import age_category_mae, binary_metrics
from .models import build_model, validate_model_output

PathLike = Union[str, Path]
TRAINING_STATE_SCHEMA = "branch.age.training-state/v1"
SAMPLING_PROFILE = "stratified_50_25_25_v1"
AUGMENTATION_PROFILE = "dihedral8_uniform_spatial_only_v1"


def _git_revision() -> Dict[str, Any]:
    root = require_checkout("AGE training")

    def run(*arguments: str) -> Optional[str]:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=str(root),
            text=True,
            capture_output=True,
            check=False,
        )
        return completed.stdout.strip() if completed.returncode == 0 else None

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
    }


def implementation_fingerprint() -> Dict[str, Any]:
    """Hash the exact AGE implementation/config bytes used by a run."""

    root = require_checkout("AGE training")
    candidates = [root / "src" / "branch" / "__init__.py"]
    candidates.extend(sorted((root / "src" / "branch" / "age").glob("*.py")))
    candidates.extend(sorted((root / "config" / "age").glob("*.json")))
    files: Dict[str, str] = {}
    aggregate = hashlib.sha256()
    for path in candidates:
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        files[relative] = digest
        aggregate.update(relative.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(digest.encode("ascii"))
        aggregate.update(b"\n")
    if not files:
        raise RuntimeError("No Branch.Age implementation files were found to fingerprint")
    return {
        "schema_version": "branch.age.implementation-fingerprint/v1",
        "sha256": aggregate.hexdigest(),
        "files": files,
    }


def _peak_process_memory_bytes() -> Optional[int]:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("page_fault_count", wintypes.DWORD),
                    ("peak_working_set_size", ctypes.c_size_t),
                    ("working_set_size", ctypes.c_size_t),
                    ("quota_peak_paged_pool_usage", ctypes.c_size_t),
                    ("quota_paged_pool_usage", ctypes.c_size_t),
                    ("quota_peak_nonpaged_pool_usage", ctypes.c_size_t),
                    ("quota_nonpaged_pool_usage", ctypes.c_size_t),
                    ("pagefile_usage", ctypes.c_size_t),
                    ("peak_pagefile_usage", ctypes.c_size_t),
                ]

            counters = ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            ):
                return int(counters.peak_working_set_size)
        except (AttributeError, OSError):
            return None
    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak if platform.system() == "Darwin" else peak * 1024
    except (ImportError, OSError, ValueError):
        return None

def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(deterministic)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(dict(payload), stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _optimizer(model: torch.nn.Module, config: AgeConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )


def _capture_rng() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _save_training_state(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: AgeConfig,
    *,
    step: int,
    epoch: int,
    best_metric: Optional[float],
    history: Sequence[Mapping[str, Any]],
    elapsed_seconds: float,
    batch_in_epoch: int,
    dataset_manifest_sha256: Optional[str],
    split_manifest_sha256: Optional[str],
    implementation_sha256: str,
) -> Path:
    payload = {
        "schema_version": TRAINING_STATE_SCHEMA,
        "config_sha256": config.sha256,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": int(step),
        "epoch": int(epoch),
        "best_metric": best_metric,
        "history": [dict(item) for item in history],
        "elapsed_seconds": float(elapsed_seconds),
        "batch_in_epoch": int(batch_in_epoch),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "implementation_sha256": implementation_sha256,
        "rng_state": _capture_rng(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, str(temporary))
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _load_training_state(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    config: AgeConfig,
    dataset_manifest_sha256: Optional[str],
    split_manifest_sha256: Optional[str],
    implementation_sha256: str,
) -> Dict[str, Any]:
    # Training-state files are trusted local run outputs and are never accepted
    # as inference checkpoints. They intentionally contain Python/NumPy RNG state.
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or payload.get("schema_version") != TRAINING_STATE_SCHEMA:
        raise ValueError(f"Training state must use {TRAINING_STATE_SCHEMA}")
    if payload.get("config_sha256") != config.sha256:
        raise ValueError("Training-state configuration hash does not match")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    expected_manifests = {
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "split_manifest_sha256": split_manifest_sha256,
        "implementation_sha256": implementation_sha256,
    }
    for name, expected in expected_manifests.items():
        if payload.get(name) != expected:
            raise ValueError(f"Training-state {name} does not match the requested run inputs")
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    _restore_rng(payload["rng_state"])
    return dict(payload)


def _loader(dataset: AgeCropDataset, config: AgeConfig) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(config.training.seed)
    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.training.num_workers > 0,
        generator=generator,
    )


def _training_statistics(
    summary: Optional[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    if not summary:
        return None
    split_statistics = summary.get("split_statistics")
    if isinstance(split_statistics, Mapping) and isinstance(split_statistics.get("train"), Mapping):
        return split_statistics["train"]
    return summary


def _class_weights(summary: Optional[Mapping[str, Any]], device: str) -> Optional[torch.Tensor]:
    if not summary:
        return None
    training_summary = _training_statistics(summary)
    counts = training_summary.get("target_bin_counts_0_to_64")
    if not isinstance(counts, Sequence) or len(counts) != 65:
        return None
    # Provisional legacy_index_v1 maps bins 1..64 to classes 0..63.
    return inverse_sqrt_class_weights(torch.tensor(counts[1:65], dtype=torch.float32)).to(device)


def _support_pos_weight(summary: Optional[Mapping[str, Any]]) -> float:
    if not summary:
        return 1.0
    training_summary = _training_statistics(summary)
    ring = training_summary.get("ring", {})
    positive = float(ring.get("observed_support", 0))
    negative = float(ring.get("known_background", 0))
    if positive <= 0:
        return 1.0
    return float(min(20.0, max(1.0, negative / positive)))


def _move(batch: Mapping[str, Any], device: str) -> Dict[str, Any]:
    result = dict(batch)
    for name in (
        "input",
        "stored_scalar",
        "age_class",
        "support_target",
        "support_supervision",
        "age_validity",
        "censored_mask",
        "unknown_mask",
    ):
        result[name] = batch[name].to(device, non_blocking=device == "cuda")
    return result


def _loss_for_batch(
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    config: AgeConfig,
    class_weights: Optional[torch.Tensor],
    pos_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    output = validate_model_output(
        model(batch["input"]),
        config.model,
        batch["input"].shape[0],
        batch["input"].shape[-2],
        batch["input"].shape[-1],
    )
    if config.model.head_kind == "scalar":
        if config.training.profile == "exact_legacy_scalar":
            loss = legacy_masked_mse(output["scalar"], batch["stored_scalar"])
        else:
            loss = legacy_weighted_masked_mse(output["scalar"], batch["stored_scalar"])
        return loss, {"total": float(loss.detach().cpu())}
    losses = support_aware_age_loss(
        output["support_logits"],
        output["age_logits"],
        batch["support_target"],
        batch["support_supervision"],
        batch["age_class"],
        batch["age_validity"],
        batch["censored_mask"],
        pos_weight=pos_weight,
        class_weights=class_weights,
        support_bce_weight=config.training.support_bce_weight,
        support_dice_weight=config.training.support_dice_weight,
        age_cross_entropy_weight=config.training.age_cross_entropy_weight,
        expected_age_weight=config.training.expected_age_weight,
    )
    return losses["total"], {name: float(value.detach().cpu()) for name, value in losses.items()}


def validate_age_model(
    model: torch.nn.Module,
    dataset: AgeCropDataset,
    config: AgeConfig,
    device: str,
    training_counts: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    model.eval()
    truth_parts: List[np.ndarray] = []
    prediction_parts: List[np.ndarray] = []
    support_truth: List[np.ndarray] = []
    support_prediction: List[np.ndarray] = []
    support_validity: List[np.ndarray] = []
    by_group_truth: Dict[str, List[np.ndarray]] = {}
    by_group_prediction: Dict[str, List[np.ndarray]] = {}
    loader = _loader(dataset, config)
    with torch.inference_mode():
        for raw in loader:
            batch = _move(raw, device)
            output = validate_model_output(
                model(batch["input"]),
                config.model,
                batch["input"].shape[0],
                batch["input"].shape[-2],
                batch["input"].shape[-1],
            )
            valid = batch["age_validity"].bool()
            truth = batch["age_class"].to(dtype=torch.float32) + 1.0
            if config.model.head_kind == "scalar":
                prediction = torch.clamp(output["scalar"][:, 0] * 64.0, 0.0, 64.0)
            else:
                probability = torch.softmax(output["age_logits"], dim=1)
                classes = torch.arange(
                    64, device=device, dtype=probability.dtype
                )[None, :, None, None]
                prediction = (probability * classes).sum(dim=1) + 1.0
                support_truth.append(
                    batch["support_target"].detach().cpu().numpy().astype(bool)
                )
                support_prediction.append(
                    (torch.sigmoid(output["support_logits"][:, 0]) >= 0.5)
                    .detach()
                    .cpu()
                    .numpy()
                )
                support_validity.append(
                    batch["support_supervision"].detach().cpu().numpy().astype(bool)
                )
            truth_np = truth[valid].detach().cpu().numpy()
            prediction_np = prediction[valid].detach().cpu().numpy()
            truth_parts.append(truth_np)
            prediction_parts.append(prediction_np)
            groups = list(raw["split_group"])
            for batch_index, group in enumerate(groups):
                selected = valid[batch_index]
                by_group_truth.setdefault(group, []).append(
                    truth[batch_index][selected].detach().cpu().numpy()
                )
                by_group_prediction.setdefault(group, []).append(
                    prediction[batch_index][selected].detach().cpu().numpy()
                )
    if not truth_parts or not any(value.size for value in truth_parts):
        raise ValueError("AGE validation contains no observed positive target pixels")
    truth_all = np.concatenate(truth_parts)
    prediction_all = np.concatenate(prediction_parts)
    score = age_category_mae(truth_all, prediction_all)
    per_group = {
        group: age_category_mae(
            np.concatenate(by_group_truth[group]),
            np.concatenate(by_group_prediction[group]),
        )
        for group in sorted(by_group_truth)
        if sum(value.size for value in by_group_truth[group])
    }
    support = None
    if support_truth:
        support = binary_metrics(
            np.concatenate(support_truth),
            np.concatenate(support_prediction),
            np.concatenate(support_validity),
        )
    marginal = None
    if training_counts is not None:
        marginal = evaluate_training_marginal_baseline(
            training_counts,
            truth_all,
            np.ones(truth_all.shape, dtype=bool),
            first_category=1.0,
        )
    model.train()
    return {
        "age_category_mae": score,
        "scorable_pixels": int(truth_all.size),
        "per_group_age_category_mae": per_group,
        "support": support,
        "training_marginal_baseline": marginal,
    }

def fit_validation_calibration(
    model: torch.nn.Module,
    dataset: AgeCropDataset,
    config: AgeConfig,
    device: str,
) -> Dict[str, Any]:
    if config.model.head_kind == "scalar":
        return {
            "support_temperature": 1.0,
            "age_temperature": 1.0,
            "support_threshold": 0.0,
            "scope": "not_applicable_scalar_legacy",
        }
    candidates = (0.5, 0.75, 1.0, 1.5, 2.0)
    age_nll = {value: 0.0 for value in candidates}
    support_nll = {value: 0.0 for value in candidates}
    age_count = 0
    support_count = 0
    threshold_counts = {round(step / 20, 2): [0, 0, 0] for step in range(1, 20)}
    model.eval()
    with torch.inference_mode():
        for raw in _loader(dataset, config):
            batch = _move(raw, device)
            output = validate_model_output(
                model(batch["input"]), config.model, batch["input"].shape[0],
                batch["input"].shape[-2], batch["input"].shape[-1]
            )
            age_valid = batch["age_validity"].bool()
            support_valid = batch["support_supervision"].bool()
            age_count += int(age_valid.sum())
            support_count += int(support_valid.sum())
            for temperature in candidates:
                age_loss = torch.nn.functional.cross_entropy(
                    output["age_logits"] / temperature, batch["age_class"].long(), reduction="none"
                )
                age_nll[temperature] += float(age_loss[age_valid].sum().cpu())
                support_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    output["support_logits"][:, 0] / temperature,
                    batch["support_target"].float(),
                    reduction="none",
                )
                support_nll[temperature] += float(support_loss[support_valid].sum().cpu())
            probability = torch.sigmoid(output["support_logits"][:, 0])
            truth = batch["support_target"].bool()
            for threshold, counts in threshold_counts.items():
                predicted = probability >= threshold
                counts[0] += int((support_valid & truth & predicted).sum())
                counts[1] += int((support_valid & ~truth & predicted).sum())
                counts[2] += int((support_valid & truth & ~predicted).sum())
    if age_count == 0 or support_count == 0:
        raise ValueError("Calibration requires age and support validation pixels")
    age_temperature = min(candidates, key=lambda value: (age_nll[value] / age_count, value))
    support_temperature = min(candidates, key=lambda value: (support_nll[value] / support_count, value))
    def threshold_rank(item: tuple[float, List[int]]) -> tuple[float, float, float]:
        threshold, (tp, fp, fn) = item
        f1 = 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
        return f1, -abs(threshold - 0.5), -threshold
    support_threshold, counts = max(threshold_counts.items(), key=threshold_rank)
    model.train()
    return {
        "support_temperature": float(support_temperature),
        "age_temperature": float(age_temperature),
        "support_threshold": float(support_threshold),
        "scope": "synthetic_internal_validation_only",
        "provisional": bool(config.training.provisional),
        "age_nll_grid": {str(key): value / age_count for key, value in age_nll.items()},
        "support_nll_grid": {str(key): value / support_count for key, value in support_nll.items()},
        "threshold_counts": {str(key): {"tp": value[0], "fp": value[1], "fn": value[2]} for key, value in threshold_counts.items()},
    }


def train_age_model(
    *,
    dataset_root: PathLike,
    records: Sequence[AgePairRecord],
    splits: Mapping[str, Sequence[str]],
    config: AgeConfig,
    output_directory: PathLike,
    device: str = "cuda",
    dataset_summary: Optional[Mapping[str, Any]] = None,
    dataset_manifest_sha256: Optional[str] = None,
    split_manifest_sha256: Optional[str] = None,
    resume: bool = False,
    max_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    if device not in ("cpu", "cuda"):
        raise ValueError("AGE training device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA training was requested but is unavailable")
    validate_splits(records, splits)
    root = Path(dataset_root).expanduser().resolve()
    output = Path(output_directory).expanduser().resolve()
    state_path = output / "training_state.pth"
    summary_path = output / "run_summary.json"
    if output.exists() and not resume:
        entries = list(output.iterdir())
        unexpected = [entry for entry in entries if entry.name != "inputs"]
        input_entries = list((output / "inputs").iterdir()) if (output / "inputs").is_dir() else []
        allowed_inputs = {"dataset_manifest.json", "splits.json"}
        unexpected.extend(entry for entry in input_entries if entry.name not in allowed_inputs)
        if unexpected:
            raise ValueError(
                f"AGE training output already exists; use resume explicitly: {output}"
            )
    output.mkdir(parents=True, exist_ok=True)
    implementation = implementation_fingerprint()
    seed_everything(config.training.seed)
    model = build_model(config.model).to(device)
    optimizer = _optimizer(model, config)
    train_dataset = AgeCropDataset(
        root, records, splits["train"], config, training=True,
        samples_per_epoch=max(256, len(splits["train"]) * 4),
    )
    validation_dataset = AgeCropDataset(
        root,
        records,
        splits["validation"],
        config,
        training=False,
        exhaustive_validation=True,
    )
    train_loader = _loader(train_dataset, config)
    class_weights = _class_weights(dataset_summary, device)
    pos_weight = _support_pos_weight(dataset_summary)
    summary_source = dict(_training_statistics(dataset_summary) or {})
    training_counts = summary_source.get("target_bin_counts_0_to_64", [])[1:65] or None
    ring_statistics = dict(summary_source.get("ring", {}))
    ring_statistics.pop("per_image", None)
    supervision_statistics = {
        "record_count": summary_source.get("record_count"),
        "positive_fraction": summary_source.get("positive_fraction"),
        "target_bin_counts_0_to_64": summary_source.get("target_bin_counts_0_to_64"),
        "ring": ring_statistics,
        "provisional": config.training.provisional,
        "support_rule": config.training.support_rule,
    }
    step = 0
    epoch = 0
    best_metric: Optional[float] = None
    history: List[Mapping[str, Any]] = []
    elapsed_before = 0.0
    batch_in_epoch = 0
    if resume:
        if not state_path.is_file():
            raise ValueError(f"AGE resume state was not found: {state_path}")
        state = _load_training_state(
            state_path,
            model,
            optimizer,
            config,
            dataset_manifest_sha256,
            split_manifest_sha256,
            implementation["sha256"],
        )
        step = int(state["step"])
        epoch = int(state["epoch"])
        best_metric = state.get("best_metric")
        history = list(state.get("history", []))
        elapsed_before = float(state.get("elapsed_seconds", 0.0))
        batch_in_epoch = int(state.get("batch_in_epoch", 0))
    duration_limit = float(config.training.max_seconds if max_seconds is None else max_seconds)
    if duration_limit <= elapsed_before:
        raise ValueError("AGE training time budget is already exhausted")
    started = time.monotonic()
    remaining_budget = duration_limit - elapsed_before
    finalization_reserve = min(300.0, max(0.5, duration_limit * 0.1), remaining_budget * 0.5)
    training_deadline = duration_limit - finalization_reserve
    started_utc = datetime.now(timezone.utc).isoformat()
    runtime_provenance = {
        "started_utc": started_utc,
        "device": device,
        "run_directory": str(output),
        "profile": config.training.profile,
        "sampling_profile": SAMPLING_PROFILE,
        "augmentation_profile": AUGMENTATION_PROFILE,
        "max_crop_resample_attempts": MAX_CROP_RESAMPLE_ATTEMPTS,
        "validation_coverage_profile": config.training.validation_coverage_profile,
        "validation_tiles": len(validation_dataset),
        "validation_records": len(validation_dataset.records),
        "deterministic_algorithms": True,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cuda_runtime": None if torch.version.cuda is None else str(torch.version.cuda),
        "cudnn": torch.backends.cudnn.version(),
        "repository": _git_revision(),
        "implementation": implementation,
    }
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    skipped_empty = 0
    stop_reason = "max_steps"
    while step < config.training.max_steps:
        train_dataset.set_epoch(epoch)
        for batch_index, raw in enumerate(train_loader):
            if batch_index < batch_in_epoch:
                continue
            elapsed = elapsed_before + (time.monotonic() - started)
            if elapsed >= training_deadline:
                stop_reason = "max_seconds"
                break
            batch = _move(raw, device)
            batch_in_epoch = batch_index + 1
            if config.model.head_kind == "scalar" and not torch.any(batch["stored_scalar"] > 0):
                skipped_empty += 1
                if skipped_empty > 100:
                    raise ValueError("Exact legacy scalar training could not draw a positive crop after 100 retries")
                continue
            skipped_empty = 0
            optimizer.zero_grad(set_to_none=True)
            loss, components = _loss_for_batch(
                model, batch, config, class_weights, pos_weight
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"AGE training loss became non-finite at step {step}; profile={config.training.profile}"
                )
            loss.backward()
            if config.training.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_norm)
            optimizer.step()
            step += 1
            if step % config.training.validation_interval_steps == 0 or step == 1:
                validation = validate_age_model(model, validation_dataset, config, device, training_counts)
                metric = validation["age_category_mae"]
                record = {
                    "step": step,
                    "epoch": epoch,
                    "elapsed_seconds": elapsed_before + (time.monotonic() - started),
                    "loss": components,
                    "validation": validation,
                }
                history.append(record)
                improved = metric is not None and (best_metric is None or metric < best_metric)
                if improved:
                    best_metric = float(metric)
                    save_age_checkpoint(
                        model,
                        output / "best" / "model.pth",
                        config,
                        step=step,
                        epoch=epoch,
                        metrics=validation,
                        training_provenance={
                            **runtime_provenance,
                            "peak_process_memory_bytes": _peak_process_memory_bytes(),
                        },
                        supervision_statistics=supervision_statistics,
                        dataset_manifest_sha256=dataset_manifest_sha256,
                        split_manifest_sha256=split_manifest_sha256,
                        wall_time_seconds=record["elapsed_seconds"],
                        peak_memory_bytes=(
                            torch.cuda.max_memory_allocated()
                            if device == "cuda"
                            else _peak_process_memory_bytes()
                        ),
                    )
                non_improving = 0
                for prior in reversed(history):
                    if prior["validation"]["age_category_mae"] <= best_metric:
                        break
                    non_improving += 1
                if non_improving >= config.training.early_stopping_patience:
                    stop_reason = "early_stopping"
                    break
                _save_training_state(
                    state_path,
                    model,
                    optimizer,
                    config,
                    step=step,
                    epoch=epoch,
                    best_metric=best_metric,
                    history=history,
                    elapsed_seconds=record["elapsed_seconds"],
                    batch_in_epoch=batch_in_epoch,
                    dataset_manifest_sha256=dataset_manifest_sha256,
                    split_manifest_sha256=split_manifest_sha256,
                    implementation_sha256=implementation["sha256"],
                )
            if step >= config.training.max_steps:
                break
        if stop_reason in ("max_seconds", "early_stopping") or step >= config.training.max_steps:
            break
        epoch += 1
        batch_in_epoch = 0
    training_elapsed = elapsed_before + (time.monotonic() - started)
    final_validation = validate_age_model(model, validation_dataset, config, device, training_counts)
    post_validation_elapsed = elapsed_before + (time.monotonic() - started)
    save_age_checkpoint(
        model,
        output / "last" / "model.pth",
        config,
        step=step,
        epoch=epoch,
        metrics=final_validation,
        training_provenance={
            **runtime_provenance,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "stop_reason": stop_reason,
            "peak_process_memory_bytes": _peak_process_memory_bytes(),
        },
        supervision_statistics=supervision_statistics,
        dataset_manifest_sha256=dataset_manifest_sha256,
        split_manifest_sha256=split_manifest_sha256,
        wall_time_seconds=post_validation_elapsed,
        peak_memory_bytes=(
            torch.cuda.max_memory_allocated()
            if device == "cuda"
            else _peak_process_memory_bytes()
        ),
    )
    _save_training_state(
        state_path,
        model,
        optimizer,
        config,
        step=step,
        epoch=epoch,
        best_metric=best_metric,
        history=history,
        elapsed_seconds=post_validation_elapsed,
        batch_in_epoch=batch_in_epoch,
        dataset_manifest_sha256=dataset_manifest_sha256,
        split_manifest_sha256=split_manifest_sha256,
        implementation_sha256=implementation["sha256"],
    )
    best_path = output / "best" / "model.pth"
    if not best_path.is_file():
        raise RuntimeError("AGE training produced no validation-selected best checkpoint")
    _, best_payload, _ = read_age_checkpoint(best_path)
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    calibration = fit_validation_calibration(model, validation_dataset, config, device)
    elapsed = elapsed_before + (time.monotonic() - started)
    best_metrics = dict(best_payload.get("metrics", {}))
    save_age_checkpoint(
        model,
        best_path,
        config,
        step=int(best_payload.get("step", step)),
        epoch=int(best_payload.get("epoch", epoch)),
        metrics=best_metrics,
        calibration=calibration,
        training_provenance={
            **dict(best_payload.get("training_provenance", {})),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "stop_reason": stop_reason,
            "calibration_scope": "synthetic_internal_validation_only",
            "peak_process_memory_bytes": _peak_process_memory_bytes(),
        },
        supervision_statistics=supervision_statistics,
        dataset_manifest_sha256=dataset_manifest_sha256,
        split_manifest_sha256=split_manifest_sha256,
        wall_time_seconds=elapsed,
        peak_memory_bytes=(
            torch.cuda.max_memory_allocated()
            if device == "cuda"
            else _peak_process_memory_bytes()
        ),
    )
    elapsed = elapsed_before + (time.monotonic() - started)
    budget_overrun_seconds = max(0.0, elapsed - duration_limit)
    summary = {
        "schema_version": "branch.age.training-run/v1",
        "status": "complete" if budget_overrun_seconds == 0 else "incomplete_budget_overrun",
        "run_directory": str(output),
        "model_family": config.model.architecture,
        "seed": config.training.seed,
        "profile": config.training.profile,
        "target_base": config.training.target_base,
        "age_target_profile": config.training.age_target_profile,
        "support_rule": config.training.support_rule,
        "provisional": config.training.provisional,
        "promoted": config.training.promoted,
        "selection_scope": config.training.selection_scope,
        "source_independence_verified": config.training.source_independence_verified,
        "step": step,
        "epoch": epoch,
        "crops_seen": step * config.training.batch_size,
        "elapsed_seconds": elapsed,
        "budget_seconds": duration_limit,
        "training_deadline_seconds": training_deadline,
        "finalization_reserve_seconds": finalization_reserve,
        "training_elapsed_seconds": training_elapsed,
        "finalization_elapsed_seconds": elapsed - training_elapsed,
        "budget_overrun_seconds": budget_overrun_seconds,
        "stop_reason": stop_reason,
        "best_age_category_mae": best_metric,
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": sha256_file(best_path),
        "last_checkpoint": str(output / "last" / "model.pth"),
        "calibration": calibration,
        "best_validation": best_metrics,
        "validation_history": history,
        "final_validation": final_validation,
        "peak_memory_bytes": (
            torch.cuda.max_memory_allocated()
            if device == "cuda"
            else _peak_process_memory_bytes()
        ),
        "peak_process_memory_bytes": _peak_process_memory_bytes(),
        "peak_gpu_memory_bytes": (
            torch.cuda.max_memory_allocated() if device == "cuda" else None
        ),
        "sampling_profile": SAMPLING_PROFILE,
        "augmentation_profile": AUGMENTATION_PROFILE,
        "validation_coverage_profile": config.training.validation_coverage_profile,
        "validation_tiles": len(validation_dataset),
        "validation_records": len(validation_dataset.records),
        "implementation": implementation,
        "runtime": {
            "device": device,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": None if torch.version.cuda is None else str(torch.version.cuda),
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        },
    }
    _atomic_json(summary_path, summary)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return summary
