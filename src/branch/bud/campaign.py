"""Reproducible orchestration for the provisional seven-GPU-hour BUD campaign."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import statistics
import subprocess
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import tifffile
import torch

from branch.shared.paths import require_checkout, resolve_dataset, resolve_output
from .checkpoints import load_bud_checkpoint, read_bud_checkpoint
from .config import BudConfig, load_config
from .contracts import SequenceMetadata
from .data import (
    BudDataset,
    BudSequenceRecord,
    inspect_manifest,
    legacy_training_records,
    validate_splits,
    write_manifest,
)
from .inference import detect_buds, predict_logits_tiled
from .io import load_tiff_sequence, sha256_file, write_result
from .legacy import evaluate_legacy_dataset
from .metrics import component_event_metrics, prepare_component_truth
from .models import build_model
from .training import is_better_checkpoint, train


VALIDATION_GROUPS = (
    "23.11.24 221NG overnight 30s Roper_movie-2",
    "23.12.07 221NG overnight 30s-cut_1",
    "23.12.07 221NG overnight 30s-cut_2",
    "e4",
    "claire_21.04.20 vpda",
    "MAX_23-10-06-ppkIII_ddaC_A3_6h_2min",
    "MAX_23-10-19-ppkIII_ddaC_A6_1m_8h",
    "MAX_movieddaE_overnight_2min",
)
SWEEP_LEARNING_RATES = (5e-5, 1e-4, 2e-4)
FINAL_SEEDS = (20260723, 20260724, 20260725)
TOTAL_TRAINER_SECONDS = 7 * 60 * 60
SWEEP_SECONDS = 15 * 60
FINAL_RUN_SECONDS = 130 * 60


def _atomic_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    return _atomic_text(path, json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def provisional_splits(records: Sequence[BudSequenceRecord]) -> Dict[str, Any]:
    groups = {record.split_group for record in records}
    missing = set(VALIDATION_GROUPS) - groups
    if missing:
        raise ValueError(f"Provisional validation groups are missing: {', '.join(sorted(missing))}")
    core = {
        "schema_version": "branch.bud.splits/v1",
        "train": sorted(groups - set(VALIDATION_GROUPS)),
        "validation": list(VALIDATION_GROUPS),
        "test": [],
    }
    validate_splits(records, {name: core[name] for name in ("train", "validation", "test")})
    return {**core, "split_sha256": _canonical_sha256(core)}


def campaign_inventory(records: Sequence[BudSequenceRecord], splits: Mapping[str, Sequence[str]]) -> Dict[str, Any]:
    usable = [record for record in records if "time_reversed" not in record.flags]
    split_counts = {}
    split_groups = {}
    for split in ("train", "validation", "test"):
        groups = set(splits.get(split, ()))
        split_groups[split] = len(groups)
        split_counts[split] = sum(record.split_group in groups for record in usable)
    return {
        "record_count": len(records),
        "quarantined_count": len(records) - len(usable),
        "usable_record_count": len(usable),
        "group_count": len({record.split_group for record in usable}),
        "split_group_counts": split_groups,
        "split_record_counts": split_counts,
    }


def validate_expected_inventory(inventory: Mapping[str, Any]) -> None:
    expected = {
        "record_count": 198,
        "quarantined_count": 13,
        "usable_record_count": 185,
        "group_count": 40,
        "split_group_counts": {"train": 32, "validation": 8, "test": 0},
        "split_record_counts": {"train": 147, "validation": 38, "test": 0},
    }
    if dict(inventory) != expected:
        raise ValueError(f"BUD campaign inventory differs from the reviewed plan: {inventory!r}")


def _validate_campaign_config(config: BudConfig) -> None:
    expected = {
        "depth": 4,
        "base_channels": 32,
        "crop_size": 256,
        "training_batch_size": 8,
        "validation_batch_size": 16,
        "num_workers": 0,
        "weight_decay": 1e-4,
        "bce_weight": 0.5,
        "dice_weight": 0.5,
        "gradient_clip_norm": 1.0,
        "positive_fraction": 2 / 3,
        "random_negative_fraction": 1 / 3,
        "hard_negative_fraction": 0.0,
        "probability_threshold": 0.5,
        "epochs": 5000,
    }
    actual = {
        "depth": config.model.depth,
        "base_channels": config.model.base_channels,
        "crop_size": config.training.crop_size,
        "training_batch_size": config.training.batch_size,
        "validation_batch_size": config.tiling.batch_size,
        "num_workers": config.training.num_workers,
        "weight_decay": config.training.weight_decay,
        "bce_weight": config.training.bce_weight,
        "dice_weight": config.training.dice_weight,
        "gradient_clip_norm": config.training.gradient_clip_norm,
        "positive_fraction": config.training.positive_fraction,
        "random_negative_fraction": config.training.random_negative_fraction,
        "hard_negative_fraction": config.training.hard_negative_fraction,
        "probability_threshold": config.postprocessing.probability_threshold,
        "epochs": config.training.epochs,
    }
    for name, expected_value in expected.items():
        actual_value = actual[name]
        if isinstance(expected_value, float):
            matches = math.isclose(float(actual_value), expected_value, rel_tol=0, abs_tol=1e-12)
        else:
            matches = actual_value == expected_value
        if not matches:
            raise ValueError(f"Campaign config {name}={actual_value!r}; expected {expected_value!r}")


def _configured(base: BudConfig, learning_rate: float, seed: int) -> BudConfig:
    result = BudConfig.from_dict(base.to_dict())
    result.training.learning_rate = float(learning_rate)
    result.training.seed = int(seed)
    result.training.__post_init__()
    return result


def prepare_campaign_inputs(
    training_root: Path,
    experiment: Path,
    config_path: Path,
) -> Tuple[Sequence[BudSequenceRecord], Dict[str, Any], BudConfig, Dict[str, Any]]:
    records, legacy_inventory = legacy_training_records(training_root)
    splits = provisional_splits(records)
    inventory = campaign_inventory(records, splits)
    validate_expected_inventory(inventory)
    manifest_inventory = inspect_manifest(training_root, records, verify_hashes=True)
    if not manifest_inventory.is_valid:
        raise ValueError("Campaign manifest hash preflight failed: " + "; ".join(manifest_inventory.errors))
    validation_groups = set(splits["validation"])
    validation_records = [
        record for record in records
        if "time_reversed" not in record.flags and record.split_group in validation_groups
    ]
    positive = 0
    for record in validation_records:
        mask = tifffile.imread(str(training_root / record.annotation_path))
        positive += int(bool(np.any(mask)))
    composition = {"positive": positive, "empty": len(validation_records) - positive}
    if composition != {"positive": 34, "empty": 4}:
        raise ValueError(f"Validation composition differs from the reviewed plan: {composition!r}")
    base_config = load_config(config_path)
    _validate_campaign_config(base_config)
    inputs = experiment / "inputs"
    manifest_path = write_manifest(inputs / "manifest.jsonl", records)
    splits_path = _write_json(inputs / "splits.json", splits)
    config_copy = _write_json(inputs / "base_config.json", base_config.to_dict())
    report = {
        "schema_version": "branch.bud.campaign-preflight/v1",
        "provisional": True,
        "claim_limitations": [
            "Filename-derived groups do not establish specimen independence",
            "The historical 26 movies are diagnostic only and overlap source acquisitions",
            "Outputs are exploratory and must not be promoted to data/models",
        ],
        "inventory": inventory,
        "validation_composition": composition,
        "quarantined": list(legacy_inventory.quarantined),
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
        "splits": {"path": str(splits_path), "sha256": sha256_file(splits_path)},
        "config": {"path": str(config_copy), "sha256": sha256_file(config_copy)},
        "hash_verification": True,
        "is_valid": True,
    }
    _write_json(inputs / "preflight.json", report)
    return records, splits, base_config, report


def _command_output(arguments: Sequence[str], cwd: Path) -> Dict[str, Any]:
    try:
        completed = subprocess.run(
            list(arguments), cwd=str(cwd), capture_output=True, text=True,
            timeout=30, check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"command": list(arguments), "error": str(exc)}
    return {
        "command": list(arguments), "returncode": completed.returncode,
        "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip(),
    }


def capture_campaign_metadata(
    experiment: Path,
    training_root: Path,
    historical_root: Path,
    device: str,
) -> Dict[str, Any]:
    repo = require_checkout("The BUD campaign")
    source_paths = sorted((repo / "src" / "branch" / "bud").glob("*.py"))
    source_paths.append(repo / "config" / "bud" / "exploratory_7gpu_hours_v1.json")
    source_hashes = {
        path.relative_to(repo).as_posix(): sha256_file(path)
        for path in source_paths
    }
    gpu = {
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "requested_device": device,
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu.update({
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "compute_capability": [int(properties.major), int(properties.minor)],
        })
    payload = {
        "schema_version": "branch.bud.campaign-environment/v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "provisional": True,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {
            "numpy": np.__version__, "tifffile": tifffile.__version__, "torch": torch.__version__,
        },
        "gpu": gpu,
        "nvidia_smi": _command_output([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"
        ], repo),
        "git": {
            "head": _command_output(["git", "rev-parse", "HEAD"], repo),
            "branch": _command_output(["git", "branch", "--show-current"], repo),
            "status": _command_output(["git", "status", "--short", "--untracked-files=all"], repo),
        },
        "source_sha256": source_hashes,
        "source_set_sha256": _canonical_sha256(source_hashes),
        "paths": {
            "repository": str(repo), "training_dataset": str(training_root),
            "historical_dataset": str(historical_root), "experiment": str(experiment),
        },
    }
    _write_json(experiment / "metadata" / "environment.json", payload)
    return payload


def _datasets(
    training_root: Path,
    records: Sequence[BudSequenceRecord],
    splits: Mapping[str, Sequence[str]],
    config: BudConfig,
) -> Tuple[BudDataset, BudDataset]:
    train_groups = set(splits["train"])
    validation_groups = set(splits["validation"])
    train_records = [record for record in records if record.split_group in train_groups]
    validation_records = [record for record in records if record.split_group in validation_groups]
    return (
        BudDataset(training_root, train_records, config, training=True),
        BudDataset(training_root, validation_records, config, training=False),
    )


def _checkpoint_candidate(run_id: str, checkpoint: Path) -> Dict[str, Any]:
    target, payload, _ = read_bud_checkpoint(checkpoint)
    metrics = dict(payload.get("metrics", {}))
    required = ("event_f1", "event_recall", "event_fp", "loss", "epoch")
    for name in required:
        value = metrics.get(name)
        if value is None or not math.isfinite(float(value)):
            raise ValueError(f"Checkpoint {target} has non-finite or missing selection metric {name}")
    return {
        "run_id": run_id,
        "checkpoint": str(target),
        "checkpoint_sha256": sha256_file(target),
        **{name: metrics[name] for name in (
            "epoch", "event_tp", "event_fp", "event_fn", "event_precision",
            "event_recall", "event_f1", "loss",
        )},
    }


def select_checkpoint(candidates: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    selected = None
    for candidate in candidates:
        if is_better_checkpoint(candidate, selected):
            selected = dict(candidate)
    if selected is None:
        raise ValueError("Checkpoint selection requires at least one candidate")
    return selected


def _selection_report(candidates: Sequence[Mapping[str, Any]], selected: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "schema_version": "branch.bud.checkpoint-selection/v1",
        "objective": "balanced event F1",
        "comparator": [
            "higher event_f1", "higher event_recall", "fewer event_fp",
            "lower validation loss", "earlier epoch",
        ],
        "candidates": [dict(item) for item in candidates],
        "selected": dict(selected),
        "provisional": True,
    }


def _summarize_final_candidates(candidates: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    metrics = ("event_f1", "event_recall", "event_precision", "event_fp", "loss")
    aggregate = {}
    for name in metrics:
        values = [float(candidate[name]) for candidate in candidates]
        aggregate[name] = {
            "mean": statistics.fmean(values),
            "standard_deviation": statistics.stdev(values),
            "standard_deviation_kind": "sample",
        }
    return {"individual": [dict(item) for item in candidates], "aggregate": aggregate}


def _train_run(
    *,
    run_id: str,
    output: Path,
    training_root: Path,
    records: Sequence[BudSequenceRecord],
    splits: Mapping[str, Sequence[str]],
    config: BudConfig,
    device: str,
    max_training_seconds: float,
    provenance: Mapping[str, Any],
) -> Dict[str, Any]:
    if max_training_seconds <= 0:
        raise ValueError(f"Run {run_id} has no remaining scheduled trainer time")
    train_dataset, validation_dataset = _datasets(training_root, records, splits, config)
    last = output / "last" / "model.pth"
    resume = last if last.is_file() else None
    summary = train(
        build_model(config.model), train_dataset, validation_dataset, output, config,
        device=device,
        resume=resume,
        max_training_hours=max_training_seconds / 3600.0,
        training_provenance={
            **dict(provenance),
            "campaign_run_id": run_id,
            "provisional": True,
        },
    )
    for checkpoint_name in ("best", "last"):
        read_bud_checkpoint(output / checkpoint_name / "model.pth")
    if not math.isfinite(float(summary["cumulative_trainer_seconds"])):
        raise ValueError(f"Run {run_id} recorded non-finite trainer time")
    return summary


def _run_summary(run_directory: Path) -> Dict[str, Any]:
    path = run_directory / "training_summary.json"
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _recorded_total(run_directories: Sequence[Path]) -> float:
    return sum(float(_run_summary(path)["cumulative_trainer_seconds"]) for path in run_directories)


def _atomic_tiff(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp" + path.suffix)
    try:
        tifffile.imwrite(str(temporary), array, metadata={"axes": "TYX"})
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def collect_validation_probabilities(
    checkpoint: Path,
    validation_dataset: BudDataset,
    output: Path,
    device: str,
) -> List[Dict[str, Any]]:
    predictor = load_bud_checkpoint(checkpoint, device=device)
    temperature = float(predictor.checkpoint_metadata.get("calibration", {}).get("temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Checkpoint calibration temperature must be finite and positive")
    records = []
    for index in range(len(validation_dataset)):
        inputs, target, valid = validation_dataset[index]
        logits = predict_logits_tiled(
            predictor.model,
            inputs.detach().cpu().numpy()[None],
            predictor.config.tiling,
            device=device,
        )[0]
        probability = torch.sigmoid(torch.from_numpy(logits / temperature)).numpy().astype(np.float32)
        identity = validation_dataset.sample_identity(index)
        identity_key = hashlib.sha256(
            f"{identity['sequence_id']}:{identity['transition_index']}".encode("utf-8")
        ).hexdigest()[:12]
        directory = output / f"{index:03d}_{identity_key}"
        probability_path = _atomic_tiff(directory / "probability.tif", probability[None])
        manifest = {
            "schema_version": "branch.bud.validation-prediction/v1",
            **identity,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "probability": str(probability_path),
            "shape": [int(value) for value in probability.shape],
        }
        _write_json(directory / "prediction_manifest.json", manifest)
        records.append({
            **identity,
            "probability": probability,
            "target": target.detach().cpu().numpy()[0] > 0.5,
            "scorable": valid.detach().cpu().numpy()[0] > 0.5,
            "probability_path": str(probability_path),
        })
    return records


def _threshold_metrics(records: Sequence[Mapping[str, Any]], threshold: float, evaluation: Any) -> Dict[str, Any]:
    tp = fp = fn = 0
    per_sequence = []
    for record in records:
        probability = np.asarray(record["probability"], dtype=np.float32)
        target = np.asarray(record["target"], dtype=bool)
        scorable = np.asarray(record["scorable"], dtype=bool)
        metrics = component_event_metrics(
            (probability >= threshold) & scorable,
            target & scorable,
            evaluation.spatial_tolerance_px,
            connectivity=int(record.get("connectivity", 2)),
            prepared_truth=record.get("prepared_truth"),
        )
        tp += int(metrics["tp"])
        fp += int(metrics["fp"])
        fn += int(metrics["fn"])
        per_sequence.append({
            "sequence_id": record["sequence_id"],
            "transition_index": int(record["transition_index"]),
            "event_tp": int(metrics["tp"]), "event_fp": int(metrics["fp"]),
            "event_fn": int(metrics["fn"]), "event_precision": float(metrics["precision"]),
            "event_recall": float(metrics["recall"]), "event_f1": float(metrics["f1"]),
        })
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold), "min_area_px": 1,
        "event_tp": tp, "event_fp": fp, "event_fn": fn,
        "event_precision": precision, "event_recall": recall, "event_f1": f1,
        "per_sequence": per_sequence,
    }


def threshold_rank(record: Mapping[str, Any]) -> Tuple[float, float, float, float, float]:
    threshold = float(record["threshold"])
    return (
        float(record["event_f1"]), float(record["event_recall"]),
        -float(record["event_fp"]), -round(abs(threshold - 0.5), 12), -threshold,
    )


def sweep_validation_thresholds(
    records: Sequence[Mapping[str, Any]],
    config: BudConfig,
) -> Dict[str, Any]:
    prepared_records = []
    for record in records:
        target = np.asarray(record["target"], dtype=bool)
        scorable = np.asarray(record["scorable"], dtype=bool)
        prepared_records.append({
            **dict(record),
            "connectivity": config.postprocessing.connectivity,
            "prepared_truth": prepare_component_truth(
                target & scorable,
                config.evaluation.spatial_tolerance_px,
                config.postprocessing.connectivity,
            ),
        })
    candidates = [
        _threshold_metrics(prepared_records, step / 100.0, config.evaluation)
        for step in range(5, 100, 5)
    ]
    selected = max(candidates, key=threshold_rank)
    return {
        "schema_version": "branch.bud.threshold-selection/v1",
        "scope": "internal validation only",
        "selection_use": "operating point only; checkpoint weights are unchanged",
        "comparator": [
            "higher event_f1", "higher event_recall", "fewer event_fp",
            "closer to 0.5", "lower threshold",
        ],
        "candidates": candidates,
        "selected": selected,
        "provisional": True,
    }


def generate_historical_predictions(
    checkpoint: Path,
    historical_root: Path,
    output: Path,
    operating_config: BudConfig,
    device: str,
) -> Dict[str, Any]:
    predictor = load_bud_checkpoint(checkpoint, device=device)
    written = []
    for mask_path in sorted(historical_root.rglob("mask_middle_frame.tif")):
        movie_directory = mask_path.parent
        movie_path = movie_directory / "movie.tif"
        if not movie_path.is_file():
            raise ValueError(f"Historical raw movie was not found: {movie_path}")
        relative = movie_directory.relative_to(historical_root)
        destination = output / relative
        frames, _ = load_tiff_sequence(movie_path, axes="TYX")
        metadata = SequenceMetadata(
            sequence_id=relative.as_posix(),
            frame_indices=list(range(frames.shape[0])),
            source_uri=str(movie_path),
            input_sha256=sha256_file(movie_path),
            specimen_id=f"historical-diagnostic:{relative.as_posix()}",
            acquisition_id=f"historical-diagnostic:{relative.as_posix()}",
            split_group="diagnostic-only",
            extras={"selection_use": "none", "historical_diagnostic": True},
        )
        result = detect_buds(
            frames, predictor=predictor, metadata=metadata, config=operating_config
        )
        write_result(destination, result, overwrite=False)
        written.append({
            "movie": relative.as_posix(),
            "input": str(movie_path),
            "input_sha256": metadata.input_sha256,
            "output": str(destination),
        })
    if len(written) != 26:
        raise ValueError(f"Expected 26 historical movies, generated {len(written)} predictions")
    report = {
        "schema_version": "branch.bud.historical-predictions/v1",
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
        "movie_count": len(written), "movies": written,
        "selection_use": "none", "provisional": True,
    }
    _write_json(output / "prediction_index.json", report)
    return report


def _write_state(experiment: Path, state: Mapping[str, Any]) -> None:
    _write_json(experiment / "campaign_state.json", state)


def _invoke_campaign_training(
    state: Dict[str, Any],
    experiment: Path,
    *,
    invocation_id: str,
    scheduled_increment_seconds: float,
    cumulative_run_limit_seconds: float,
    arguments: Mapping[str, Any],
) -> Dict[str, Any]:
    entry = {
        "invocation_id": invocation_id,
        "status": "running",
        "scheduled_increment_seconds": float(scheduled_increment_seconds),
        "cumulative_run_limit_seconds": float(cumulative_run_limit_seconds),
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    state.setdefault("training_invocations", []).append(entry)
    state["active_invocation"] = invocation_id
    _write_state(experiment, state)
    try:
        summary = _train_run(
            max_training_seconds=cumulative_run_limit_seconds,
            **dict(arguments),
        )
    except Exception as exc:
        entry["status"] = "interrupted"
        entry["error"] = f"{type(exc).__name__}: {exc}"
        entry["finished_utc"] = datetime.now(timezone.utc).isoformat()
        state["active_invocation"] = None
        _write_state(experiment, state)
        raise
    entry["status"] = "completed"
    entry["finished_utc"] = datetime.now(timezone.utc).isoformat()
    entry["completed_epochs"] = summary["completed_epochs"]
    entry["recorded_cumulative_trainer_seconds"] = summary["cumulative_trainer_seconds"]
    state["active_invocation"] = None
    _write_state(experiment, state)
    return summary


def run_campaign(
    *,
    data_root: Optional[Path] = None,
    experiment_directory: Optional[Path] = None,
    output_root: Optional[Path] = None,
    config_path: Optional[Path] = None,
    device: str = "cuda",
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Run the fixed six-invocation, seven-scheduled-hour provisional campaign."""
    if device not in ("cpu", "cuda"):
        raise ValueError("Campaign device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("The seven-hour campaign requires an available CUDA device")
    training_root = resolve_dataset("new_branch_training", data_root)
    historical_root = resolve_dataset("new_branch_validation", data_root)
    stamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    experiment = (
        Path(experiment_directory).expanduser().resolve()
        if experiment_directory is not None
        else resolve_output("bud", "exploratory", stamp, output_root)
    )
    experiment.mkdir(parents=True, exist_ok=True)
    completed_path = experiment / "experiment_summary.json"
    if completed_path.is_file():
        with completed_path.open("r", encoding="utf-8") as stream:
            completed = json.load(stream)
        if completed.get("status") == "complete":
            return completed
    source_config = (
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else require_checkout("The BUD campaign") / "config" / "bud" / "exploratory_7gpu_hours_v1.json"
    )
    records, splits, base_config, preflight = prepare_campaign_inputs(
        training_root, experiment, source_config
    )
    environment_metadata = capture_campaign_metadata(
        experiment, training_root, historical_root, device
    )
    state = {
        "schema_version": "branch.bud.campaign-state/v1",
        "experiment": str(experiment),
        "status": "training",
        "provisional": True,
        "scheduled_trainer_seconds": TOTAL_TRAINER_SECONDS,
        "training_invocations": [],
        "active_invocation": None,
    }
    _write_state(experiment, state)
    provenance = {
        "experiment": str(experiment),
        "manifest": preflight["manifest"],
        "splits": preflight["splits"],
        "base_config": preflight["config"],
        "source_set_sha256": environment_metadata["source_set_sha256"],
        "environment_metadata": str(experiment / "metadata" / "environment.json"),
        "allow_provisional_data": True,
        "selection_scope": "internal validation only",
    }
    run_root = experiment / "runs"
    sweep_runs = []
    sweep_candidates = []
    for index, learning_rate in enumerate(SWEEP_LEARNING_RATES, 1):
        run_id = f"sweep_lr_{learning_rate:.0e}_seed_{FINAL_SEEDS[0]}"
        run_directory = run_root / run_id
        config = _configured(base_config, learning_rate, FINAL_SEEDS[0])
        _invoke_campaign_training(
            state, experiment,
            invocation_id=f"{index:02d}_sweep_{learning_rate:.0e}",
            scheduled_increment_seconds=SWEEP_SECONDS,
            cumulative_run_limit_seconds=SWEEP_SECONDS,
            arguments={
                "run_id": run_id, "output": run_directory,
                "training_root": training_root, "records": records,
                "splits": splits, "config": config, "device": device,
                "provenance": provenance,
            },
        )
        sweep_runs.append(run_directory)
        sweep_candidates.append(_checkpoint_candidate(run_id, run_directory / "best" / "model.pth"))
    sweep_winner = select_checkpoint(sweep_candidates)
    sweep_report = _selection_report(sweep_candidates, sweep_winner)
    _write_json(experiment / "selection" / "sweep_selection.json", sweep_report)
    winning_rate = float(next(
        rate for rate, candidate in zip(SWEEP_LEARNING_RATES, sweep_candidates)
        if candidate["run_id"] == sweep_winner["run_id"]
    ))
    winning_directory = run_root / sweep_winner["run_id"]
    winning_config = _configured(base_config, winning_rate, FINAL_SEEDS[0])
    _invoke_campaign_training(
        state, experiment,
        invocation_id="04_resume_sweep_winner",
        scheduled_increment_seconds=FINAL_RUN_SECONDS - SWEEP_SECONDS,
        cumulative_run_limit_seconds=FINAL_RUN_SECONDS,
        arguments={
            "run_id": sweep_winner["run_id"], "output": winning_directory,
            "training_root": training_root, "records": records,
            "splits": splits, "config": winning_config, "device": device,
            "provenance": provenance,
        },
    )
    second_run_id = f"final_lr_{winning_rate:.0e}_seed_{FINAL_SEEDS[1]}"
    second_directory = run_root / second_run_id
    second_config = _configured(base_config, winning_rate, FINAL_SEEDS[1])
    _invoke_campaign_training(
        state, experiment,
        invocation_id="05_final_seed_20260724",
        scheduled_increment_seconds=FINAL_RUN_SECONDS,
        cumulative_run_limit_seconds=FINAL_RUN_SECONDS,
        arguments={
            "run_id": second_run_id, "output": second_directory,
            "training_root": training_root, "records": records,
            "splits": splits, "config": second_config, "device": device,
            "provenance": provenance,
        },
    )
    used_before_last = _recorded_total([*sweep_runs, second_directory])
    final_remaining = TOTAL_TRAINER_SECONDS - used_before_last
    if final_remaining <= 0:
        raise RuntimeError(
            f"Epoch rounding exhausted the seven-hour budget before the final seed ({used_before_last:.3f}s)"
        )
    third_run_id = f"final_lr_{winning_rate:.0e}_seed_{FINAL_SEEDS[2]}"
    third_directory = run_root / third_run_id
    third_config = _configured(base_config, winning_rate, FINAL_SEEDS[2])
    _invoke_campaign_training(
        state, experiment,
        invocation_id="06_final_seed_20260725",
        scheduled_increment_seconds=FINAL_RUN_SECONDS,
        cumulative_run_limit_seconds=final_remaining,
        arguments={
            "run_id": third_run_id, "output": third_directory,
            "training_root": training_root, "records": records,
            "splits": splits, "config": third_config, "device": device,
            "provenance": provenance,
        },
    )
    unique_run_directories = [*sweep_runs, second_directory, third_directory]
    recorded_total = _recorded_total(unique_run_directories)
    scheduled_total = sum(
        float(entry["scheduled_increment_seconds"])
        for entry in state["training_invocations"]
        if entry["status"] == "completed"
    )
    if not math.isclose(scheduled_total, TOTAL_TRAINER_SECONDS, rel_tol=0, abs_tol=1e-6):
        raise RuntimeError(
            f"Completed training invocations schedule {scheduled_total:.6f}s, expected 25200s"
        )
    if recorded_total > TOTAL_TRAINER_SECONDS + 1e-6:
        raise RuntimeError(
            f"Recorded trainer time {recorded_total:.6f}s exceeds the 25200s campaign budget"
        )
    final_candidates = [
        _checkpoint_candidate(sweep_winner["run_id"], winning_directory / "best" / "model.pth"),
        _checkpoint_candidate(second_run_id, second_directory / "best" / "model.pth"),
        _checkpoint_candidate(third_run_id, third_directory / "best" / "model.pth"),
    ]
    main_checkpoint = select_checkpoint(final_candidates)
    final_report = _selection_report(final_candidates, main_checkpoint)
    final_report["three_seed_results"] = _summarize_final_candidates(final_candidates)
    final_report["learning_rate"] = winning_rate
    final_report["recorded_trainer_seconds"] = recorded_total
    final_report["scheduled_trainer_seconds"] = scheduled_total
    _write_json(experiment / "selection" / "final_selection.json", final_report)
    state["status"] = "post_training_evaluation"
    state["recorded_trainer_seconds"] = recorded_total
    state["main_checkpoint"] = main_checkpoint
    _write_state(experiment, state)

    main_checkpoint_path = Path(main_checkpoint["checkpoint"])
    _, _, checkpoint_config = read_bud_checkpoint(main_checkpoint_path)
    validation_groups = set(splits["validation"])
    validation_records = [record for record in records if record.split_group in validation_groups]
    validation_dataset = BudDataset(
        training_root, validation_records, checkpoint_config, training=False
    )
    probability_records = collect_validation_probabilities(
        main_checkpoint_path,
        validation_dataset,
        experiment / "predictions" / "internal_validation",
        device,
    )
    threshold_report = sweep_validation_thresholds(probability_records, checkpoint_config)
    threshold_report["checkpoint"] = str(main_checkpoint_path)
    threshold_report["checkpoint_sha256"] = sha256_file(main_checkpoint_path)
    _write_json(experiment / "selection" / "threshold_selection.json", threshold_report)
    selected_threshold = float(threshold_report["selected"]["threshold"])
    operating_config = BudConfig.from_dict(checkpoint_config.to_dict())
    operating_config.postprocessing.probability_threshold = selected_threshold
    operating_config.postprocessing.min_area_px = 1
    operating_config.postprocessing.__post_init__()
    operating_config_path = _write_json(
        experiment / "selection" / "operating_config.json",
        operating_config.to_dict(),
    )

    historical_prediction_root = experiment / "predictions" / "historical_26_movies"
    historical_index = generate_historical_predictions(
        main_checkpoint_path,
        historical_root,
        historical_prediction_root,
        operating_config,
        device,
    )
    fixed_historical = evaluate_legacy_dataset(
        historical_root,
        prediction_relative_path="probability.tif",
        skeleton_relative_path="skeleton/skel_stack.tif",
        prediction_root=historical_prediction_root,
        threshold=0.5,
        min_size=11,
    )
    fixed_historical["diagnostic_kind"] = "fixed_historical_comparison"
    fixed_historical["selection_use"] = "none"
    _write_json(experiment / "diagnostics" / "historical_fixed_0.5_area_gt_11.json", fixed_historical)
    bud_only = evaluate_legacy_dataset(
        historical_root,
        prediction_relative_path="probability.tif",
        skeleton_relative_path=None,
        prediction_root=historical_prediction_root,
        threshold=selected_threshold,
        min_size=0,
    )
    bud_only["diagnostic_kind"] = "bud_only_no_skeleton_filter"
    bud_only["min_area_px"] = 1
    bud_only["selection_use"] = "none"
    _write_json(experiment / "diagnostics" / "bud_only_selected_threshold.json", bud_only)

    summary = {
        "schema_version": "branch.bud.exploratory-campaign/v1",
        "status": "complete",
        "provisional": True,
        "promoted": False,
        "experiment": str(experiment),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "scheduled_trainer_seconds": TOTAL_TRAINER_SECONDS,
        "recorded_trainer_seconds": recorded_total,
        "training_invocation_count": len(state["training_invocations"]),
        "winning_learning_rate": winning_rate,
        "main_checkpoint": main_checkpoint,
        "selected_threshold": selected_threshold,
        "operating_config": str(operating_config_path),
        "reports": {
            "preflight": str(experiment / "inputs" / "preflight.json"),
            "sweep_selection": str(experiment / "selection" / "sweep_selection.json"),
            "final_selection": str(experiment / "selection" / "final_selection.json"),
            "threshold_selection": str(experiment / "selection" / "threshold_selection.json"),
            "historical_fixed": str(experiment / "diagnostics" / "historical_fixed_0.5_area_gt_11.json"),
            "bud_only_diagnostic": str(experiment / "diagnostics" / "bud_only_selected_threshold.json"),
            "historical_prediction_index": str(historical_prediction_root / "prediction_index.json"),
        },
        "historical_movie_count": historical_index["movie_count"],
        "claim_limitations": preflight["claim_limitations"],
    }
    _write_json(completed_path, summary)
    state["status"] = "complete"
    state["completed_utc"] = summary["completed_utc"]
    state["selected_threshold"] = selected_threshold
    _write_state(experiment, state)
    return summary
