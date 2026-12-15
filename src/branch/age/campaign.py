"""Fixed six-run, seven-hour provisional Branch.Age selection campaign."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import torch

from branch.shared.paths import require_checkout, resolve_dataset, resolve_output
from .checkpoints import load_age_checkpoint, sha256_file
from .config import AgeConfig, load_config
from .data import (
    AgeCropDataset,
    load_dataset_manifest,
    preflight_age_dataset,
    write_dataset_manifest,
)
from .metrics import paired_group_bootstrap
from .training import implementation_fingerprint, train_age_model, validate_age_model

PathLike = Union[str, Path]
SEEDS = (0, 1, 2)
FAMILIES = ("legacy_scalar_unet", "age_two_head_unet")
SELECTION_SECONDS = 6 * 60 * 60
TOTAL_SECONDS = 7 * 60 * 60
RESERVE_SECONDS = 60 * 60
PER_RUN_SECONDS = 60 * 60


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


def _git_revision() -> Dict[str, Any]:
    root = require_checkout("The AGE campaign")
    def run(*args: str) -> Optional[str]:
        completed = subprocess.run(
            ["git", *args], cwd=str(root), text=True, capture_output=True, check=False
        )
        return completed.stdout.strip() if completed.returncode == 0 else None
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "dirty": bool(run("status", "--porcelain")),
    }


def _total_ram_bytes() -> Optional[int]:
    """Return installed RAM without adding a runtime dependency."""

    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("memory_load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong),
                    ("available_physical", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("available_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.total_physical)
        except (AttributeError, OSError):
            return None
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def _nvidia_driver_version() -> Optional[str]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    values = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return values[0] if values else None


def capture_environment(
    device: str,
    *,
    dataset_root: Optional[PathLike] = None,
    output_directory: Optional[PathLike] = None,
) -> Dict[str, Any]:
    result = {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "computer": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": device,
        "cpu": platform.processor(),
        "ram_total_bytes": _total_ram_bytes(),
        "repository": _git_revision(),
        "implementation": implementation_fingerprint(),
    }
    storage = {}
    for name, value in (("dataset", dataset_root), ("output", output_directory)):
        if value is None:
            continue
        path = Path(value).expanduser().resolve()
        usage = shutil.disk_usage(path if path.exists() else path.parent)
        storage[name] = {
            "path": str(path),
            "device": path.drive or path.anchor,
            "total_bytes": int(usage.total),
            "free_bytes": int(usage.free),
        }
    result["storage"] = storage
    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        result["gpu"] = {
            "name": properties.name,
            "total_memory_bytes": int(properties.total_memory),
            "capability": [properties.major, properties.minor],
            "cudnn": torch.backends.cudnn.version(),
            "driver": _nvidia_driver_version(),
        }
    return result


def _candidate_config(base: AgeConfig, family: str, seed: int, per_run_seconds: float) -> AgeConfig:
    payload = deepcopy(base.to_dict())
    payload["model"]["architecture"] = family
    payload["training"]["seed"] = int(seed)
    payload["training"]["max_seconds"] = float(per_run_seconds)
    payload["training"]["provisional"] = True
    payload["training"]["promoted"] = False
    payload["training"]["selection_scope"] = "internal_validation_only"
    payload["training"]["source_independence_verified"] = False
    payload["training"]["target_base"] = "unknown"
    if family == "legacy_scalar_unet":
        payload["training"]["profile"] = "exact_legacy_scalar"
        payload["training"]["age_target_profile"] = "stored_scalar_v1"
        payload["training"]["support_rule"] = "none"
    else:
        payload["training"]["profile"] = "ambiguity_ring_r2_provisional"
        payload["training"]["age_target_profile"] = "legacy_index_v1"
        payload["training"]["support_rule"] = "ambiguity_ring_r2_provisional"
    return AgeConfig.from_dict(payload)


def _load_summary(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    return payload if payload.get("status") == "complete" else None


def _candidate_rank(summary: Mapping[str, Any]) -> tuple[float, int, int]:
    metric = summary.get("best_age_category_mae")
    value = math.inf if metric is None else float(metric)
    simplicity = 0 if summary["model_family"] == "legacy_scalar_unet" else 1
    return value, simplicity, int(summary["seed"])


def _family_diagnostic(summaries: Sequence[Mapping[str, Any]], repetitions: int, seed: int) -> Dict[str, Any]:
    by_family_seed = {
        (summary["model_family"], int(summary["seed"])): summary
        for summary in summaries
    }
    matched = []
    scalar_group: Dict[str, list[float]] = {}
    two_head_group: Dict[str, list[float]] = {}
    for run_seed in SEEDS:
        scalar = by_family_seed.get(("legacy_scalar_unet", run_seed))
        two_head = by_family_seed.get(("age_two_head_unet", run_seed))
        if scalar is None or two_head is None:
            continue
        matched.append(
            {
                "seed": run_seed,
                "scalar": scalar.get("best_age_category_mae"),
                "two_head": two_head.get("best_age_category_mae"),
                "two_head_minus_scalar": None
                if scalar.get("best_age_category_mae") is None or two_head.get("best_age_category_mae") is None
                else float(two_head["best_age_category_mae"] - scalar["best_age_category_mae"]),
            }
        )
        scalar_per_group = scalar.get("best_validation", {}).get("per_group_age_category_mae", {})
        two_per_group = two_head.get("best_validation", {}).get("per_group_age_category_mae", {})
        for group in set(scalar_per_group) & set(two_per_group):
            scalar_group.setdefault(group, []).append(float(scalar_per_group[group]))
            two_head_group.setdefault(group, []).append(float(two_per_group[group]))
    bootstrap = None
    if scalar_group and two_head_group:
        scalar_mean = {group: float(np.mean(values)) for group, values in scalar_group.items()}
        two_mean = {group: float(np.mean(values)) for group, values in two_head_group.items()}
        bootstrap = paired_group_bootstrap(
            two_mean, scalar_mean, repetitions=repetitions, seed=seed
        )
    return {"matched_seeds": matched, "paired_source_group_bootstrap": bootstrap}


def run_seven_hour_campaign(
    *,
    dataset_root: Optional[PathLike] = None,
    output_directory: Optional[PathLike] = None,
    config_path: Optional[PathLike] = None,
    device: str = "cuda",
    hash_files: bool = True,
    content_hashes: bool = False,
    total_seconds: float = TOTAL_SECONDS,
    reserve_seconds: float = RESERVE_SECONDS,
    per_run_seconds: float = PER_RUN_SECONDS,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Run scalar/two-head × seeds 0/1/2 and retain at most one provisional artifact.

    The configurable durations exist for automated smoke tests. A production
    seven-hour campaign is recognized only when the canonical 25,200/3,600/3,600
    second schedule is used.
    """

    if device not in ("cpu", "cuda"):
        raise ValueError("AGE campaign device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("The AGE campaign requires an available CUDA device")
    if total_seconds <= 0 or reserve_seconds < 0 or per_run_seconds <= 0:
        raise ValueError("AGE campaign durations must be positive")
    selection_seconds = total_seconds - reserve_seconds
    if selection_seconds <= 0 or 6 * per_run_seconds > selection_seconds + 1e-6:
        raise ValueError("Six AGE runs do not fit inside the selection portion of the budget")
    production_schedule = (
        math.isclose(total_seconds, TOTAL_SECONDS)
        and math.isclose(reserve_seconds, RESERVE_SECONDS)
        and math.isclose(per_run_seconds, PER_RUN_SECONDS)
    )
    root = (
        Path(dataset_root).expanduser().resolve()
        if dataset_root is not None
        else resolve_dataset("age_training")
    )
    stamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (
        Path(output_directory).expanduser().resolve()
        if output_directory is not None
        else resolve_output("age", "exploratory", stamp)
    )
    output.mkdir(parents=True, exist_ok=True)
    complete = _load_summary(output / "experiment_summary.json")
    if complete is not None:
        return complete
    base = load_config(
        Path(config_path).expanduser().resolve()
        if config_path is not None
        else require_checkout("The AGE campaign") / "config" / "age" / "training_v1.json"
    )
    manifest_path = output / "inputs" / "dataset_manifest.json"
    if manifest_path.is_file():
        records, splits, manifest_payload = load_dataset_manifest(manifest_path)
        preflight = dict(manifest_payload.get("summary", {}))
    else:
        records, splits, preflight = preflight_age_dataset(
            root, hash_files=hash_files, content_hashes=content_hashes
        )
        if not preflight["is_valid_for_provisional_training"]:
            raise ValueError(f"AGE dataset preflight failed: {preflight['errors']}")
        write_dataset_manifest(manifest_path, records, splits, preflight)
    manifest_sha256 = sha256_file(manifest_path)
    split_payload = {
        "schema_version": "branch.age.splits/v1",
        "seed": 0,
        **{name: list(values) for name, values in splits.items()},
    }
    split_path = _atomic_json(output / "inputs" / "splits.json", split_payload)
    split_sha256 = sha256_file(split_path)
    environment = capture_environment(
        device, dataset_root=root, output_directory=output
    )
    _atomic_json(output / "metadata" / "environment.json", environment)
    state_path = output / "campaign_state.json"
    state = {
        "schema_version": "branch.age.campaign-state/v1",
        "status": "training",
        "provisional": True,
        "promoted": False,
        "selection_scope": "internal_validation_only",
        "production_schedule": production_schedule,
        "budget": {
            "total_seconds": total_seconds,
            "selection_seconds": selection_seconds,
            "reserve_seconds": reserve_seconds,
            "per_run_seconds": per_run_seconds,
        },
        "runs": [],
    }
    _atomic_json(state_path, state)
    campaign_started = time.monotonic()
    summaries = []
    run_root = output / "runs"
    for family in FAMILIES:
        for run_seed in SEEDS:
            run_id = f"{family}_seed_{run_seed}"
            run_directory = run_root / run_id
            existing = _load_summary(run_directory / "run_summary.json")
            config = _candidate_config(base, family, run_seed, per_run_seconds)
            if existing is not None:
                summary = existing
            else:
                recorded = sum(float(item.get("elapsed_seconds", 0.0)) for item in summaries)
                wall_elapsed = time.monotonic() - campaign_started
                remaining_selection = selection_seconds - max(recorded, wall_elapsed)
                allowed = min(per_run_seconds, remaining_selection)
                if allowed <= 0:
                    state["status"] = "incomplete_budget_exhausted"
                    _atomic_json(state_path, state)
                    raise RuntimeError("AGE campaign exhausted its selection budget before all six runs")
                summary = train_age_model(
                    dataset_root=root,
                    records=records,
                    splits=splits,
                    config=config,
                    output_directory=run_directory,
                    device=device,
                    dataset_summary=preflight,
                    dataset_manifest_sha256=manifest_sha256,
                    split_manifest_sha256=split_sha256,
                    resume=(run_directory / "training_state.pth").is_file(),
                    max_seconds=allowed,
                )
            summaries.append(summary)
            state["runs"] = [
                {
                    "model_family": item["model_family"],
                    "seed": item["seed"],
                    "status": item["status"],
                    "elapsed_seconds": item["elapsed_seconds"],
                    "best_age_category_mae": item["best_age_category_mae"],
                    "best_checkpoint": item["best_checkpoint"],
                }
                for item in summaries
            ]
            _atomic_json(state_path, state)
    completed_summaries = [
        summary
        for summary in summaries
        if summary.get("status") == "complete"
        and summary.get("best_age_category_mae") is not None
        and summary.get("best_checkpoint")
    ]
    if not completed_summaries:
        state["status"] = "incomplete_no_completed_candidate"
        _atomic_json(state_path, state)
        raise RuntimeError("AGE campaign produced no completed candidate eligible for selection")
    family_diagnostic = _family_diagnostic(
        completed_summaries,
        repetitions=base.evaluation.bootstrap_repetitions,
        seed=base.evaluation.bootstrap_seed,
    )
    selected = min(completed_summaries, key=_candidate_rank)
    selected_checkpoint = Path(selected["best_checkpoint"])
    selected_info = {
        "path": str(selected_checkpoint),
        "sha256": sha256_file(selected_checkpoint),
        "model_family": selected["model_family"],
        "seed": selected["seed"],
        "validation_age_category_mae": selected["best_age_category_mae"],
        "provisional": True,
        "promoted": False,
        "selection_scope": "internal_validation_only",
    }
    _atomic_json(output / "selection" / "family_comparison.json", family_diagnostic)
    _atomic_json(
        output / "selection" / "selection_decision.json",
        {
            "schema_version": "branch.age.selection/v1",
            "runs": state["runs"],
            "family_diagnostic": family_diagnostic,
            "selected_provisional_checkpoint": selected_info,
        },
    )
    selection_elapsed = time.monotonic() - campaign_started
    recorded_run_seconds = sum(float(item["elapsed_seconds"]) for item in summaries)
    six_complete = len(summaries) == 6 and all(item.get("status") == "complete" for item in summaries)
    run_allocation_satisfied = (
        recorded_run_seconds <= selection_seconds + 1e-6
        and all(
            float(item["elapsed_seconds"]) <= per_run_seconds + 1e-6 for item in summaries
        )
    )
    selection_budget_satisfied = (
        run_allocation_satisfied and selection_elapsed <= selection_seconds + 1e-6
    )
    campaign_success = six_complete and selection_budget_satisfied
    selected_predictor = load_age_checkpoint(
        selected_checkpoint, device=device, allow_provisional=True
    )
    selected_config = selected_predictor.config
    test_dataset = AgeCropDataset(
        root,
        records,
        splits["test"],
        selected_config,
        training=False,
        exhaustive_validation=True,
    )
    locked_test_started = time.monotonic()
    training_bins = (
        preflight.get("split_statistics", {})
        .get("train", {})
        .get("target_bin_counts_0_to_64", [])
    )
    training_counts = training_bins[1:65] if len(training_bins) == 65 else None
    locked_test = validate_age_model(
        selected_predictor.model,
        test_dataset,
        selected_config,
        device,
        training_counts,
    )
    locked_test_seconds = time.monotonic() - locked_test_started
    total_elapsed = time.monotonic() - campaign_started
    summary = {
        "schema_version": "branch.age.exploratory-campaign/v1",
        "status": "complete" if campaign_success else "incomplete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": str(output),
        "production_schedule": production_schedule,
        "budget": state["budget"],
        "campaign_elapsed_seconds": total_elapsed,
        "selection_elapsed_seconds": selection_elapsed,
        "post_selection_elapsed_seconds": total_elapsed - selection_elapsed,
        "recorded_run_seconds": recorded_run_seconds,
        "run_allocation_satisfied": run_allocation_satisfied,
        "selection_budget_satisfied": selection_budget_satisfied,
        "within_seven_hour_budget": selection_budget_satisfied if production_schedule else None,
        "six_mandatory_runs_complete": six_complete,
        "runs": state["runs"],
        "family_diagnostic": family_diagnostic,
        "selected_provisional_checkpoint": selected_info,
        "locked_synthetic_test": locked_test,
        "locked_synthetic_test_runtime_seconds": locked_test_seconds,
        "promotion": {
            "eligible": False,
            "promoted": False,
            "blocking_reasons": [
                "artificial target base remains unknown",
                "independent newborn support is unavailable",
                "source independence is unverified",
            ],
        },
        "real_model_evaluation": {
            "status": "not_run_by_campaign",
            "reason": "Full real-movie inference is a separately timed post-selection operation",
        },
        "inputs": {
            "dataset_manifest": str(manifest_path),
            "dataset_manifest_sha256": manifest_sha256,
            "splits": str(split_path),
            "splits_sha256": split_sha256,
        },
        "limitations": preflight.get("warnings", []),
    }
    _atomic_json(output / "selection" / "locked_synthetic_test.json", locked_test)
    _atomic_json(output / "experiment_summary.json", summary)
    state["status"] = summary["status"]
    state["selected_provisional_checkpoint"] = summary["selected_provisional_checkpoint"]
    state["completed_utc"] = summary["completed_utc"]
    _atomic_json(state_path, state)
    return summary
