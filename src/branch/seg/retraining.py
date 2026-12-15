"""Historical-parity retraining provenance, benchmarking, and promotion."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Optional

import numpy as np
from skimage import morphology
import torch

from branch.shared.paths import DataPathError, require_checkout, resolve_dataset
from branch.shared.tiff import read_tiff, write_tiff
from .checkpoints import load_checkpoint
from .data import inspect_paired_dataset, preprocess_pair
from .inference import predict_tiled
from .metrics import segmentation_metrics, topology_metrics


RUN_LABEL = "best-effort historical parity"
TOPOLOGY_THRESHOLD = 0.3
REJECTED_GATE = 65
DISCONNECTED_TOTAL_GATE = 752852
REQUIRED_COMMITTED_PATHS = (
    "pyproject.toml",
    "setup.py",
    "src/branch",
    "tests/seg",
    "tests/shared",
    "docs/BRANCH_SEG_IMPLEMENTATION_HANDOFF.md",
    "docs/BRANCH_SEG_RETRAINING_PLAN.md",
)


def aggregate_tree_hash(root: Path) -> dict:
    """Hash relative paths, sizes, mtimes, and contents in a stable order."""
    root = Path(root).resolve()
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    total_bytes = 0
    for path in files:
        stat = path.stat()
        relative = path.relative_to(root).as_posix()
        content = path.read_bytes()
        total_bytes += stat.st_size
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(str(stat.st_mtime_ns).encode("ascii"))
        digest.update(b"\0")
        digest.update(content)
        digest.update(b"\0")
    return {
        "root": str(root),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "aggregate_sha256": digest.hexdigest(),
    }


def _git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=str(require_checkout("SEG retraining")),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def _require_committed_implementation() -> str:
    missing = []
    for relative in REQUIRED_COMMITTED_PATHS:
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", relative],
            cwd=str(require_checkout("SEG retraining")),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode:
            missing.append(relative)
    if missing:
        raise DataPathError(
            "SEG implementation/tests/runbook must be committed before training; "
            f"untracked paths: {', '.join(missing)}"
        )
    changed = _git("diff", "--name-only", "HEAD", "--", *REQUIRED_COMMITTED_PATHS)
    if changed:
        raise DataPathError(
            "SEG implementation/tests/runbook have uncommitted changes: "
            + ", ".join(changed.splitlines())
        )
    return _git("rev-parse", "HEAD")


def _environment_inventory() -> dict:
    packages = {}
    for name in ("numpy", "scipy", "scikit-image", "tifffile", "torch", "torchvision"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cuda = {
        "available": torch.cuda.is_available(),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_count": torch.cuda.device_count(),
        "devices": [],
    }
    if torch.cuda.is_available():
        cuda["devices"] = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
            }
            for index in range(torch.cuda.device_count())
        ]
    return {
        "python": sys.version,
        "executable": sys.executable,
        "packages": packages,
        "cuda": cuda,
    }


def create_run_manifest(
    run_id: str,
    candidate_directory: Path,
    artifact_directory: Path,
    *,
    data_root: Optional[Path] = None,
    minimum_free_gib: float = 10.0,
    training_command: Optional[list] = None,
) -> Path:
    if not run_id:
        raise ValueError("run_id must be non-empty")
    revision = _require_committed_implementation()
    candidate_directory = Path(candidate_directory).resolve()
    artifact_directory = Path(artifact_directory).resolve()
    production_directory = candidate_directory.parents[1]
    production_checkpoint = production_directory / "states_dicts.pth"
    if production_checkpoint.exists():
        raise DataPathError(f"Production checkpoint already exists and will not be overwritten: {production_checkpoint}")
    candidate_checkpoint = candidate_directory / "states_dicts.pth"
    if candidate_checkpoint.exists():
        raise DataPathError(f"Candidate checkpoint already exists and will not be overwritten: {candidate_checkpoint}")
    free_bytes = shutil.disk_usage(str(candidate_directory.anchor)).free
    required_bytes = int(minimum_free_gib * 1024 ** 3)
    if free_bytes < required_bytes:
        raise DataPathError(
            f"At least {minimum_free_gib:.1f} GiB free is required; found {free_bytes / 1024 ** 3:.2f} GiB"
        )
    membrane = resolve_dataset("membrane_training", data_root)
    skeleton_loop = resolve_dataset("skeleton_loop", data_root)
    membrane_inventory = inspect_paired_dataset(membrane)
    if len(membrane_inventory.pairs) != 147 or not membrane_inventory.is_consistent:
        raise DataPathError("membrane_training must contain exactly 147 consistent pairs")
    with (skeleton_loop / "topology_metrics" / "probe_points.json").open("r", encoding="utf-8") as stream:
        probe_points = json.load(stream)
    mask_names = {path.name for path in (skeleton_loop / "mask").glob("*.tif")}
    if len(probe_points) != 19 or set(probe_points) != mask_names:
        raise DataPathError("skeleton_loop must contain exactly the 19 fixed-probe mask cases")
    candidate_directory.mkdir(parents=True, exist_ok=True)
    artifact_directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "run_label": RUN_LABEL,
        "run_id": run_id,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_revision": revision,
        "candidate_directory": str(candidate_directory),
        "artifact_directory": str(artifact_directory),
        "production_checkpoint": str(production_checkpoint),
        "disk_free_bytes": free_bytes,
        "environment": _environment_inventory(),
        "datasets": {
            "membrane_training": {
                **aggregate_tree_hash(membrane),
                "valid_pairs": len(membrane_inventory.pairs),
            },
            "skeleton_loop": {
                **aggregate_tree_hash(skeleton_loop),
                "fixed_probe_cases": len(probe_points),
            },
        },
        "training_command": training_command or [],
    }
    target = artifact_directory / "run_manifest.json"
    with target.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
    return target


def verify_manifest_inputs(manifest_path: Path) -> dict:
    with Path(manifest_path).open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    results = {}
    for key, recorded in manifest["datasets"].items():
        current = aggregate_tree_hash(Path(recorded["root"]))
        equal = all(
            current[field] == recorded[field]
            for field in ("file_count", "total_bytes", "aggregate_sha256")
        )
        results[key] = {"equal": equal, "recorded": recorded, "current": current}
    if not all(result["equal"] for result in results.values()):
        raise DataPathError("Input hash verification failed; see per-dataset results")
    return results


def discover_benchmark_cases(root: Path) -> dict:
    root = Path(root)
    with (root / "topology_metrics" / "probe_points.json").open("r", encoding="utf-8") as stream:
        probes = json.load(stream)
    images = {path.name: path for path in (root / "image").glob("*.tif")}
    masks = {path.name: path for path in (root / "mask").glob("*.tif")}
    case_names = sorted(set(images) & set(masks) & set(probes))
    if len(case_names) != 19 or set(case_names) != set(masks) or set(case_names) != set(probes):
        raise DataPathError("Benchmark discovery did not find exactly the 19 fixed mask/probe cases")
    return {
        "case_names": case_names,
        "unmatched_images": sorted(set(images) - set(case_names)),
        "images": images,
        "masks": masks,
        "probes": probes,
    }


def benchmark_checkpoint(
    checkpoint: Path,
    dataset_root: Path,
    output_directory: Path,
    *,
    device: str = "cuda",
    patch_size: int = 256,
    margin: int = 40,
    batch_size: int = 5,
    coefficient: float = 5.0,
) -> dict:
    discovery = discover_benchmark_cases(dataset_root)
    output_directory = Path(output_directory)
    probability_directory = output_directory / "probability"
    binary_directory = output_directory / "binary_mask"
    skeleton_directory = output_directory / "skeleton"
    for directory in (probability_directory, binary_directory, skeleton_directory):
        directory.mkdir(parents=True, exist_ok=True)
    model, _, _, completed_steps, history = load_checkpoint(checkpoint)
    probabilities = {}
    ground_truths = {}
    skeletons = {}
    started = time.perf_counter()
    for name in discovery["case_names"]:
        normalized, _ = preprocess_pair(read_tiff(discovery["images"][name]))
        tensor = torch.from_numpy(normalized[None].astype(np.float32))
        prediction = predict_tiled(
            model,
            tensor,
            patch_size=(patch_size, patch_size),
            margin=(margin, margin),
            coefficient=(coefficient, coefficient),
            batch_size=batch_size,
            device=device,
        )[0].numpy()[0, 0]
        binary = prediction > TOPOLOGY_THRESHOLD
        skeleton = morphology.skeletonize(binary)
        target = read_tiff(discovery["masks"][name]) > 0
        probabilities[name] = prediction
        ground_truths[name] = target
        skeletons[name] = skeleton
        write_tiff(probability_directory / name, prediction.astype(np.float32))
        write_tiff(binary_directory / name, binary.astype(np.uint8))
        write_tiff(skeleton_directory / name, skeleton.astype(np.uint8))
    runtime = time.perf_counter() - started
    segmentation = segmentation_metrics(
        [probabilities[name] for name in discovery["case_names"]],
        [ground_truths[name] for name in discovery["case_names"]],
        thresholds=(TOPOLOGY_THRESHOLD,),
    )
    topology = topology_metrics(ground_truths, skeletons, discovery["probes"]).as_dict()
    eligible = (
        topology["rejected_count"] <= REJECTED_GATE
        and topology["disconnected_total_count"] <= DISCONNECTED_TOTAL_GATE
    )
    metrics = {
        "run_label": RUN_LABEL,
        "checkpoint": str(Path(checkpoint).resolve()),
        "checkpoint_completed_steps": completed_steps,
        "checkpoint_loss_count": len(history) if history is not None else None,
        "discovery": {
            "matched_cases": len(discovery["case_names"]),
            "case_names": discovery["case_names"],
            "unmatched_images": discovery["unmatched_images"],
        },
        "inference": {
            "patch_size": patch_size,
            "margin": margin,
            "batch_size": batch_size,
            "coefficient": coefficient,
            "threshold": TOPOLOGY_THRESHOLD,
            "skeletonize": True,
            "device": device,
            "runtime_seconds": runtime,
            "images_per_second": len(discovery["case_names"]) / max(runtime, 1e-12),
        },
        "segmentation": segmentation,
        "topology": topology,
        "promotion_gates": {
            "rejected_count_max": REJECTED_GATE,
            "disconnected_total_count_max": DISCONNECTED_TOTAL_GATE,
            "eligible": eligible,
        },
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    with (output_directory / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, sort_keys=True, indent=2)
    return metrics


def promote_candidate(checkpoint: Path, production_directory: Path, metrics: dict) -> Path:
    if not metrics["promotion_gates"]["eligible"]:
        raise DataPathError("Candidate failed one or both topology promotion gates")
    source = Path(checkpoint).resolve()
    production_directory = Path(production_directory).resolve()
    target = production_directory / "states_dicts.pth"
    if target.exists() or (production_directory / "model.pth").exists():
        raise DataPathError(f"Production model directory already contains a checkpoint: {production_directory}")
    production_directory.mkdir(parents=True, exist_ok=True)
    temporary = production_directory / "states_dicts.pth.tmp"
    try:
        shutil.copyfile(str(source), str(temporary))
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()
    return target
