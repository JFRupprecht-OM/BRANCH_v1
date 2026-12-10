"""File-oriented SEG evaluation that never requires a neural checkpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from skimage import morphology

from branch.shared.tiff import read_tiff
from .metrics import segmentation_metrics, topology_metrics


def _matched_tiffs(ground_truth_directory: Path, prediction_directory: Path):
    ground = {path.name: path for path in Path(ground_truth_directory).glob("*.tif")}
    predictions = {path.name: path for path in Path(prediction_directory).glob("*.tif")}
    if set(ground) != set(predictions):
        missing_prediction = sorted(set(ground) - set(predictions))
        missing_ground = sorted(set(predictions) - set(ground))
        raise ValueError(
            f"Evaluation TIFF names do not match; missing predictions={missing_prediction}, missing ground truths={missing_ground}"
        )
    if not ground:
        raise ValueError("No matched TIFF files found for evaluation")
    return ground, predictions


def evaluate_supplied_predictions(
    ground_truth_directory: Path,
    prediction_directory: Path,
    *,
    thresholds: Sequence[float] = tuple(np.arange(0.1, 1.0, 0.1)),
    topology_threshold: float = None,
    probe_points: Mapping[str, Sequence[Sequence[int]]] = None,
) -> dict:
    """Evaluate supplied probabilities or masks without loading a checkpoint."""
    ground_paths, prediction_paths = _matched_tiffs(ground_truth_directory, prediction_directory)
    ground = {name: read_tiff(path) > 0 for name, path in ground_paths.items()}
    predictions = {name: read_tiff(prediction_paths[name]) for name in ground_paths}
    result = {"segmentation": segmentation_metrics(predictions.values(), ground.values(), thresholds)}
    if probe_points is not None:
        if topology_threshold is None:
            raise ValueError("topology_threshold must be explicit when topology probes are evaluated")
        skeletons = {
            name: morphology.skeletonize(np.asarray(prediction) > topology_threshold)
            for name, prediction in predictions.items()
        }
        result["topology"] = topology_metrics(ground, skeletons, probe_points).as_dict()
    return result


def load_probe_points(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def write_metrics(path: Path, metrics: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, sort_keys=True, indent=2)
    return target
