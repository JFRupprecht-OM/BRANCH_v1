"""Explicitly isolated reproduction of the historical 2025 Bud evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import measure
import tifffile

PathLike = Union[str, Path]


def legacy_component_metrics(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    threshold: float = 0.5,
    min_size: int = 11,
    *,
    ground_connectivity: int = 1,
) -> Dict[str, float]:
    """Reproduce the reference greedy-overlap metric, including strict cutoffs."""
    if not 0 <= threshold <= 1:
        raise ValueError("Legacy probability threshold must be in [0, 1]")
    if min_size < 0:
        raise ValueError("Legacy strict component-area cutoff must be nonnegative")
    if ground_connectivity not in (1, 2):
        raise ValueError("Legacy ground connectivity must be 1 or 2")
    ground = np.asarray(ground_truth)
    predicted = np.asarray(prediction)
    if ground.ndim == 2:
        ground = ground[None, ...]
    if predicted.ndim == 2:
        predicted = predicted[None, ...]
    if ground.shape != predicted.shape:
        raise ValueError(f"Legacy ground truth and prediction shapes differ: {ground.shape} versus {predicted.shape}")
    tp = fp = fn = 0
    for ground_plane, prediction_plane in zip(ground, predicted):
        ground_labels, ground_count = measure.label(
            ground_plane, return_num=True, connectivity=ground_connectivity
        )
        prediction_labels, prediction_count = measure.label(
            prediction_plane > threshold, return_num=True, connectivity=2
        )
        props = measure.regionprops(prediction_labels)
        retained = [index + 1 for index in range(prediction_count) if props[index].area > min_size]
        prediction_labels[~np.isin(prediction_labels, retained)] = 0
        for ground_index in range(1, ground_count + 1):
            intersecting, counts = np.unique(prediction_labels[ground_labels == ground_index], return_counts=True)
            if intersecting.size and intersecting[0] == 0:
                intersecting, counts = intersecting[1:], counts[1:]
            if not intersecting.size:
                fn += 1
                continue
            selected = int(intersecting[int(np.argmax(counts))])
            prediction_labels[prediction_labels == selected] = 0
            tp += 1
        _, remaining = measure.label(
            prediction_labels, return_num=True, connectivity=2
        )
        fp += int(remaining)
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    return {
        "profile": "legacy_2025", "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "threshold": threshold, "strict_min_component_area_px": min_size,
        "ground_connectivity": ground_connectivity,
        "prediction_connectivity": 2,
        "warning": "Historical characterization only; not the canonical Branch.Bud metric",
    }


def legacy_filtered_prediction(
    prediction_stack: np.ndarray,
    skeleton_stack: np.ndarray,
    transition_indices: Sequence[int] = (5,),
    background_distance: float = 20.0,
) -> np.ndarray:
    prediction = np.asarray(prediction_stack).copy()
    skeleton = np.asarray(skeleton_stack)
    if prediction.ndim != 3 or skeleton.ndim != 3:
        raise ValueError("Legacy prediction and skeleton inputs must be time stacks")
    result = []
    for transition in transition_indices:
        if transition >= prediction.shape[0] or transition + 1 >= skeleton.shape[0]:
            raise ValueError("Legacy transition index is outside the supplied stacks")
        plane = prediction[transition].copy()
        background = distance_transform_edt(skeleton[transition + 1] > 0) > background_distance
        plane[background] = 0
        plane[skeleton[transition + 1] == 2] = 0
        result.append(plane)
    return np.asarray(result)


def evaluate_legacy_dataset(
    dataset_root: PathLike,
    prediction_relative_path: str = "nn_real/new_branches_ad.tif",
    skeleton_relative_path: Optional[str] = "skeleton/skel_stack.tif",
    *,
    prediction_root: Optional[PathLike] = None,
    threshold: float = 0.5,
    min_size: int = 11,
    transition_index: int = 5,
    ground_connectivity: int = 1,
) -> Dict[str, Any]:
    root = Path(dataset_root).expanduser().resolve()
    external_root = None if prediction_root is None else Path(prediction_root).expanduser().resolve()
    if external_root is not None:
        try:
            external_root.relative_to(root)
        except ValueError:
            pass
        else:
            raise ValueError("Legacy prediction output root must be outside the read-only validation dataset")
        if not external_root.is_dir():
            raise ValueError(f"Legacy prediction output root was not found: {external_root}")
    totals = {"tp": 0, "fp": 0, "fn": 0, "movies": 0}
    per_movie = []
    for mask_path in sorted(root.rglob("mask_middle_frame.tif")):
        movie = mask_path.parent
        if external_root is None:
            prediction_path = movie / prediction_relative_path
        else:
            prediction_path = (external_root / movie.relative_to(root) / prediction_relative_path).resolve()
            try:
                prediction_path.relative_to(external_root)
            except ValueError as exc:
                raise ValueError("Legacy prediction path escapes the external output root") from exc
        if not prediction_path.is_file():
            raise ValueError(f"Legacy prediction was not found: {prediction_path}")
        prediction = tifffile.imread(str(prediction_path))
        if skeleton_relative_path is not None:
            skeleton_path = movie / skeleton_relative_path
            if not skeleton_path.is_file():
                raise ValueError(f"Legacy skeleton was not found: {skeleton_path}")
            prediction = legacy_filtered_prediction(
                prediction,
                tifffile.imread(str(skeleton_path)),
                transition_indices=(transition_index,),
            )
        else:
            prediction = np.asarray(prediction)[transition_index:transition_index + 1]
        ground = np.isin(tifffile.imread(str(mask_path)), (1, 2))
        metrics = legacy_component_metrics(
            ground,
            prediction,
            threshold,
            min_size,
            ground_connectivity=ground_connectivity,
        )
        for name in ("tp", "fp", "fn"):
            totals[name] += metrics[name]
        totals["movies"] += 1
        per_movie.append({
            "movie": movie.relative_to(root).as_posix(),
            "prediction": str(prediction_path),
            **{name: metrics[name] for name in ("tp", "fp", "fn", "precision", "recall", "f1")},
        })
    if not totals["movies"]:
        raise ValueError(f"No historical validation movies were found under {root}")
    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "profile": "legacy_2025", **totals, "precision": precision, "recall": recall, "f1": f1,
        "threshold": float(threshold),
        "strict_min_component_area_px": int(min_size),
        "transition_index": int(transition_index),
        "ground_connectivity": int(ground_connectivity),
        "prediction_connectivity": 2,
        "skeleton_filter": skeleton_relative_path is not None,
        "prediction_root": None if external_root is None else str(external_root),
        "per_movie": per_movie,
        "warning": "Historical characterization only; source-acquisition overlap prevents an unbiased claim",
    }
