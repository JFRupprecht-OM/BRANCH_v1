"""Pixel metrics, one-to-one event matching, localization, and calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from skimage import measure

from .config import EvaluationConfig


@dataclass
class EventMatch:
    prediction_index: int
    truth_index: int
    temporal_error_frames: int
    spatial_error_px: float
    iou: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction_index": self.prediction_index, "truth_index": self.truth_index,
            "temporal_error_frames": self.temporal_error_frames,
            "spatial_error_px": self.spatial_error_px, "iou": self.iou,
        }


@dataclass
class EventMatching:
    matches: Sequence[EventMatch]
    unmatched_predictions: Sequence[int]
    unmatched_truths: Sequence[int]


def pixel_metrics(probability: np.ndarray, target: np.ndarray, scorable: Optional[np.ndarray] = None, threshold: float = 0.5) -> Dict[str, float]:
    score = np.asarray(probability, dtype=np.float64)
    truth = np.asarray(target, dtype=bool)
    if score.shape != truth.shape:
        raise ValueError("Pixel score and target shapes differ")
    mask = np.ones(truth.shape, dtype=bool) if scorable is None else np.asarray(scorable, dtype=bool)
    if mask.shape != truth.shape or not np.any(mask):
        raise ValueError("Pixel metrics require at least one scorable pixel")
    score = score[mask]
    truth = truth[mask]
    predicted = score >= threshold
    tp = int(np.logical_and(predicted, truth).sum())
    fp = int(np.logical_and(predicted, ~truth).sum())
    fn = int(np.logical_and(~predicted, truth).sum())
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    order = np.argsort(-score, kind="mergesort")
    sorted_truth = truth[order].astype(np.int64)
    cumulative_tp = np.cumsum(sorted_truth)
    cumulative_fp = np.cumsum(1 - sorted_truth)
    total_positive = int(sorted_truth.sum())
    if total_positive:
        recalls = cumulative_tp / total_positive
        precisions = cumulative_tp / np.maximum(1, cumulative_tp + cumulative_fp)
        previous = np.concatenate(([0.0], recalls[:-1]))
        pr_auc = float(np.sum((recalls - previous) * precisions))
    else:
        pr_auc = 1.0 if not np.any(score >= threshold) else 0.0
    megapixels = mask.sum() / 1_000_000.0
    return {
        "tp_pixels": tp, "fp_pixels": fp, "fn_pixels": fn,
        "precision": precision, "recall": recall, "f1": f1, "dice": f1,
        "iou": iou, "pr_auc": pr_auc,
        "false_positive_pixels_per_megapixel": fp / megapixels,
        "scorable_pixels": int(mask.sum()),
    }


def _event_mask(labels: np.ndarray, event: Any) -> np.ndarray:
    plane = int(event.transition_index)
    label_id = int(event.label_id)
    return np.asarray(labels[plane] == label_id, dtype=bool)


def _spatial_distance(first: np.ndarray, second: np.ndarray) -> float:
    if np.any(np.logical_and(first, second)):
        return 0.0
    if not np.any(first) or not np.any(second):
        return float("inf")
    distance_to_second = ndimage.distance_transform_edt(~second)
    return float(distance_to_second[first].min())


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    intersection = int(np.logical_and(first, second).sum())
    union = int(np.logical_or(first, second).sum())
    return intersection / union if union else 1.0


def match_events(
    predictions: Sequence[Any],
    prediction_labels: np.ndarray,
    truths: Sequence[Any],
    truth_labels: np.ndarray,
    config: Optional[EvaluationConfig] = None,
) -> EventMatching:
    settings = config or EvaluationConfig()
    predictions = list(predictions)
    truths = list(truths)
    if not predictions or not truths:
        return EventMatching([], list(range(len(predictions))), list(range(len(truths))))
    costs = np.full((len(predictions), len(truths)), np.inf, dtype=np.float64)
    details: Dict[Tuple[int, int], Tuple[int, float, float]] = {}
    prediction_masks = [_event_mask(prediction_labels, event) for event in predictions]
    truth_masks = [_event_mask(truth_labels, event) for event in truths]
    for pred_index, prediction in enumerate(predictions):
        for truth_index, truth in enumerate(truths):
            temporal = abs(int(prediction.transition_index) - int(truth.transition_index))
            if temporal > settings.temporal_tolerance_frames:
                continue
            spatial = _spatial_distance(prediction_masks[pred_index], truth_masks[truth_index])
            if spatial > settings.spatial_tolerance_px:
                continue
            overlap = _iou(prediction_masks[pred_index], truth_masks[truth_index])
            time_scale = max(1, settings.temporal_tolerance_frames)
            space_scale = max(1.0, settings.spatial_tolerance_px)
            tie = 1e-9 * (pred_index * max(1, len(truths)) + truth_index)
            costs[pred_index, truth_index] = temporal / time_scale + spatial / space_scale + (1 - overlap) * 1e-3 + tie
            details[(pred_index, truth_index)] = (temporal, spatial, overlap)
    finite = np.isfinite(costs)
    if not finite.any():
        return EventMatching([], list(range(len(predictions))), list(range(len(truths))))
    working = costs.copy()
    sentinel = float(np.nanmax(working[finite]) + 1e6)
    working[~finite] = sentinel
    rows, columns = linear_sum_assignment(working)
    matches = []
    matched_predictions, matched_truths = set(), set()
    for pred_index, truth_index in zip(rows, columns):
        if not np.isfinite(costs[pred_index, truth_index]):
            continue
        temporal, spatial, overlap = details[(int(pred_index), int(truth_index))]
        matches.append(EventMatch(int(pred_index), int(truth_index), temporal, spatial, overlap))
        matched_predictions.add(int(pred_index))
        matched_truths.add(int(truth_index))
    matches.sort(key=lambda item: (item.truth_index, item.prediction_index))
    return EventMatching(
        matches,
        [index for index in range(len(predictions)) if index not in matched_predictions],
        [index for index in range(len(truths)) if index not in matched_truths],
    )


def event_metrics(matching: EventMatching) -> Dict[str, float]:
    tp = len(matching.matches)
    fp = len(matching.unmatched_predictions)
    fn = len(matching.unmatched_truths)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    spatial = [item.spatial_error_px for item in matching.matches]
    temporal = [item.temporal_error_frames for item in matching.matches]
    return {
        "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
        "mean_spatial_error_px": float(np.mean(spatial)) if spatial else None,
        "median_spatial_error_px": float(np.median(spatial)) if spatial else None,
        "mean_onset_error_frames": float(np.mean(temporal)) if temporal else None,
    }


def prepare_component_truth(
    truth_mask: np.ndarray,
    spatial_tolerance_px: float,
    connectivity: int = 2,
) -> Dict[str, Any]:
    """Precompute compact local tolerance neighborhoods for repeated threshold evaluation."""
    truth = np.asarray(truth_mask, dtype=bool)
    if truth.ndim != 2:
        raise ValueError("Component truth mask must be two-dimensional")
    if spatial_tolerance_px < 0:
        raise ValueError("spatial_tolerance_px must be nonnegative")
    truth_labels, truth_count = measure.label(
        truth, connectivity=connectivity, return_num=True
    )
    margin = int(np.ceil(spatial_tolerance_px))
    rows, columns = truth.shape
    neighborhoods = []
    for region in measure.regionprops(truth_labels):
        min_row, min_column, max_row, max_column = region.bbox
        top, left = max(0, min_row - margin), max(0, min_column - margin)
        bottom, right = min(rows, max_row + margin), min(columns, max_column + margin)
        component = truth_labels[top:bottom, left:right] == region.label
        eligible = (
            component
            if spatial_tolerance_px == 0
            else ndimage.distance_transform_edt(~component) <= spatial_tolerance_px
        )
        neighborhoods.append((top, bottom, left, right, eligible))
    return {
        "shape": truth.shape,
        "spatial_tolerance_px": float(spatial_tolerance_px),
        "connectivity": int(connectivity),
        "truth_count": int(truth_count),
        "neighborhoods": neighborhoods,
    }


def component_event_metrics(
    prediction_mask: np.ndarray,
    truth_mask: np.ndarray,
    spatial_tolerance_px: float,
    connectivity: int = 2,
    prepared_truth: Optional[Mapping[str, Any]] = None,
) -> Dict[str, float]:
    """Count same-transition component matches without materializing every component mask pair."""
    predicted = np.asarray(prediction_mask, dtype=bool)
    truth = np.asarray(truth_mask, dtype=bool)
    if predicted.ndim != 2 or predicted.shape != truth.shape:
        raise ValueError("Component event masks must be aligned two-dimensional arrays")
    prepared = dict(prepared_truth or prepare_component_truth(
        truth, spatial_tolerance_px, connectivity
    ))
    if (
        tuple(prepared.get("shape", ())) != truth.shape
        or float(prepared.get("spatial_tolerance_px", -1)) != float(spatial_tolerance_px)
        or int(prepared.get("connectivity", -1)) != int(connectivity)
    ):
        raise ValueError("Prepared component truth does not match the requested grid or tolerance")
    predicted_labels, prediction_count = measure.label(
        predicted, connectivity=connectivity, return_num=True
    )
    truth_count = int(prepared["truth_count"])
    if not prediction_count or not truth_count:
        tp = 0
    else:
        rows = []
        columns = []
        for truth_index, neighborhood in enumerate(prepared["neighborhoods"]):
            top, bottom, left, right, eligible_region = neighborhood
            local_predictions = predicted_labels[top:bottom, left:right]
            candidates = np.unique(local_predictions[eligible_region])
            for prediction_index in candidates[candidates > 0]:
                rows.append(int(prediction_index) - 1)
                columns.append(truth_index)
        if rows:
            graph = coo_matrix(
                (np.ones(len(rows), dtype=np.int8), (rows, columns)),
                shape=(prediction_count, truth_count),
            ).tocsr()
            matching = maximum_bipartite_matching(graph, perm_type="column")
            tp = int(np.count_nonzero(matching >= 0))
        else:
            tp = 0
    fp = int(prediction_count - tp)
    fn = int(truth_count - tp)
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def event_average_precision(predictions: Sequence[Any], prediction_labels: np.ndarray, truths: Sequence[Any], truth_labels: np.ndarray, config: Optional[EvaluationConfig] = None) -> float:
    ordered = sorted(predictions, key=lambda event: (-float(event.confidence), str(event.event_id)))
    if not truths:
        return 1.0 if not ordered else 0.0
    precisions, recalls = [], []
    for count in range(1, len(ordered) + 1):
        result = event_metrics(match_events(ordered[:count], prediction_labels, truths, truth_labels, config))
        precisions.append(result["precision"])
        recalls.append(result["recall"])
    if not precisions:
        return 0.0
    precisions = np.asarray(precisions)
    recalls = np.asarray(recalls)
    envelope = np.maximum.accumulate(precisions[::-1])[::-1]
    previous = np.concatenate(([0.0], recalls[:-1]))
    return float(np.sum(np.maximum(0, recalls - previous) * envelope))


def calibration_metrics(confidences: Sequence[float], outcomes: Sequence[bool], bins: int = 10) -> Dict[str, float]:
    score = np.asarray(confidences, dtype=np.float64)
    truth = np.asarray(outcomes, dtype=np.float64)
    if score.size != truth.size:
        raise ValueError("Calibration scores and outcomes differ in length")
    if not score.size:
        return {"brier": None, "expected_calibration_error": None, "count": 0}
    brier = float(np.mean((score - truth) ** 2))
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for index in range(bins):
        selected = (score >= edges[index]) & (score <= edges[index + 1] if index == bins - 1 else score < edges[index + 1])
        if np.any(selected):
            ece += selected.mean() * abs(float(score[selected].mean()) - float(truth[selected].mean()))
    return {"brier": brier, "expected_calibration_error": float(ece), "count": int(score.size)}
