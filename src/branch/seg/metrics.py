"""Reference segmentation metrics and manuscript-defined topology metrics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt, label
from skimage import measure


def probability_dice(prediction: np.ndarray, target: np.ndarray) -> float:
    """Soft Dice coefficient used by the reference SEG tester."""
    prediction, target = np.asarray(prediction), np.asarray(target)
    return float(2 * np.sum(prediction * target) / (np.sum(prediction) + np.sum(target) + 1e-7))


def _object_counts(binary_prediction: np.ndarray, target: np.ndarray, min_size: int):
    target_labels, target_count = measure.label(target > 0, return_num=True)
    prediction_labels, prediction_count = measure.label(binary_prediction, return_num=True)
    properties = measure.regionprops(prediction_labels)
    retained = [index + 1 for index in range(prediction_count) if properties[index].area > min_size]
    prediction_labels[~np.isin(prediction_labels, retained)] = 0
    true_positive = false_negative = 0
    for target_index in range(1, target_count + 1):
        labels, counts = np.unique(prediction_labels[target_labels == target_index], return_counts=True)
        keep = labels != 0
        labels, counts = labels[keep], counts[keep]
        if not len(labels):
            false_negative += 1
            continue
        selected = labels[int(np.argmax(counts))]
        prediction_labels[prediction_labels == selected] = 0
        true_positive += 1
    _, false_positive = measure.label(prediction_labels, return_num=True)
    return int(true_positive), int(false_positive), int(false_negative)


def segmentation_metrics(
    predictions: Iterable[np.ndarray],
    targets: Iterable[np.ndarray],
    thresholds: Sequence[float] = tuple(np.arange(0.1, 1.0, 0.1)),
    min_size: int = 8,
) -> dict:
    """Compute the existing soft Dice, threshold Dice, and object metrics."""
    predictions, targets = tuple(predictions), tuple(targets)
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("predictions and targets must contain the same non-zero number of arrays")
    soft_dice = [probability_dice(prediction, target) for prediction, target in zip(predictions, targets)]
    area_dice, totals = [], []
    for threshold in thresholds:
        scores, tp, fp, fn = [], 0, 0, 0
        for prediction, target in zip(predictions, targets):
            binary = np.asarray(prediction) > threshold
            scores.append(probability_dice(binary, np.asarray(target) > 0))
            counts = _object_counts(binary.copy(), np.asarray(target) > 0, min_size)
            tp += counts[0]
            fp += counts[1]
            fn += counts[2]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        area_dice.append(float(np.mean(scores)))
        totals.append((tp, fp, fn, precision, recall, f1))
    return {
        "num_imgs": len(predictions),
        "thresholds": [float(value) for value in thresholds],
        "dice_loss": float(np.mean(soft_dice)),  # historical output name denotes a score
        "area_IOU": area_dice,  # historical output name also denotes a Dice score
        "TP": [row[0] for row in totals],
        "FP": [row[1] for row in totals],
        "FN": [row[2] for row in totals],
        "precision": [row[3] for row in totals],
        "recall": [row[4] for row in totals],
        "f1": [row[5] for row in totals],
    }


@dataclass(frozen=True)
class TopologyMetrics:
    prop_rejected: float
    prop_disconnected: float
    prop_disconnected_total: float
    probe_count: int
    pair_count: int
    rejected_count: int
    disconnected_count: int
    disconnected_total_count: int

    @property
    def p_r(self) -> float:
        return self.prop_rejected

    @property
    def p_ad(self) -> float:
        return self.prop_disconnected_total

    def as_dict(self, aliases: bool = True) -> dict:
        result = asdict(self)
        if aliases:
            result.update({"p_r": self.p_r, "p_ad": self.p_ad})
        return result


def topology_metrics(
    ground_truths: Mapping[str, np.ndarray],
    predictions: Mapping[str, np.ndarray],
    probe_points: Mapping[str, Sequence[Sequence[int]]],
    rejection_distance: float = 5.0,
) -> TopologyMetrics:
    """Evaluate fixed probes on binary skeleton predictions.

    Eight-neighbour components and Euclidean nearest-pixel projection reproduce
    the packaged BRANCH.Seg artifact.  ``prop_disconnected`` retains the
    artifact's denominator (all within-case pairs minus rejected probe count),
    while ``prop_disconnected_total`` is manuscript ``p_ad`` and counts pairs
    containing a rejected probe as disconnected.
    """
    keys = set(probe_points)
    if keys != set(ground_truths) or keys != set(predictions):
        raise ValueError("ground truths, predictions, and probe points must have identical keys")
    structure = np.ones((3, 3), dtype=np.uint8)
    probe_count = pair_count = rejected_count = 0
    disconnected_count = disconnected_total_count = 0
    for key in sorted(keys):
        ground_truth = np.asarray(ground_truths[key]) > 0
        prediction = np.asarray(predictions[key]) > 0
        if ground_truth.ndim != 2 or prediction.shape != ground_truth.shape:
            raise ValueError(f"Topology arrays for {key!r} must be matching 2D images")
        points = np.asarray(probe_points[key], dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"Probe points for {key!r} must have shape N,2")
        if not len(points):
            continue
        if np.any(points < 0) or np.any(points[:, 0] >= ground_truth.shape[0]) or np.any(points[:, 1] >= ground_truth.shape[1]):
            raise ValueError(f"Probe points for {key!r} fall outside image bounds")
        if not np.all(ground_truth[points[:, 0], points[:, 1]]):
            raise ValueError(f"Probe points for {key!r} must lie on the ground-truth mask")
        probe_count += len(points)
        pair_count += math.comb(len(points), 2)
        if prediction.any():
            distances, nearest = distance_transform_edt(~prediction, return_indices=True)
            point_distances = distances[points[:, 0], points[:, 1]]
            projected = np.stack(
                [nearest[0, points[:, 0], points[:, 1]], nearest[1, points[:, 0], points[:, 1]]],
                axis=1,
            )
        else:
            point_distances = np.full(len(points), np.inf)
            projected = points.copy()
        accepted = point_distances <= rejection_distance
        rejected_count += int(np.count_nonzero(~accepted))
        ground_labels, _ = label(ground_truth, structure=structure)
        prediction_labels, _ = label(prediction, structure=structure)
        point_ground_labels = ground_labels[points[:, 0], points[:, 1]]
        point_prediction_labels = prediction_labels[projected[:, 0], projected[:, 1]]
        for component in np.unique(point_ground_labels):
            selected = point_ground_labels == component
            component_size = int(np.count_nonzero(selected))
            accepted_selected = selected & accepted
            accepted_size = int(np.count_nonzero(accepted_selected))
            projected_labels = point_prediction_labels[accepted_selected]
            connected_pairs = sum(
                math.comb(int(np.count_nonzero(projected_labels == predicted_component)), 2)
                for predicted_component in np.unique(projected_labels)
                if predicted_component != 0
            )
            disconnected_count += math.comb(accepted_size, 2) - connected_pairs
            disconnected_total_count += math.comb(component_size, 2) - connected_pairs
    disconnected_denominator = pair_count - rejected_count
    return TopologyMetrics(
        prop_rejected=rejected_count / probe_count if probe_count else 0.0,
        prop_disconnected=disconnected_count / disconnected_denominator if disconnected_denominator else 0.0,
        prop_disconnected_total=disconnected_total_count / pair_count if pair_count else 0.0,
        probe_count=probe_count,
        pair_count=pair_count,
        rejected_count=rejected_count,
        disconnected_count=disconnected_count,
        disconnected_total_count=disconnected_total_count,
    )
