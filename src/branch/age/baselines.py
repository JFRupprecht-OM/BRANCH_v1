"""Explicit mask-propagation baselines for Branch.Age."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy import ndimage

from .contracts import MAX_AGE_FRAMES
from .metrics import compute_age_metrics


@dataclass
class PropagationResult:
    age_frames: np.ndarray
    validity_mask: np.ndarray
    capped_mask: np.ndarray
    left_censored_mask: np.ndarray
    source_frame_indices: np.ndarray
    profile: str


def fixed_pixel_propagation(mask_stack: np.ndarray, frame_indices: Optional[Sequence[int]] = None) -> PropagationResult:
    masks = np.asarray(mask_stack, dtype=bool)
    if masks.ndim != 3 or masks.shape[0] < 1:
        raise ValueError("Propagation masks must have shape [T,Y,X]")
    indices = np.arange(masks.shape[0], dtype=np.int64) if frame_indices is None else np.asarray(frame_indices, dtype=np.int64)
    if indices.shape != (masks.shape[0],) or (indices.size > 1 and np.any(np.diff(indices) != 1)):
        raise ValueError("Propagation frame indices must be contiguous and match masks")
    age = np.zeros(masks.shape, dtype=np.float32)
    capped = np.zeros(masks.shape, dtype=bool)
    left_censored = np.zeros(masks.shape, dtype=bool)
    left_censored[0] = masks[0]
    for time in range(1, masks.shape[0]):
        persistent = masks[time] & masks[time - 1]
        newborn = masks[time] & ~masks[time - 1]
        age[time, persistent] = np.minimum(age[time - 1, persistent] + 1, MAX_AGE_FRAMES)
        capped[time, persistent] = capped[time - 1, persistent] | (age[time, persistent] >= MAX_AGE_FRAMES)
        left_censored[time, persistent] = left_censored[time - 1, persistent]
        age[time, newborn] = 0
    return PropagationResult(
        age, masks, capped & masks, left_censored & masks, indices, "fixed_pixel_v1"
    )


def translation_assisted_propagation(
    mask_stack: np.ndarray,
    shifts_rc: np.ndarray,
    frame_indices: Optional[Sequence[int]] = None,
) -> PropagationResult:
    masks = np.asarray(mask_stack, dtype=bool)
    shifts = np.asarray(shifts_rc, dtype=np.float64)
    if shifts.shape != (max(0, masks.shape[0] - 1), 2):
        raise ValueError("shifts_rc must have shape [T-1,2]")
    indices = np.arange(masks.shape[0], dtype=np.int64) if frame_indices is None else np.asarray(frame_indices, dtype=np.int64)
    if indices.shape != (masks.shape[0],) or (indices.size > 1 and np.any(np.diff(indices) != 1)):
        raise ValueError("Propagation frame indices must be contiguous and match masks")
    age = np.zeros(masks.shape, dtype=np.float32)
    capped = np.zeros(masks.shape, dtype=bool)
    left_censored = np.zeros(masks.shape, dtype=bool)
    left_censored[0] = masks[0]
    for time in range(1, masks.shape[0]):
        previous_support = ndimage.shift(
            masks[time - 1].astype(np.uint8), shifts[time - 1], order=0, mode="constant", cval=0
        ).astype(bool)
        previous_age = ndimage.shift(
            age[time - 1], shifts[time - 1], order=0, mode="constant", cval=0
        )
        previous_capped = ndimage.shift(
            capped[time - 1].astype(np.uint8), shifts[time - 1], order=0, mode="constant", cval=0
        ).astype(bool)
        persistent = masks[time] & previous_support
        newborn = masks[time] & ~previous_support
        age[time, persistent] = np.minimum(previous_age[persistent] + 1, MAX_AGE_FRAMES)
        capped[time, persistent] = previous_capped[persistent] | (age[time, persistent] >= MAX_AGE_FRAMES)
        shifted_left_censored = ndimage.shift(
            left_censored[time - 1].astype(np.uint8),
            shifts[time - 1],
            order=0,
            mode="constant",
            cval=0,
        ).astype(bool)
        left_censored[time, persistent] = shifted_left_censored[persistent]
        age[time, newborn] = 0
    return PropagationResult(
        age,
        masks,
        capped & masks,
        left_censored & masks,
        indices,
        "translation_assisted_v1",
    )


def unavailable_baseline(reason: str, required_inputs: Sequence[str]) -> Dict[str, Any]:
    if not reason:
        raise ValueError("Unavailable baseline reason must be non-empty")
    return {
        "status": "unavailable",
        "reason": reason,
        "required_inputs": list(required_inputs),
        "metrics": None,
    }

def marginal_age_from_counts(
    counts: Sequence[int],
    *,
    first_category: float = 0.0,
) -> float:
    values = np.asarray(counts, dtype=np.float64)
    if values.ndim != 1 or values.size < 1 or not np.all(np.isfinite(values)):
        raise ValueError("Marginal AGE counts must be a finite one-dimensional sequence")
    if np.any(values < 0) or values.sum() <= 0:
        raise ValueError("Marginal AGE counts must be nonnegative with positive total")
    categories = np.arange(values.size, dtype=np.float64) + float(first_category)
    index = int(np.searchsorted(np.cumsum(values), values.sum() / 2.0, side="left"))
    return float(categories[min(index, categories.size - 1)])


def evaluate_training_marginal_baseline(
    training_counts: Sequence[int],
    truth_age: np.ndarray,
    validity: np.ndarray,
    *,
    first_category: float = 0.0,
) -> Dict[str, Any]:
    truth = np.asarray(truth_age, dtype=np.float64)
    valid = np.asarray(validity, dtype=bool)
    if truth.shape != valid.shape:
        raise ValueError("Marginal AGE baseline truth and validity must match")
    value = marginal_age_from_counts(training_counts, first_category=first_category)
    prediction = np.full(truth.shape, value, dtype=np.float64)
    return {
        "profile": "training_marginal_median_v1",
        "training_only": True,
        "constant_age": value,
        "metrics": compute_age_metrics(truth, prediction, valid),
    }
