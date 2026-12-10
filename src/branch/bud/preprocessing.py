"""Frame validation, shared temporal normalization, and optional registration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from .config import PreprocessingConfig


@dataclass
class PreprocessedSequence:
    pairs: np.ndarray
    shifts_rc: List[Tuple[float, float]]
    normalization_records: List[Dict[str, Any]]
    warnings: List[str]


def validate_frames(frames: np.ndarray, expected_count: int = None) -> np.ndarray:
    array = np.asarray(frames)
    if array.ndim != 3:
        raise ValueError(f"Branch.Bud frames must have shape [T,Y,X], got {array.shape}")
    if array.shape[0] < 2:
        raise ValueError("Branch.Bud requires at least two consecutive frames")
    if expected_count is not None and array.shape[0] != expected_count:
        raise ValueError(f"Image has {array.shape[0]} frames but metadata describes {expected_count}")
    if min(array.shape[1:]) < 2:
        raise ValueError("Spatial dimensions must each contain at least two pixels")
    if array.dtype.kind not in "buif":
        raise ValueError(f"Unsupported image dtype {array.dtype}")
    if not np.all(np.isfinite(array)):
        raise ValueError("Input frames contain NaN or infinity")
    return np.asarray(array, dtype=np.float32)


def normalize_pair(pair: np.ndarray, config: PreprocessingConfig) -> Tuple[np.ndarray, Dict[str, Any]]:
    value = np.asarray(pair, dtype=np.float32)
    if value.shape[0] != 2:
        raise ValueError(f"A temporal pair must have two channels, got {value.shape}")
    if config.normalization == "none":
        return value.copy(), {"method": "none"}
    if config.normalization == "uint8_legacy":
        return value / np.float32(255.0), {"method": "uint8_legacy", "scale": 255.0}
    low = float(np.percentile(value, config.percentile_low))
    high = float(np.percentile(value, config.percentile_high))
    span = high - low
    if span <= config.epsilon:
        return np.zeros_like(value), {
            "method": "pooled_percentile",
            "low": low,
            "high": high,
            "constant": True,
        }
    normalized = np.clip((value - low) / span, 0.0, 1.0).astype(np.float32, copy=False)
    return normalized, {
        "method": "pooled_percentile",
        "percentile_low": config.percentile_low,
        "percentile_high": config.percentile_high,
        "low": low,
        "high": high,
        "constant": False,
    }


def _registered_pair(pair: np.ndarray, config: PreprocessingConfig) -> Tuple[np.ndarray, Tuple[float, float], str]:
    if config.registration == "none":
        return pair, (0.0, 0.0), ""
    shift, error, _ = phase_cross_correlation(pair[0], pair[1], upsample_factor=10)
    shift_rc = (float(shift[0]), float(shift[1]))
    magnitude = float(np.hypot(*shift_rc))
    if magnitude > config.registration_max_shift_px:
        return pair, shift_rc, f"registration_limit_exceeded:{magnitude:.3f}"
    result = pair.copy()
    result[1] = ndimage.shift(pair[1], shift=shift_rc, order=1, mode="nearest", prefilter=False)
    warning = "" if np.isfinite(error) else "registration_quality_unavailable"
    return result, shift_rc, warning


def preprocess_sequence(frames: np.ndarray, config: PreprocessingConfig, expected_count: int = None) -> PreprocessedSequence:
    array = validate_frames(frames, expected_count=expected_count)
    pairs = []
    shifts = []
    records = []
    warnings = []
    for index in range(array.shape[0] - 1):
        pair = np.stack((array[index], array[index + 1]), axis=0)
        normalized, record = normalize_pair(pair, config)
        registered, shift_rc, warning = _registered_pair(normalized, config)
        pairs.append(registered)
        shifts.append(shift_rc)
        record = dict(record)
        record["transition_index"] = index
        record["registration_shift_rc"] = list(shift_rc)
        records.append(record)
        if warning:
            warnings.append(f"transition_{index}:{warning}")
    return PreprocessedSequence(np.stack(pairs).astype(np.float32), shifts, records, warnings)


def inverse_map_probability(probability: np.ndarray, shift_rc: Sequence[float]) -> np.ndarray:
    """Map a registered probability plane back to the original later-frame grid."""
    if not any(abs(float(value)) > 1e-12 for value in shift_rc):
        return np.asarray(probability, dtype=np.float32)
    return ndimage.shift(
        np.asarray(probability, dtype=np.float32),
        shift=(-float(shift_rc[0]), -float(shift_rc[1])),
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    ).astype(np.float32)


def pad_to_stride(array: np.ndarray, stride: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    rows, columns = array.shape[-2:]
    pad_rows = (-rows) % stride
    pad_columns = (-columns) % stride
    if not pad_rows and not pad_columns:
        return array, (0, 0)
    mode = "reflect" if rows > 1 and columns > 1 else "edge"
    padded = np.pad(array, ((0, 0), (0, 0), (0, pad_rows), (0, pad_columns)), mode=mode)
    return padded, (pad_rows, pad_columns)
