"""Checkpoint-locked preprocessing and spatial utilities for Branch.Age."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from .config import PreprocessingConfig
from .contracts import TEMPORAL_HISTORY


def validate_window(window: np.ndarray) -> np.ndarray:
    values = np.asarray(window)
    if values.ndim != 3 or values.shape[0] != TEMPORAL_HISTORY:
        raise ValueError(
            f"Branch.Age window must have shape [{TEMPORAL_HISTORY},Y,X], got {values.shape}"
        )
    if values.dtype.kind not in "uif":
        raise ValueError("Branch.Age input must contain real numeric values")
    if not np.all(np.isfinite(values)):
        raise ValueError("Branch.Age input contains NaN or infinite values")
    return values


def legacy_window_max(window: np.ndarray, config: PreprocessingConfig | None = None) -> np.ndarray:
    """Reproduce the locked two-step AGE normalization in float32.

    The order is intentionally ``float32 -> /255 -> /(max + 1e-10)``. The
    epsilon is in the already-divided units and must not be moved into raw units.
    """

    settings = PreprocessingConfig() if config is None else config
    if settings.profile != "legacy_window_max_v1":
        raise ValueError(f"Unsupported AGE preprocessing profile {settings.profile!r}")
    values = validate_window(window).astype(np.float32, copy=True)
    values = values / 255.0
    maximum = np.max(values)
    values = values / (maximum + settings.epsilon)
    if not np.all(np.isfinite(values)):
        raise ValueError("AGE normalization produced non-finite values")
    return np.ascontiguousarray(values, dtype=np.float32)


def legacy_data_treatment(window: np.ndarray) -> np.ndarray:
    """Reproduce the historical float64 ``data_treatment`` normalization of one window.

    The expression is ``x = x / 255.0`` then ``x = x / (np.max(x) + 1e-10)``, evaluated
    as NumPy promotes the input (uint8 and float64 windows compute in float64). It is
    used only by the historical runtime ``historical_train_bn_b1_v1``; the locked
    ``legacy_window_max`` contract is unchanged. For uint8 windows a 256-entry float64
    table applies the same two divisions to every possible value, so the result is
    bitwise identical.
    """

    values = validate_window(window)
    if values.dtype == np.uint8:
        denominator = (np.float64(values.max()) / 255.0) + 1e-10
        table = (np.arange(256, dtype=np.float64) / 255.0) / denominator
        result = table[values]
    else:
        result = values / 255.0
        result = result / (np.max(result) + 1e-10)
    if not np.all(np.isfinite(result)):
        raise ValueError("AGE historical normalization produced non-finite values")
    return np.ascontiguousarray(result)


def legacy_crop_with_window_max(
    crop: np.ndarray,
    full_window_raw_max: float,
    config: PreprocessingConfig | None = None,
) -> np.ndarray:
    """Normalize a crop using the maximum of its complete source window."""

    settings = PreprocessingConfig() if config is None else config
    values = validate_window(crop).astype(np.float32, copy=True)
    maximum = float(full_window_raw_max)
    if not np.isfinite(maximum) or maximum < 0:
        raise ValueError("full_window_raw_max must be finite and nonnegative")
    values = values / 255.0
    denominator = np.float32(maximum) / 255.0 + settings.epsilon
    values = values / denominator
    if not np.all(np.isfinite(values)):
        raise ValueError("AGE crop normalization produced non-finite values")
    return np.ascontiguousarray(values, dtype=np.float32)


def pad_spatial(array: np.ndarray, minimum_shape: Sequence[int], mode: str = "reflect") -> Tuple[np.ndarray, Tuple[int, int]]:
    values = np.asarray(array)
    if values.ndim < 2 or len(minimum_shape) != 2:
        raise ValueError("pad_spatial expects an array with spatial axes and a two-value minimum")
    rows, columns = values.shape[-2:]
    target_rows = max(rows, int(minimum_shape[0]))
    target_columns = max(columns, int(minimum_shape[1]))
    pad_rows, pad_columns = target_rows - rows, target_columns - columns
    if not pad_rows and not pad_columns:
        return values, (0, 0)
    selected_mode = mode
    if mode == "reflect" and (rows <= 1 or columns <= 1 or pad_rows >= rows or pad_columns >= columns):
        selected_mode = "edge"
    padding = [(0, 0)] * values.ndim
    padding[-2] = (0, pad_rows)
    padding[-1] = (0, pad_columns)
    return np.pad(values, padding, mode=selected_mode), (pad_rows, pad_columns)
