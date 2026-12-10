"""Headless, coordinate-safe visualization for Branch.Bud results."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import tifffile

from .contracts import BudResult

PathLike = Union[str, Path]


def _display_plane(array: np.ndarray) -> np.ndarray:
    value = np.asarray(array, dtype=np.float32)
    low, high = np.percentile(value, (1.0, 99.8))
    if high <= low:
        return np.zeros(value.shape, dtype=np.float32)
    return np.clip((value - low) / (high - low), 0, 1)


def create_overlay(frames: np.ndarray, result: BudResult, transition_index: int) -> np.ndarray:
    values = np.asarray(frames)
    if values.ndim != 3 or values.shape[0] != result.metadata.frame_count:
        raise ValueError("Visualization frames are not aligned to the result")
    if transition_index < 0 or transition_index >= result.probability.shape[0]:
        raise ValueError("transition_index is outside the result")
    previous = _display_plane(values[transition_index])
    current = _display_plane(values[transition_index + 1])
    probability = result.probability[transition_index]
    labels = result.event_labels[transition_index] > 0
    panel_previous = np.stack((previous,) * 3, axis=-1)
    panel_current = np.stack((current,) * 3, axis=-1)
    panel_probability = np.stack((current, current * (1 - probability), current * (1 - probability)), axis=-1)
    panel_events = panel_current.copy()
    panel_events[labels] = np.array((0.0, 1.0, 0.0), dtype=np.float32)
    return np.concatenate((panel_previous, panel_current, panel_probability, panel_events), axis=1)


def write_overlay(path: PathLike, frames: np.ndarray, result: BudResult, transition_index: int = 0) -> Path:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    image = np.round(create_overlay(frames, result, transition_index) * 255).astype(np.uint8)
    tifffile.imwrite(str(target), image, photometric="rgb")
    return target
