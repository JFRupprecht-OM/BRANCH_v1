"""The overall-dynamics picture of supplementary Movie S9 (repository id S10).

One RGB frame per AGE plane, in the locked S10 z-order: the grey membrane; the
local branch age in viridis, semi-transparent over the SEG membrane mask; the
tracked branch bases as hollow orange diamonds; the tracked tips as their white
numeric track ids on a black halo (no tip marker); and the BUD events as magenta
outlines held for five frames, three opaque and two fading.

The S10 functions below were moved verbatim from
``tools/supplementary_movies/render.py`` (owner decision, 2026-10-30), which now
re-exports them, so the supplementary-movie tool and the napari BRANCH.TOT dock
draw the same pixels. :func:`render_overall_dynamics_frames` is the same drawing
for any subset of the four stages; with all four it equals
:func:`render_s10_frames` plane for plane.

Pure numpy and ``scipy.ndimage``: no torch, no model, no file I/O, no GUI. The
TRACK, BUD and AGE results are duck-typed (``track_table(kind)``; ``events`` and
``event_labels``; ``age_frames``, ``validity_mask``, ``confidence_map``,
``source_frame_indices`` and ``metadata.frame_indices``), so this module imports
none of those packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from branch.age.visualization import (
    AGE_COLORMAP_ID,
    AGE_MEMBRANE_COMPOSITE_PROFILE,
    VIRIDIS_RGB_U8_SHA256,
    compose_age_membrane_rgb,
    membrane_grey_u8,
)


#: Version of the drawing below; recorded with every saved picture.
OVERALL_DYNAMICS_PROFILE = "branch.presentation.overall-dynamics/v1"

#: Contrast percentiles of the grey membrane, over every frame of the loaded movie.
MEMBRANE_CONTRAST_PERCENTILES = (1.0, 99.8)

#: Maximum opacity of the AGE colour over the grey membrane (the S10 value).
AGE_OVERLAY_MAX_ALPHA = 0.32

#: Opacity of a BUD outline by frames since its onset: three opaque, two fading.
BUD_DISPLAY_SCHEDULE = (1.0, 1.0, 1.0, 0.67, 0.33)

#: Branch-base marker: a one-pixel hollow diamond, ``|dr| + |dc| == radius``.
BASE_MARKER_RADIUS = 3

#: Top-left corner of a tip's id label relative to the tip, ``(rows, columns)``.
TIP_LABEL_OFFSET = (-12, 5)

BASE_COLOR = np.array((230, 159, 0), dtype=np.float32)
BUD_COLOR = np.array((204, 121, 167), dtype=np.float32)

_DIGITS = {
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"),
    "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"),
    "9": ("111", "101", "111", "001", "111"),
}


class RenderingError(ValueError):
    """Input arrays or result records cannot be aligned without guessing."""


@dataclass(frozen=True)
class ContrastTransform:
    low: float
    high: float
    low_percentile: float = 1.0
    high_percentile: float = 99.8

    def __post_init__(self) -> None:
        if not np.isfinite(self.low) or not np.isfinite(self.high) or self.high <= self.low:
            raise RenderingError("Contrast limits must be finite and strictly increasing")

    def to_dict(self) -> Dict[str, float]:
        return {
            "low": float(self.low),
            "high": float(self.high),
            "low_percentile": float(self.low_percentile),
            "high_percentile": float(self.high_percentile),
        }


def contrast_transform(
    frames: np.ndarray,
    percentiles: Sequence[float] = (1.0, 99.8),
) -> ContrastTransform:
    values = np.asarray(frames)
    if values.ndim != 3 or values.size == 0:
        raise RenderingError(f"Membrane movie must be non-empty TYX, got {values.shape}")
    if len(percentiles) != 2:
        raise RenderingError("Exactly two contrast percentiles are required")
    low_p, high_p = (float(item) for item in percentiles)
    if not 0 <= low_p < high_p <= 100:
        raise RenderingError("Contrast percentiles must be increasing values in [0, 100]")
    low, high = (float(item) for item in np.percentile(values, (low_p, high_p)))
    if high <= low:
        high = low + 1.0
    return ContrastTransform(low, high, low_p, high_p)


def _blend(rgb: np.ndarray, mask: np.ndarray, color: np.ndarray, alpha: Any) -> None:
    selected = np.asarray(mask, dtype=bool)
    if selected.shape != rgb.shape[:2]:
        raise RenderingError("Overlay mask does not align to the membrane frame")
    if not np.any(selected):
        return
    opacity = np.asarray(alpha, dtype=np.float32)
    if opacity.ndim == 0:
        opacity = np.full(selected.shape, float(opacity), dtype=np.float32)
    if opacity.shape != selected.shape:
        raise RenderingError("Overlay alpha does not align to the membrane frame")
    opacity = np.clip(opacity[selected], 0.0, 1.0)[:, None]
    current = rgb[selected].astype(np.float32)
    rgb[selected] = np.round(current * (1.0 - opacity) + color * opacity).astype(np.uint8)


def bud_display_alpha(display_offset: int, schedule: Sequence[float]) -> float:
    offset = int(display_offset)
    if offset < 0 or offset >= len(schedule):
        return 0.0
    return float(schedule[offset])


def _component_ring(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    value = np.asarray(mask, dtype=bool)
    if not np.any(value):
        return value
    dilated = ndimage.binary_dilation(value, iterations=radius)
    eroded = ndimage.binary_erosion(value, iterations=1)
    return dilated & ~eroded


def blend_bud_events(
    rgb: np.ndarray,
    result: Any,
    source_frame: int,
    schedule: Sequence[float],
) -> np.ndarray:
    output = np.asarray(rgb).copy()
    for event in result.events:
        offset = int(source_frame) - int(event.onset_frame)
        alpha = bud_display_alpha(offset, schedule)
        if alpha <= 0:
            continue
        plane = int(event.extent_plane)
        label = int(event.extent_label)
        if not 0 <= plane < result.event_labels.shape[0]:
            raise RenderingError(f"Bud event {event.event_id} has an invalid extent plane")
        mask = np.asarray(result.event_labels[plane]) == label
        _blend(output, _component_ring(mask), BUD_COLOR, alpha)
    return output


def _clip_point(row: float, column: float, shape: Sequence[int]) -> Tuple[int, int]:
    height, width = int(shape[0]), int(shape[1])
    return (
        min(max(int(round(row)), 0), height - 1),
        min(max(int(round(column)), 0), width - 1),
    )


def _diamond_ring_mask(shape, center, radius=3):
    rows, columns = np.ogrid[: int(shape[0]), : int(shape[1])]
    distance = np.abs(rows - int(center[0])) + np.abs(columns - int(center[1]))
    return distance == int(radius)


def _digit_mask(text: str, scale: int = 2) -> np.ndarray:
    if not text or any(character not in _DIGITS for character in text):
        raise RenderingError("Track labels support non-negative numerical IDs only")
    glyphs = []
    for character in text:
        glyph = np.array([[cell == "1" for cell in row] for row in _DIGITS[character]], dtype=bool)
        glyphs.append(np.kron(glyph, np.ones((scale, scale), dtype=bool)))
    gap = np.zeros((5 * scale, scale), dtype=bool)
    parts = []
    for index, glyph in enumerate(glyphs):
        if index:
            parts.append(gap)
        parts.append(glyph)
    return np.concatenate(parts, axis=1)


def _draw_number(rgb: np.ndarray, value: int, row: int, column: int) -> None:
    glyph = _digit_mask(str(int(value)))
    height, width = glyph.shape
    row0 = min(max(int(row), 0), max(rgb.shape[0] - height, 0))
    column0 = min(max(int(column), 0), max(rgb.shape[1] - width, 0))
    view = rgb[row0:row0 + height, column0:column0 + width]
    glyph = glyph[:view.shape[0], :view.shape[1]]
    halo = ndimage.binary_dilation(glyph, iterations=1)
    view[halo] = np.array((0, 0, 0), dtype=np.uint8)
    view[glyph] = np.array((255, 255, 255), dtype=np.uint8)


def _trajectory_rows(result: Any, kind: str) -> Dict[int, list[Tuple[int, float, float]]]:
    grouped: Dict[int, list[Tuple[int, float, float]]] = {}
    for track_id, frame, row, column in np.asarray(result.track_table(kind), dtype=np.float64):
        grouped.setdefault(int(frame), []).append((int(track_id), float(row), float(column)))
    return grouped


def render_s10_frames(
    frames: np.ndarray,
    membrane_mask: np.ndarray,
    track_result: Any,
    bud_result: Any,
    age_result: Any,
    transform: ContrastTransform,
    *,
    age_max_alpha: float = 0.32,
    bud_schedule: Sequence[float] = (1.0, 1.0, 1.0, 0.67, 0.33),
    membrane_opacity: float = 1.0,
) -> Iterator[np.ndarray]:
    """Render the locked S10 z-order over Age-valid source frames.

    ``membrane_opacity`` dims the grey membrane under every layer (see
    ``compose_age_membrane_rgb``); the napari BRANCH.TOT dock keeps 1.0, the
    supplementary movie uses 0.5 since 2026-10-31.
    """
    movie = np.asarray(frames)
    segmentation = np.asarray(membrane_mask, dtype=bool)
    source_indices = np.asarray(age_result.source_frame_indices)
    metadata_indices = np.asarray(age_result.metadata.frame_indices)
    basis_rows = _trajectory_rows(track_result, 'basis')
    tip_rows = _trajectory_rows(track_result, 'tip')
    for output_index, source_frame in enumerate(source_indices):
        positions = np.where(metadata_indices == int(source_frame))[0]
        if positions.size != 1:
            raise RenderingError(f"S10 source frame {source_frame} is not unique")
        position = int(positions[0])
        rgb = compose_age_membrane_rgb(
            movie[position],
            (transform.low, transform.high),
            age_result.age_frames[output_index],
            age_result.validity_mask[output_index],
            age_result.confidence_map[output_index],
            segmentation[position],
            max_alpha=age_max_alpha,
            membrane_opacity=membrane_opacity,
        )
        for _track_id, row, column in basis_rows.get(position, []):
            center = _clip_point(row, column, rgb.shape[:2])
            marker = _diamond_ring_mask(rgb.shape[:2], center, radius=3)
            _blend(rgb, marker, BASE_COLOR, 1.0)
        for track_id, row, column in tip_rows.get(position, []):
            center = _clip_point(row, column, rgb.shape[:2])
            _draw_number(rgb, track_id, center[0] - 12, center[1] + 5)
        yield blend_bud_events(rgb, bud_result, int(source_frame), bud_schedule)


# --------------------------------------------------------------------------
# Any subset of the four stages (the napari BRANCH.TOT dock's tick boxes)
# --------------------------------------------------------------------------


def overall_dynamics_positions(
    frame_indices: Sequence[int],
    age_result: Any = None,
) -> List[Tuple[Optional[int], int]]:
    """``(AGE output index or None, local position)`` of each picture plane.

    With AGE the planes are the AGE planes, plane *j* drawn over the local frame
    whose absolute index is ``age_result.source_frame_indices[j]`` (frame
    ``63 + j`` of the processed range). Without AGE every frame is a plane.
    """
    indices = np.asarray(frame_indices, dtype=np.int64)
    if indices.ndim != 1 or indices.size == 0:
        raise RenderingError("frame_indices must give one absolute index per frame")
    if np.unique(indices).size != indices.size:
        raise RenderingError("frame_indices must be unique")
    if age_result is None:
        return [(None, position) for position in range(int(indices.size))]
    metadata_indices = np.asarray(age_result.metadata.frame_indices, dtype=np.int64)
    if not np.array_equal(metadata_indices, indices):
        raise RenderingError(
            "AGE metadata frame indices differ from the processed frames' indices"
        )
    planes: List[Tuple[Optional[int], int]] = []
    for output_index, source_frame in enumerate(np.asarray(age_result.source_frame_indices)):
        positions = np.where(indices == int(source_frame))[0]
        if positions.size != 1:
            raise RenderingError(f"AGE source frame {int(source_frame)} is not unique")
        planes.append((output_index, int(positions[0])))
    return planes


def render_overall_dynamics_frames(
    frames: np.ndarray,
    frame_indices: Sequence[int],
    transform: ContrastTransform,
    *,
    membrane_mask: Optional[np.ndarray] = None,
    track_result: Any = None,
    bud_result: Any = None,
    age_result: Any = None,
    age_max_alpha: float = AGE_OVERLAY_MAX_ALPHA,
    bud_schedule: Sequence[float] = BUD_DISPLAY_SCHEDULE,
) -> Iterator[np.ndarray]:
    """The S10 picture for whichever of TRACK, BUD and AGE were run, uint8 ``[Y, X, 3]``.

    ``frames`` and ``membrane_mask`` are the processed range ``[T, Y, X]``, and
    ``frame_indices`` its absolute frame numbers (one per frame). TRACK tables use
    local frames, BUD onsets absolute ones and AGE its own ``source_frame_indices``,
    exactly as in :func:`render_s10_frames`. With AGE the picture has one plane per
    AGE plane and colours age on the membrane mask (required); without AGE it has
    one grey plane per frame. Markers, tip ids and BUD outlines are drawn only for
    the results given. With all four inputs the planes equal
    :func:`render_s10_frames`'s.
    """
    movie = np.asarray(frames)
    if movie.ndim != 3 or movie.size == 0:
        raise RenderingError(f"Membrane frames must be non-empty TYX, got {movie.shape}")
    indices = np.asarray(frame_indices, dtype=np.int64)
    if indices.shape != (movie.shape[0],):
        raise RenderingError(
            f"{indices.size} frame indices given for {movie.shape[0]} frames"
        )
    segmentation = None
    if membrane_mask is not None:
        segmentation = np.asarray(membrane_mask, dtype=bool)
        if segmentation.shape != movie.shape:
            raise RenderingError("The membrane mask must cover the processed frames")
    if age_result is not None and segmentation is None:
        raise RenderingError("AGE on the membrane needs the SEG membrane mask")
    planes = overall_dynamics_positions(indices, age_result)
    basis_rows = _trajectory_rows(track_result, "basis") if track_result is not None else {}
    tip_rows = _trajectory_rows(track_result, "tip") if track_result is not None else {}
    limits = (transform.low, transform.high)
    for output_index, position in planes:
        if output_index is None:
            grey = membrane_grey_u8(movie[position], limits)
            rgb = np.repeat(grey[..., None], 3, axis=-1)
        else:
            rgb = compose_age_membrane_rgb(
                movie[position],
                limits,
                age_result.age_frames[output_index],
                age_result.validity_mask[output_index],
                age_result.confidence_map[output_index],
                segmentation[position],
                max_alpha=age_max_alpha,
            )
        for _track_id, row, column in basis_rows.get(position, []):
            center = _clip_point(row, column, rgb.shape[:2])
            marker = _diamond_ring_mask(rgb.shape[:2], center, radius=BASE_MARKER_RADIUS)
            _blend(rgb, marker, BASE_COLOR, 1.0)
        for track_id, row, column in tip_rows.get(position, []):
            center = _clip_point(row, column, rgb.shape[:2])
            _draw_number(
                rgb, track_id, center[0] + TIP_LABEL_OFFSET[0], center[1] + TIP_LABEL_OFFSET[1]
            )
        if bud_result is not None:
            rgb = blend_bud_events(rgb, bud_result, int(indices[position]), bud_schedule)
        yield rgb


def overall_dynamics_render_record(
    transform: ContrastTransform,
    *,
    with_track: bool,
    with_bud: bool,
    with_age: bool,
    contrast_frame_count: int,
    age_max_alpha: float = AGE_OVERLAY_MAX_ALPHA,
    bud_schedule: Sequence[float] = BUD_DISPLAY_SCHEDULE,
) -> Dict[str, Any]:
    """What a saved picture records about how it was drawn (JSON-ready)."""
    layers = ["grey membrane"]
    record: Dict[str, Any] = {
        "profile": OVERALL_DYNAMICS_PROFILE,
        "function": "branch.presentation.overall_dynamics.render_overall_dynamics_frames",
        "supplementary_movie": "S10 (published as Movie S9)",
        "equals_render_s10_frames": bool(with_track and with_bud and with_age),
        "contrast": {
            **transform.to_dict(),
            "rule": "percentiles over every frame of the loaded movie, native dtype",
            "frame_count": int(contrast_frame_count),
        },
        "planes": (
            "one per AGE plane (source frames 63 onward of the processed range)"
            if with_age
            else "one per processed frame"
        ),
    }
    if with_age:
        layers.append("AGE in viridis on the SEG membrane mask")
        record["age"] = {
            "composite": "branch.age.visualization.compose_age_membrane_rgb",
            "composite_profile": AGE_MEMBRANE_COMPOSITE_PROFILE,
            "colormap": AGE_COLORMAP_ID,
            "colormap_table_sha256": VIRIDIS_RGB_U8_SHA256,
            "max_alpha": float(age_max_alpha),
            "alpha_rule": "max_alpha x confidence on AGE-valid pixels of the membrane mask",
            "value_range_frames": [0, 63],
        }
    if with_track:
        layers.extend(["branch-base diamonds", "tip track ids"])
        record["base_marker"] = {
            "shape": f"hollow diamond, |dr| + |dc| == {BASE_MARKER_RADIUS}",
            "rgb": [int(value) for value in BASE_COLOR],
            "alpha": 1.0,
            "ids": "not drawn",
        }
        record["tip_label"] = {
            "text": "TRACK tip track id (no tip marker)",
            "glyph": "3x5 bitmap digits scaled x2, 10 px high",
            "rgb": [255, 255, 255],
            "halo_rgb": [0, 0, 0],
            "offset_rc": list(TIP_LABEL_OFFSET),
        }
    if with_bud:
        layers.append("BUD event outlines")
        record["bud_outline"] = {
            "rgb": [int(value) for value in BUD_COLOR],
            "alpha_by_display_offset": [float(value) for value in bud_schedule],
            "ring": "component dilated by 2 px minus component eroded by 1 px",
            "timing": "offset = frame - onset_frame; display only, not model confirmation",
        }
    record["layer_order"] = layers
    return record


__all__ = [
    "AGE_OVERLAY_MAX_ALPHA",
    "BASE_COLOR",
    "BASE_MARKER_RADIUS",
    "BUD_COLOR",
    "BUD_DISPLAY_SCHEDULE",
    "ContrastTransform",
    "MEMBRANE_CONTRAST_PERCENTILES",
    "OVERALL_DYNAMICS_PROFILE",
    "RenderingError",
    "TIP_LABEL_OFFSET",
    "blend_bud_events",
    "bud_display_alpha",
    "contrast_transform",
    "overall_dynamics_positions",
    "overall_dynamics_render_record",
    "render_overall_dynamics_frames",
    "render_s10_frames",
]
