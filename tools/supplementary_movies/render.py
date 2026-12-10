"""Pure presentation rendering over a membrane-fluorescence background.

The S10 (published Movie S9) overall-dynamics drawing and its building blocks
live in :mod:`branch.presentation.overall_dynamics` since 2026-10-30, so the
napari BRANCH.TOT dock draws the same pixels; they are re-exported here
unchanged (same objects), and S10 renders are bit-identical.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from branch.age.visualization import compose_age_membrane_rgb, dimmed_membrane_u8
from branch.presentation.overall_dynamics import (  # noqa: F401  re-exported
    BASE_COLOR,
    BUD_COLOR,
    ContrastTransform,
    RenderingError,
    _DIGITS,
    _blend,
    _clip_point,
    _component_ring,
    _diamond_ring_mask,
    _digit_mask,
    _draw_number,
    _trajectory_rows,
    blend_bud_events,
    bud_display_alpha,
    contrast_transform,
    render_s10_frames,
)


MEMBRANE_RECONSTRUCTION = np.array((242, 242, 242), dtype=np.float32)
TIP_COLOR = np.array((0, 190, 196), dtype=np.float32)


class ScientificProvenanceError(RenderingError):
    """A scientific claim layer is missing its authoritative source data."""


def display_membrane(frame: np.ndarray, transform: ContrastTransform) -> np.ndarray:
    value = np.asarray(frame, dtype=np.float32)
    if value.ndim != 2:
        raise RenderingError(f"Membrane frame must be YX, got {value.shape}")
    scaled = np.clip((value - transform.low) / (transform.high - transform.low), 0.0, 1.0)
    return np.round(scaled * 255.0).astype(np.uint8)


def membrane_rgb(frame: np.ndarray, transform: ContrastTransform) -> np.ndarray:
    gray = display_membrane(frame, transform)
    return np.repeat(gray[..., None], 3, axis=-1)


def _age_color(values: np.ndarray) -> np.ndarray:
    """Canonical BRANCH.Age RGB ramp, matching branch.age.visualization."""
    age = np.clip(np.asarray(values, dtype=np.float32) / 63.0, 0.0, 1.0)
    return np.stack((age, 1.0 - np.abs(2.0 * age - 1.0), 1.0 - age), axis=-1) * 255.0


def blend_age(
    rgb: np.ndarray,
    age_values: np.ndarray,
    validity_mask: np.ndarray,
    confidence_map: np.ndarray,
    *,
    max_alpha: float = 0.32,
    display_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    result = np.asarray(rgb).copy()
    values = np.asarray(age_values)
    valid = np.asarray(validity_mask, dtype=bool)
    confidence = np.asarray(confidence_map, dtype=np.float32)
    if display_mask is not None:
        membrane = np.asarray(display_mask, dtype=bool)
        valid = np.logical_and(valid, membrane)
    if values.shape != result.shape[:2] or valid.shape != values.shape or confidence.shape != values.shape:
        raise RenderingError("AGE planes must align with the membrane frame")
    if not 0 < float(max_alpha) <= 1:
        raise RenderingError("AGE max_alpha must be in (0, 1]")
    colors = _age_color(values)
    alpha = np.clip(float(max_alpha) * confidence, 0.0, float(max_alpha))
    selected = valid & np.isfinite(values)
    if np.any(selected):
        opacity = alpha[selected, None]
        current = result[selected].astype(np.float32)
        result[selected] = np.round(
            current * (1.0 - opacity) + colors[selected] * opacity
        ).astype(np.uint8)
    return result


def age_overlay_frame(
    frames: np.ndarray,
    age_result: Any,
    output_index: int,
    transform: ContrastTransform,
    *,
    max_alpha: float = 0.32,
) -> np.ndarray:
    movie = np.asarray(frames)
    if movie.ndim != 3 or movie.shape[0] != age_result.metadata.frame_count:
        raise RenderingError("AGE result and membrane movie frame counts differ")
    indices = np.asarray(age_result.source_frame_indices)
    if output_index < 0 or output_index >= indices.size:
        raise RenderingError("AGE output index is outside the result")
    source_frame = int(indices[output_index])
    positions = np.where(np.asarray(age_result.metadata.frame_indices) == source_frame)[0]
    if positions.size != 1:
        raise RenderingError(f"AGE source frame {source_frame} is not unique in metadata")
    rgb = membrane_rgb(movie[int(positions[0])], transform)
    return blend_age(
        rgb,
        age_result.age_frames[output_index],
        age_result.validity_mask[output_index],
        age_result.confidence_map[output_index],
        max_alpha=max_alpha,
    )


def age_source_positions(age_result: Any) -> np.ndarray:
    """Position, in the result's own frame indices, of each AGE output plane's source frame."""
    metadata_indices = np.asarray(age_result.metadata.frame_indices)
    positions = []
    for source_frame in np.asarray(age_result.source_frame_indices):
        found = np.where(metadata_indices == int(source_frame))[0]
        if found.size != 1:
            raise RenderingError(f"AGE source frame {int(source_frame)} is not unique in metadata")
        positions.append(int(found[0]))
    return np.asarray(positions, dtype=np.int64)


def age_membrane_overlay_frame(
    frames: np.ndarray,
    age_result: Any,
    output_index: int,
    transform: ContrastTransform,
    membrane_mask: np.ndarray,
    *,
    max_alpha: float = 0.32,
    membrane_opacity: float = 1.0,
) -> np.ndarray:
    """One S7/S8 frame: the AGE map on the AGE-valid pixels of the seg-default membrane mask.

    Drawn by ``branch.age.visualization.compose_age_membrane_rgb`` (viridis), the
    function the napari AGE dock uses (owner decisions D63 and D67).
    """
    movie = np.asarray(frames)
    if movie.ndim != 3 or movie.shape[0] != age_result.metadata.frame_count:
        raise RenderingError("AGE result and membrane movie frame counts differ")
    indices = np.asarray(age_result.source_frame_indices)
    if output_index < 0 or output_index >= indices.size:
        raise RenderingError("AGE output index is outside the result")
    source_frame = int(indices[output_index])
    positions = np.where(np.asarray(age_result.metadata.frame_indices) == source_frame)[0]
    if positions.size != 1:
        raise RenderingError(f"AGE source frame {source_frame} is not unique in metadata")
    mask = np.asarray(membrane_mask, dtype=bool)
    if mask.shape != movie.shape[1:]:
        raise RenderingError("S7/S8 membrane mask does not align to the membrane frame")
    return compose_age_membrane_rgb(
        movie[int(positions[0])],
        (transform.low, transform.high),
        age_result.age_frames[output_index],
        age_result.validity_mask[output_index],
        age_result.confidence_map[output_index],
        mask,
        max_alpha=max_alpha,
        membrane_opacity=membrane_opacity,
    )


def _disk_mask(shape: Sequence[int], center: Tuple[int, int], radius: int) -> np.ndarray:
    rows, columns = np.ogrid[: int(shape[0]), : int(shape[1])]
    return (rows - center[0]) ** 2 + (columns - center[1]) ** 2 <= int(radius) ** 2


def _square_mask(shape: Sequence[int], center: Tuple[int, int], radius: int) -> np.ndarray:
    mask = np.zeros(tuple(int(item) for item in shape), dtype=bool)
    row, column = center
    mask[max(0, row - radius):row + radius + 1, max(0, column - radius):column + radius + 1] = True
    return mask


def _trajectory_rows_by_kind(
    result: Any,
) -> Dict[str, Dict[int, list[Tuple[int, float, float]]]]:
    return {
        kind: _trajectory_rows(result, kind)
        for kind in ("basis", "tip")
    }


def _blend_track_marker(
    rgb: np.ndarray,
    kind: str,
    center: Tuple[int, int],
    color: np.ndarray,
    alpha: float,
    radius: int = 2,
) -> None:
    row, column = center
    value = int(radius)
    row0 = max(0, row - value)
    row1 = min(rgb.shape[0], row + value + 1)
    column0 = max(0, column - value)
    column1 = min(rgb.shape[1], column + value + 1)
    view = rgb[row0:row1, column0:column1]
    if kind == "basis":
        mask = np.ones(view.shape[:2], dtype=bool)
    elif kind == "tip":
        rows, columns = np.ogrid[row0:row1, column0:column1]
        mask = (
            (rows - row) ** 2 + (columns - column) ** 2
            <= value ** 2
        )
    else:
        raise RenderingError(f"Unsupported track marker kind: {kind}")
    _blend(view, mask, color, alpha)


def blend_track_layers(
    rgb: np.ndarray,
    semantic_skeleton: np.ndarray,
    track_result: Any,
    source_frame: int,
    *,
    trail_frames: int = 5,
    show_ids: bool = False,
    trajectory_rows: Optional[
        Mapping[str, Mapping[int, Sequence[Tuple[int, float, float]]]]
    ] = None,
) -> np.ndarray:
    output = np.asarray(rgb).copy()
    semantic = np.asarray(semantic_skeleton)
    frame = int(source_frame)
    rows_by_kind = (
        _trajectory_rows_by_kind(track_result)
        if trajectory_rows is None
        else trajectory_rows
    )
    if semantic.ndim != 3 or not 0 <= frame < semantic.shape[0] or semantic.shape[1:] != output.shape[:2]:
        raise RenderingError("Semantic skeleton does not align to the rendered source frame")
    reconstruction = ndimage.binary_dilation(semantic[frame] > 0, iterations=1)
    _blend(output, reconstruction, MEMBRANE_RECONSTRUCTION, 0.55)
    for kind, color in (
        ("basis", BASE_COLOR),
        ("tip", TIP_COLOR),
    ):
        rows = rows_by_kind[kind]
        for previous in range(max(0, frame - int(trail_frames) + 1), frame + 1):
            trail_alpha = (previous - max(0, frame - int(trail_frames) + 1) + 1) / min(int(trail_frames), frame + 1)
            for track_id, row, column in rows.get(previous, []):
                center = _clip_point(row, column, output.shape[:2])
                _blend_track_marker(
                    output,
                    kind,
                    center,
                    color,
                    0.25 + 0.55 * trail_alpha,
                )
                if previous == frame and show_ids:
                    _draw_number(output, track_id, center[0] - 12, center[1] + 5)
    return output


def render_membrane_frames(
    frames: np.ndarray,
    transform: ContrastTransform,
) -> Iterator[np.ndarray]:
    for frame in np.asarray(frames):
        yield display_membrane(frame, transform)


def render_age_frames(
    frames: np.ndarray,
    age_result: Any,
    transform: ContrastTransform,
    membrane_masks: np.ndarray,
    *,
    max_alpha: float = 0.32,
    membrane_opacity: float = 1.0,
) -> Iterator[np.ndarray]:
    """S7/S8 frames; ``membrane_masks`` plane *i* is the seg-default mask of output *i*'s source frame."""
    masks = np.asarray(membrane_masks, dtype=bool)
    if masks.shape != np.shape(age_result.age_frames):
        raise RenderingError("S7/S8 membrane masks must align with the AGE planes")
    for output_index in range(int(age_result.age_frames.shape[0])):
        yield age_membrane_overlay_frame(
            frames, age_result, output_index, transform, masks[output_index],
            max_alpha=max_alpha, membrane_opacity=membrane_opacity,
        )


def render_bud_frames(
    frames: np.ndarray,
    bud_result: Any,
    transform: ContrastTransform,
    schedule: Sequence[float],
) -> Iterator[np.ndarray]:
    movie = np.asarray(frames)
    if movie.ndim != 3 or movie.shape[0] != bud_result.metadata.frame_count:
        raise RenderingError("Bud result and membrane movie frame counts differ")
    source_indices = np.asarray(bud_result.metadata.frame_indices)
    for position, source_frame in enumerate(source_indices):
        rgb = membrane_rgb(movie[position], transform)
        yield blend_bud_events(rgb, bud_result, int(source_frame), schedule)


def render_track_frames(
    frames: np.ndarray,
    semantic_skeleton: np.ndarray,
    track_result: Any,
    transform: ContrastTransform,
    *,
    trail_frames: int = 5,
    show_ids: bool = False,
) -> Iterator[np.ndarray]:
    movie = np.asarray(frames)
    if movie.ndim != 3 or semantic_skeleton.shape != movie.shape:
        raise RenderingError("Track semantic skeleton and membrane movie must share TYX")
    trajectory_rows = _trajectory_rows_by_kind(track_result)
    for frame in range(movie.shape[0]):
        yield blend_track_layers(
            membrane_rgb(movie[frame], transform),
            semantic_skeleton,
            track_result,
            frame,
            trail_frames=trail_frames,
            show_ids=show_ids,
            trajectory_rows=trajectory_rows,
        )


#: S3/S4 branch colours (owner, 2026-10-31/11-01). The napari tracks layer of
#: the SEG + TRACK and TOT docks colours each tip trajectory by ``track_id`` with
#: its default ``turbo`` colormap (matplotlib's 256-entry table, linearly
#: interpolated), at ``(track_id - min) / (max - min)``. Over a whole movie the
#: ids alive at one time are close, so that rule paints them almost alike; the
#: owner chose the same turbo colours placed by ``frac(track_id x golden ratio)``,
#: which keeps one colour per id for the whole movie and separates neighbours.
BRANCH_COLORMAP = "turbo"
BRANCH_COLOUR_STEP = (5 ** 0.5 - 1) / 2

#: Opacity of the branch colour over the (dimmed) membrane.
BRANCH_ALPHA = 0.85


def _turbo_table() -> np.ndarray:
    import matplotlib

    return np.asarray(matplotlib.colormaps[BRANCH_COLORMAP].colors, dtype=np.float64)[:, :3]


def turbo_rgb(position: Any) -> np.ndarray:
    """napari's ``turbo`` at ``position`` in [0, 1], as RGB 0-255 (float32)."""
    table = _turbo_table()
    controls = np.linspace(0.0, 1.0, table.shape[0])
    value = np.asarray(position, dtype=np.float64)
    rgb = np.stack([np.interp(value, controls, table[:, c]) for c in range(3)], axis=-1)
    return np.round(rgb * 255.0).astype(np.float32)


def branch_track_colour(track_ids: Any) -> np.ndarray:
    """The S3/S4 colour of each tip track id: turbo at ``frac(id x golden ratio)``."""
    ids = np.asarray(track_ids, dtype=np.float64)
    return turbo_rgb(np.mod(ids * BRANCH_COLOUR_STEP, 1.0))


def branch_colour_lut(track_result: Any, label_count: int) -> np.ndarray:
    """``(label_count + 1, 3)`` RGB per ``branch_index + 1`` label; row 0 unused."""
    lut = np.zeros((int(label_count) + 1, 3), dtype=np.float32)
    for branch in track_result.branches:
        if branch.branch_index is None:
            continue
        label = int(branch.branch_index) + 1
        if label <= label_count:
            lut[label] = branch_track_colour(int(branch.tip_track_id))
    return lut


def render_track_branch_frames(
    frames: np.ndarray,
    branch_labels: np.ndarray,
    track_result: Any,
    transform: ContrastTransform,
    *,
    membrane_opacity: float = 1.0,
    branch_alpha: float = BRANCH_ALPHA,
) -> Iterator[np.ndarray]:
    """S3 and S4 since 2026-10-31: the S10 TRACK layer with every tracked branch in its own colour.

    Over the grey membrane (drawn at ``membrane_opacity``), each tracked branch
    path of ``branch_labels`` (``branch_index + 1``, dilated by one pixel, the
    higher label winning) is blended in ``branch_track_colour`` of its tip track
    id; then the branch bases are drawn as the S10 hollow orange diamonds, and
    the S10 numeric tip id is written only at tips whose branch is painted in
    that frame (owner, 2026-11-01), so each number names a visible colour. No
    trails, tip markers or skeleton reconstruction.
    """
    movie = np.asarray(frames)
    labels = np.asarray(branch_labels)
    if movie.ndim != 3 or labels.shape != movie.shape:
        raise RenderingError("Branch labels and membrane movie must share TYX")
    lut = branch_colour_lut(track_result, int(labels.max(initial=0)))
    basis_rows = _trajectory_rows(track_result, "basis")
    tip_rows = _trajectory_rows(track_result, "tip")
    painted_tips = {
        (int(branch.tip_track_id), int(frame))
        for branch in track_result.branches
        if branch.branch_index is not None
        for frame in branch.frames
    }
    for frame in range(movie.shape[0]):
        grey = dimmed_membrane_u8(display_membrane(movie[frame], transform), membrane_opacity)
        rgb = np.repeat(grey[..., None], 3, axis=-1)
        plane = labels[frame]
        if np.any(plane):
            grown = ndimage.grey_dilation(plane, size=(3, 3))
            painted = np.where(plane > 0, plane, grown)
            selected = painted > 0
            colours = lut[painted[selected]]
            current = rgb[selected].astype(np.float32)
            rgb[selected] = np.round(
                current * (1.0 - branch_alpha) + colours * branch_alpha
            ).astype(np.uint8)
        for _track_id, row, column in basis_rows.get(frame, []):
            center = _clip_point(row, column, rgb.shape[:2])
            _blend(rgb, _diamond_ring_mask(rgb.shape[:2], center, radius=3), BASE_COLOR, 1.0)
        for track_id, row, column in tip_rows.get(frame, []):
            if (int(track_id), frame) not in painted_tips:
                continue
            center = _clip_point(row, column, rgb.shape[:2])
            _draw_number(rgb, track_id, center[0] - 12, center[1] + 5)
        yield rgb


def parent_age_records(bud_result: Any, age_result: Any) -> list[Dict[str, Any]]:
    """Associate each Bud event with Age at its recorded prior-frame attachment."""
    age_sources = np.asarray(age_result.source_frame_indices)
    records = []
    for event in bud_result.events:
        record = {
            "event_id": event.event_id,
            "previous_frame": int(event.previous_frame),
            "onset_frame": int(event.onset_frame),
            "parent_status": "unavailable",
            "parent_label": None,
            "attachment_rc": None,
            "parent_age_score": None,
        }
        parent = event.parent
        if parent is None:
            records.append(record)
            continue
        matches = np.where(age_sources == int(event.previous_frame))[0]
        if matches.size != 1:
            records.append(record)
            continue
        row, column = (int(item) for item in parent["attachment_rc"])
        output_index = int(matches[0])
        valid = np.asarray(age_result.validity_mask[output_index], dtype=bool)
        if not (0 <= row < valid.shape[0] and 0 <= column < valid.shape[1] and valid[row, column]):
            records.append(record)
            continue
        record.update({
            "parent_status": "available",
            "parent_label": parent.get("parent_label"),
            "attachment_rc": [row, column],
            "parent_age_score": float(age_result.age_frames[output_index, row, column]),
        })
        records.append(record)
    return records


def require_s9_cohort_curve(curve: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    if curve is None:
        raise ScientificProvenanceError(
            "S9 requires the recovered, validated manuscript cohort curve; "
            "a single selected movie pair cannot substantiate the population claim"
        )
    required = {"schema_version", "age_bin_edges", "class_i_rate", "class_iv_rate", "provenance"}
    if set(curve) != required:
        raise ScientificProvenanceError("S9 cohort curve has an incomplete provenance schema")
    if curve["schema_version"] != "branch.supplementary-movies.s9-cohort/v1":
        raise ScientificProvenanceError("S9 cohort curve schema is unsupported")
    return curve


def _draw_line(
    rgb: np.ndarray,
    first: Tuple[int, int],
    second: Tuple[int, int],
    color: np.ndarray,
) -> None:
    distance = max(abs(second[0] - first[0]), abs(second[1] - first[1]), 1)
    rows = np.round(np.linspace(first[0], second[0], distance + 1)).astype(int)
    columns = np.round(np.linspace(first[1], second[1], distance + 1)).astype(int)
    valid = (
        (rows >= 0) & (rows < rgb.shape[0]) &
        (columns >= 0) & (columns < rgb.shape[1])
    )
    rgb[rows[valid], columns[valid]] = np.asarray(color, dtype=np.uint8)


def _draw_rate_inset(rgb: np.ndarray, curve: Mapping[str, Any]) -> None:
    edges = np.asarray(curve["age_bin_edges"], dtype=np.float64)
    class_i = np.asarray(curve["class_i_rate"], dtype=np.float64)
    class_iv = np.asarray(curve["class_iv_rate"], dtype=np.float64)
    if edges.ndim != 1 or class_i.shape != class_iv.shape or edges.size != class_i.size + 1:
        raise ScientificProvenanceError("S9 cohort curve arrays have incompatible lengths")
    if not np.all(np.isfinite(edges)) or not np.all(np.isfinite(class_i)) or not np.all(np.isfinite(class_iv)):
        raise ScientificProvenanceError("S9 cohort curve contains non-finite values")
    height = min(100, max(rgb.shape[0] // 5, 40))
    width = min(180, max(rgb.shape[1] // 5, 80))
    row0, column0 = 10, max(rgb.shape[1] - width - 10, 0)
    inset = rgb[row0:row0 + height, column0:column0 + width]
    if inset.shape[0] < 20 or inset.shape[1] < 30:
        return
    inset[:] = np.round(inset.astype(np.float32) * 0.25).astype(np.uint8)
    inset[-6:-5, 6:-5] = 220
    inset[5:-5, 6:7] = 220
    maximum = max(float(np.max(class_i)), float(np.max(class_iv)), np.finfo(float).eps)
    usable_height = inset.shape[0] - 14
    usable_width = inset.shape[1] - 14
    x = np.round(np.linspace(7, 7 + usable_width, class_i.size)).astype(int)
    for values, color in ((class_i, BASE_COLOR), (class_iv, TIP_COLOR)):
        y = np.round(inset.shape[0] - 7 - (values / maximum) * usable_height).astype(int)
        for first, second in zip(zip(y, x), zip(y[1:], x[1:])):
            _draw_line(inset, first, second, color)


def _blend_s9_annotations(
    rgb: np.ndarray,
    bud_result: Any,
    records: Mapping[str, Mapping[str, Any]],
    source_frame: int,
    schedule: Sequence[float],
) -> np.ndarray:
    output = blend_bud_events(rgb, bud_result, source_frame, schedule)
    for event in bud_result.events:
        offset = int(source_frame) - int(event.onset_frame)
        if bud_display_alpha(offset, schedule) <= 0:
            continue
        record = records[str(event.event_id)]
        if record["parent_status"] != "available":
            continue
        event_center = _clip_point(
            float(event.centroid_rc[0]), float(event.centroid_rc[1]), output.shape[:2]
        )
        parent = _clip_point(
            float(record["attachment_rc"][0]),
            float(record["attachment_rc"][1]),
            output.shape[:2],
        )
        _draw_line(output, event_center, parent, BUD_COLOR)
        age = max(0, int(round(float(record["parent_age_score"]))))
        _draw_number(output, age, event_center[0] - 12, event_center[1] + 5)
    return output


def _pad_bottom_right(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    output = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    output[:rgb.shape[0], :rgb.shape[1]] = rgb
    return output


def render_s9_frames(
    class_i_frames: np.ndarray,
    class_i_age: Any,
    class_i_bud: Any,
    class_i_transform: ContrastTransform,
    class_iv_frames: np.ndarray,
    class_iv_age: Any,
    class_iv_bud: Any,
    class_iv_transform: ContrastTransform,
    *,
    cohort_curve: Mapping[str, Any],
    age_max_alpha: float = 0.32,
    bud_schedule: Sequence[float] = (1.0, 1.0, 1.0, 0.67, 0.33),
) -> Iterator[np.ndarray]:
    """Render paired event-to-parent-age panels plus a validated cohort inset."""
    curve = require_s9_cohort_curve(cohort_curve)
    ci_records = {row["event_id"]: row for row in parent_age_records(class_i_bud, class_i_age)}
    civ_records = {row["event_id"]: row for row in parent_age_records(class_iv_bud, class_iv_age)}
    frame_count = min(class_i_age.age_frames.shape[0], class_iv_age.age_frames.shape[0])
    height = max(class_i_frames.shape[1], class_iv_frames.shape[1])
    width_i, width_iv = class_i_frames.shape[2], class_iv_frames.shape[2]
    for index in range(int(frame_count)):
        source_i = int(class_i_age.source_frame_indices[index])
        source_iv = int(class_iv_age.source_frame_indices[index])
        panel_i = age_overlay_frame(
            class_i_frames, class_i_age, index, class_i_transform, max_alpha=age_max_alpha
        )
        panel_iv = age_overlay_frame(
            class_iv_frames, class_iv_age, index, class_iv_transform, max_alpha=age_max_alpha
        )
        panel_i = _blend_s9_annotations(
            panel_i, class_i_bud, ci_records, source_i, bud_schedule
        )
        panel_iv = _blend_s9_annotations(
            panel_iv, class_iv_bud, civ_records, source_iv, bud_schedule
        )
        _draw_number(panel_i, 1, 8, 8)
        _draw_number(panel_iv, 4, 8, 8)
        _draw_rate_inset(panel_i, curve)
        _draw_rate_inset(panel_iv, curve)
        yield np.concatenate((
            _pad_bottom_right(panel_i, height, width_i),
            _pad_bottom_right(panel_iv, height, width_iv),
        ), axis=1)
