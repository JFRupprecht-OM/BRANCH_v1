"""Convert dense Branch.Bud probabilities into deterministic event candidates."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from skimage import measure, morphology

from .config import PostprocessingConfig
from .contracts import AuxiliaryMasks, BudEvent, SequenceMetadata


def _safe_sequence_id(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")
    return sanitized or "sequence"


def _parent_information(
    component: np.ndarray,
    prior_structure: Optional[np.ndarray],
    parent_labels: Optional[np.ndarray],
    radius: float,
) -> Optional[Dict[str, Any]]:
    if prior_structure is None or not np.any(prior_structure):
        return None
    prior = np.asarray(prior_structure, dtype=bool)
    distances, indices = ndimage.distance_transform_edt(~prior, return_indices=True)
    coordinates = np.argwhere(component)
    local_distances = distances[component]
    best = int(np.argmin(local_distances))
    distance = float(local_distances[best])
    if distance > radius:
        return None
    row, column = coordinates[best]
    attach_row = int(indices[0, row, column])
    attach_column = int(indices[1, row, column])
    parent_label = None
    if parent_labels is not None:
        parent_label = int(np.asarray(parent_labels)[attach_row, attach_column])
        if parent_label == 0:
            parent_label = None
    return {
        "parent_label": parent_label,
        "attachment_rc": [attach_row, attach_column],
        "distance_px": distance,
        "method": "nearest_prior_structure",
        "confidence": None,
    }


def _candidate(
    component: np.ndarray,
    probability: np.ndarray,
    transition_index: int,
    label_id: int,
    metadata: SequenceMetadata,
    config: PostprocessingConfig,
    auxiliary_masks: Optional[AuxiliaryMasks],
) -> Dict[str, Any]:
    coordinates = np.argwhere(component)
    centroid = tuple(float(value) for value in coordinates.mean(axis=0))
    minima = coordinates.min(axis=0)
    maxima = coordinates.max(axis=0) + 1
    flags = []
    rows, columns = component.shape
    if np.any(coordinates[:, 0] == 0) or np.any(coordinates[:, 0] == rows - 1) or np.any(coordinates[:, 1] == 0) or np.any(coordinates[:, 1] == columns - 1):
        flags.append("touches_boundary")
    if transition_index + 2 >= metadata.frame_count:
        flags.append("no_lookahead")
    if metadata.timestamps_s is None and metadata.frame_interval_s is None:
        flags.append("missing_timing_metadata")
    if metadata.pixel_size_um is None:
        flags.append("missing_spatial_calibration")
    parent = None
    if auxiliary_masks is not None:
        parent = _parent_information(
            component,
            auxiliary_masks.plane("prior_structure", transition_index, metadata.frame_count),
            auxiliary_masks.plane("parent_labels", transition_index, metadata.frame_count),
            config.parent_attachment_radius_px,
        )
    return {
        "temporary_id": f"candidate:{transition_index}:{label_id}",
        "label_id": label_id,
        "transition_index": transition_index,
        "previous_frame": metadata.frame_indices[transition_index],
        "onset_frame": metadata.frame_indices[transition_index + 1],
        "onset_time_s": metadata.time_for_position(transition_index + 1),
        "centroid_rc": centroid,
        "bbox_rc": (int(minima[0]), int(minima[1]), int(maxima[0]), int(maxima[1])),
        "area_px": int(component.sum()),
        "confidence": float(probability[component].mean()),
        "parent": parent,
        "quality_flags": flags,
        "merged_candidate_ids": [],
    }


def _deduplicate(candidates: List[Dict[str, Any]], labels: np.ndarray, overlap_fraction: float) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for candidate in candidates:
        current_mask = labels[candidate["transition_index"]] == candidate["label_id"]
        match = None
        for previous in reversed(kept):
            delta = candidate["transition_index"] - previous["transition_index"]
            if delta > 1:
                break
            if delta != 1:
                continue
            previous_mask = labels[previous["transition_index"]] == previous["label_id"]
            overlap = int(np.logical_and(current_mask, morphology.binary_dilation(previous_mask, morphology.disk(1))).sum())
            fraction = overlap / max(1, min(int(current_mask.sum()), int(previous_mask.sum())))
            if fraction >= overlap_fraction:
                match = previous
                break
        if match is None:
            kept.append(candidate)
            continue
        labels[candidate["transition_index"]][current_mask] = 0
        match["confidence"] = max(match["confidence"], candidate["confidence"])
        match["merged_candidate_ids"].append(candidate["temporary_id"])
        match["quality_flags"].append("deduplicated_across_time")
    return kept


def extract_events(
    probability: np.ndarray,
    metadata: SequenceMetadata,
    config: Optional[PostprocessingConfig] = None,
    auxiliary_masks: Optional[AuxiliaryMasks] = None,
) -> Tuple[np.ndarray, List[BudEvent]]:
    """Threshold and label a transition probability stack."""
    settings = config or PostprocessingConfig()
    if settings.probability_threshold is None:
        raise ValueError("Event extraction requires an explicit probability_threshold")
    values = np.asarray(probability, dtype=np.float32)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[0] != metadata.frame_count - 1:
        raise ValueError("Probability must have shape [T-1,Y,X] aligned to metadata")
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Probability must contain finite values in [0, 1]")
    frame_shape = (metadata.frame_count, values.shape[1], values.shape[2])
    if auxiliary_masks is not None:
        auxiliary_masks.validate(frame_shape)

    event_labels = np.zeros(values.shape, dtype=np.uint32)
    candidates: List[Dict[str, Any]] = []
    next_label = 1
    for transition_index, plane in enumerate(values):
        binary = plane >= settings.probability_threshold
        if auxiliary_masks is not None:
            valid = auxiliary_masks.plane("valid_region", transition_index, metadata.frame_count)
            exclusion = auxiliary_masks.plane("exclusion_region", transition_index, metadata.frame_count)
            if valid is not None:
                binary &= np.asarray(valid, dtype=bool)
            if exclusion is not None:
                binary &= ~np.asarray(exclusion, dtype=bool)
        components = measure.label(binary, connectivity=settings.connectivity)
        for region in measure.regionprops(components):
            area = int(region.area)
            if area < settings.min_area_px:
                continue
            if settings.max_area_px is not None and area > settings.max_area_px:
                continue
            component = components == region.label
            event_labels[transition_index][component] = next_label
            candidates.append(
                _candidate(component, plane, transition_index, next_label, metadata, settings, auxiliary_masks)
            )
            next_label += 1

    if settings.temporal_deduplication:
        candidates = _deduplicate(candidates, event_labels, settings.temporal_dedup_overlap)

    candidates.sort(key=lambda item: (item["onset_frame"], item["bbox_rc"], item["centroid_rc"]))
    safe_id = _safe_sequence_id(metadata.sequence_id)
    events = []
    remapped = np.zeros_like(event_labels)
    for ordinal, candidate in enumerate(candidates, 1):
        old_label = candidate["label_id"]
        new_label = ordinal
        remapped[event_labels == old_label] = new_label
        centroid = candidate["centroid_rc"]
        centroid_xy_um = None
        area_um2 = None
        if metadata.pixel_size_um is not None:
            row_um, column_um = metadata.pixel_size_um
            centroid_xy_um = ((centroid[1] + 0.5) * column_um, (centroid[0] + 0.5) * row_um)
            area_um2 = candidate["area_px"] * row_um * column_um
        event_id = f"{safe_id}:f{candidate['onset_frame']:04d}:e{ordinal:04d}"
        events.append(BudEvent(
            event_id=event_id,
            label_id=new_label,
            transition_index=candidate["transition_index"],
            previous_frame=candidate["previous_frame"],
            onset_frame=candidate["onset_frame"],
            onset_time_s=candidate["onset_time_s"],
            centroid_rc=centroid,
            centroid_xy_um=centroid_xy_um,
            bbox_rc=candidate["bbox_rc"],
            area_px=candidate["area_px"],
            area_um2=area_um2,
            confidence=candidate["confidence"],
            confidence_kind=settings.confidence_kind,
            extent_plane=candidate["transition_index"],
            extent_label=new_label,
            parent=candidate["parent"],
            quality_flags=candidate["quality_flags"],
            merged_candidate_ids=candidate["merged_candidate_ids"],
        ))
    return remapped, events
