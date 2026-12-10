"""Canonical Branch.Bud annotation schemas and explicit legacy adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import tifffile
from skimage import measure

from .contracts import ANNOTATION_SCHEMA, AnnotationEvent, SequenceMetadata

PathLike = Union[str, Path]


@dataclass
class AnnotationSet:
    metadata: SequenceMetadata
    event_labels: np.ndarray
    events: Sequence[AnnotationEvent]
    ignore_mask: Optional[np.ndarray] = None
    valid_region: Optional[np.ndarray] = None
    reviewed_transitions: Sequence[int] = field(default_factory=tuple)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = ANNOTATION_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != ANNOTATION_SCHEMA:
            raise ValueError(f"Unsupported annotation schema {self.schema_version!r}")
        self.event_labels = np.asarray(self.event_labels, dtype=np.uint32)
        expected = (self.metadata.frame_count - 1,)
        if self.event_labels.ndim != 3 or self.event_labels.shape[0] != expected[0]:
            raise ValueError(f"event_labels must have shape [T-1,Y,X], got {self.event_labels.shape}")
        self.events = list(self.events)
        event_ids = [event.event_id for event in self.events]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("Annotation event IDs must be unique")
        labels = [event.label_id for event in self.events]
        if len(labels) != len(set(labels)):
            raise ValueError("Annotation label IDs must be unique")
        present = set(int(value) for value in np.unique(self.event_labels) if value)
        recorded = set(labels)
        if present != recorded:
            raise ValueError("Annotation label image and event records do not correspond")
        for event in self.events:
            if event.transition_index >= expected[0]:
                raise ValueError(f"Annotation event {event.event_id} has an out-of-range transition")
            if not np.any(self.event_labels[event.transition_index] == event.label_id):
                raise ValueError(f"Annotation event {event.event_id} is not present in its transition plane")
        for name in ("ignore_mask", "valid_region"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=bool)
                if value.shape != self.event_labels.shape:
                    raise ValueError(f"{name} shape must match event_labels")
                setattr(self, name, value)
        self.reviewed_transitions = tuple(sorted(set(int(value) for value in self.reviewed_transitions)))
        if any(value < 0 or value >= expected[0] for value in self.reviewed_transitions):
            raise ValueError("reviewed_transitions contains an out-of-range index")
        self.provenance = dict(self.provenance)

    @property
    def confirmed_label_ids(self) -> Set[int]:
        return {event.label_id for event in self.events if event.status == "confirmed"}

    @property
    def uncertain_label_ids(self) -> Set[int]:
        return {event.label_id for event in self.events if event.status in ("uncertain", "ignore")}

    def target_and_scorable_mask(self) -> Tuple[np.ndarray, np.ndarray]:
        target = np.isin(self.event_labels, list(self.confirmed_label_ids))
        scorable = np.ones(self.event_labels.shape, dtype=bool)
        if self.valid_region is not None:
            scorable &= self.valid_region
        if self.ignore_mask is not None:
            scorable &= ~self.ignore_mask
        if self.uncertain_label_ids:
            scorable &= ~np.isin(self.event_labels, list(self.uncertain_label_ids))
        unreviewed = set(range(self.event_labels.shape[0])) - set(self.reviewed_transitions)
        for transition in unreviewed:
            scorable[transition] = False
        return target, scorable

    def to_dict(self, label_path: str = "event_labels.tif", ignore_path: str = None, valid_path: str = None) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sequence": self.metadata.to_dict(),
            "event_labels": label_path,
            "ignore_mask": ignore_path,
            "valid_region": valid_path,
            "reviewed_transitions": list(self.reviewed_transitions),
            "events": [event.to_dict() for event in self.events],
            "provenance": dict(self.provenance),
        }


def _write_tiff(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), array, metadata={"axes": "TYX"})


def write_annotations(directory: PathLike, annotations: AnnotationSet, overwrite: bool = False) -> Path:
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    json_path = root / "events.json"
    label_path = root / "event_labels.tif"
    ignore_path = root / "ignore_mask.tif" if annotations.ignore_mask is not None else None
    valid_path = root / "valid_region.tif" if annotations.valid_region is not None else None
    outputs = [json_path, label_path] + [item for item in (ignore_path, valid_path) if item is not None]
    if not overwrite and any(path.exists() for path in outputs):
        raise ValueError(f"Annotation output already exists under {root}")
    _write_tiff(label_path, annotations.event_labels.astype(np.uint32))
    if ignore_path is not None:
        _write_tiff(ignore_path, annotations.ignore_mask.astype(np.uint8))
    if valid_path is not None:
        _write_tiff(valid_path, annotations.valid_region.astype(np.uint8))
    payload = annotations.to_dict(
        label_path.name,
        None if ignore_path is None else ignore_path.name,
        None if valid_path is None else valid_path.name,
    )
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)
        stream.write("\n")
    return root


def load_annotations(path: PathLike) -> AnnotationSet:
    target = Path(path).expanduser().resolve()
    json_path = target / "events.json" if target.is_dir() else target
    try:
        with json_path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as exc:
        raise ValueError(f"Annotation JSON was not found: {json_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid annotation JSON {json_path}: {exc}") from exc
    if payload.get("schema_version") != ANNOTATION_SCHEMA:
        raise ValueError(f"Annotations must use schema {ANNOTATION_SCHEMA}")
    root = json_path.parent
    labels = tifffile.imread(str(root / payload["event_labels"]))
    ignore = None if payload.get("ignore_mask") is None else tifffile.imread(str(root / payload["ignore_mask"]))
    valid = None if payload.get("valid_region") is None else tifffile.imread(str(root / payload["valid_region"]))
    return AnnotationSet(
        metadata=SequenceMetadata.from_dict(payload["sequence"]),
        event_labels=labels,
        events=[AnnotationEvent.from_dict(item) for item in payload.get("events", [])],
        ignore_mask=ignore,
        valid_region=valid,
        reviewed_transitions=payload.get("reviewed_transitions", []),
        provenance=payload.get("provenance", {}),
        schema_version=payload["schema_version"],
    )


def annotation_set_from_binary_mask(mask: np.ndarray, metadata: SequenceMetadata, transition_index: int = 0, provenance: Mapping[str, Any] = None) -> AnnotationSet:
    value = np.asarray(mask, dtype=bool)
    if value.ndim != 2:
        raise ValueError("A paired training annotation must be a two-dimensional mask")
    if transition_index < 0 or transition_index >= metadata.frame_count - 1:
        raise ValueError("transition_index is outside the sequence")
    components = measure.label(value, connectivity=2)
    labels = np.zeros((metadata.frame_count - 1,) + value.shape, dtype=np.uint32)
    events = []
    next_label = 1
    for region in measure.regionprops(components):
        component = components == region.label
        labels[transition_index][component] = next_label
        event_id = f"{metadata.sequence_id}:annotation:{next_label:04d}"
        events.append(AnnotationEvent(
            event_id=event_id,
            label_id=next_label,
            transition_index=transition_index,
            previous_frame=metadata.frame_indices[transition_index],
            onset_frame=metadata.frame_indices[transition_index + 1],
            status="confirmed",
            provenance=dict(provenance or {}),
        ))
        next_label += 1
    return AnnotationSet(metadata, labels, events, reviewed_transitions=(transition_index,), provenance=provenance or {})


def import_legacy_validation_mask(mask: np.ndarray, metadata: SequenceMetadata, transition_index: int = 5, profile: str = "legacy_2025") -> AnnotationSet:
    if profile != "legacy_2025":
        raise ValueError("Historical labels 2 and 3 are unresolved; only profile='legacy_2025' may import them")
    value = np.asarray(mask)
    if value.ndim != 2:
        raise ValueError("Historical middle-frame mask must be two-dimensional")
    converted = np.isin(value, (1, 2))
    result = annotation_set_from_binary_mask(
        converted,
        metadata,
        transition_index,
        provenance={"adapter": "legacy_2025", "positive_values": [1, 2], "label_3_policy": "historical_background"},
    )
    return result
