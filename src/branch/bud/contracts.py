"""Versioned, producer-neutral contracts for Branch.Bud."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SEQUENCE_SCHEMA = "branch.bud.sequence/v1"
ANNOTATION_SCHEMA = "branch.bud.annotations/v1"
EVENTS_SCHEMA = "branch.bud.events/v1"
RUN_SCHEMA = "branch.bud.run/v1"
CHECKPOINT_SCHEMA = "branch.bud.checkpoint/v1"
ANNOTATION_STATUSES = frozenset(("confirmed", "uncertain", "rejected", "ignore"))


def _nonempty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _integer_list(values: Sequence[int], name: str) -> List[int]:
    result = []
    for value in values:
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f"{name} must contain integers")
        result.append(int(value))
    return result


def _float_pair(value: Optional[Sequence[float]], name: str) -> Optional[Tuple[float, float]]:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"{name} must contain [row, column]")
    result = (float(value[0]), float(value[1]))
    if not all(np.isfinite(item) and item > 0 for item in result):
        raise ValueError(f"{name} values must be finite and positive")
    return result


@dataclass
class SequenceMetadata:
    """Describe a time sequence in the canonical (time,row,column) grid."""

    sequence_id: str
    frame_indices: Sequence[int]
    axes: str = "TYX"
    schema_version: str = SEQUENCE_SCHEMA
    source_uri: Optional[str] = None
    input_sha256: Optional[str] = None
    timestamps_s: Optional[Sequence[float]] = None
    frame_interval_s: Optional[float] = None
    pixel_size_um: Optional[Sequence[float]] = None
    specimen_id: Optional[str] = None
    acquisition_id: Optional[str] = None
    split_group: Optional[str] = None
    channel: Optional[str] = None
    crop_origin_rc: Sequence[int] = (0, 0)
    extras: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sequence_id = _nonempty(self.sequence_id, "sequence_id")
        if self.schema_version != SEQUENCE_SCHEMA:
            raise ValueError(f"Unsupported sequence schema {self.schema_version!r}; expected {SEQUENCE_SCHEMA!r}")
        if self.axes != "TYX":
            raise ValueError(f"Canonical Branch.Bud axes must be 'TYX', got {self.axes!r}")
        self.frame_indices = _integer_list(self.frame_indices, "frame_indices")
        if len(self.frame_indices) < 2:
            raise ValueError("frame_indices must describe at least two frames")
        if any(right <= left for left, right in zip(self.frame_indices, self.frame_indices[1:])):
            raise ValueError("frame_indices must be strictly increasing")
        if self.timestamps_s is not None:
            self.timestamps_s = [float(item) for item in self.timestamps_s]
            if len(self.timestamps_s) != len(self.frame_indices):
                raise ValueError("timestamps_s length must match frame_indices")
            if not all(np.isfinite(item) for item in self.timestamps_s):
                raise ValueError("timestamps_s must be finite")
            if any(right <= left for left, right in zip(self.timestamps_s, self.timestamps_s[1:])):
                raise ValueError("timestamps_s must be strictly increasing")
        if self.frame_interval_s is not None:
            self.frame_interval_s = float(self.frame_interval_s)
            if not np.isfinite(self.frame_interval_s) or self.frame_interval_s <= 0:
                raise ValueError("frame_interval_s must be finite and positive")
        if self.timestamps_s is not None and self.frame_interval_s is not None:
            if not np.allclose(np.diff(self.timestamps_s), self.frame_interval_s, rtol=1e-5, atol=1e-8):
                raise ValueError("timestamps_s are inconsistent with frame_interval_s")
        self.pixel_size_um = _float_pair(self.pixel_size_um, "pixel_size_um")
        self.crop_origin_rc = tuple(_integer_list(self.crop_origin_rc, "crop_origin_rc"))
        if len(self.crop_origin_rc) != 2:
            raise ValueError("crop_origin_rc must contain [row, column]")
        for name in ("source_uri", "specimen_id", "acquisition_id", "split_group", "channel"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, _nonempty(value, name))
        if self.input_sha256 is not None:
            digest = self.input_sha256.lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("input_sha256 must be a 64-character hexadecimal digest")
            self.input_sha256 = digest
        self.extras = dict(self.extras)

    @property
    def frame_count(self) -> int:
        return len(self.frame_indices)

    def time_for_position(self, position: int) -> Optional[float]:
        if self.timestamps_s is not None:
            return float(self.timestamps_s[position])
        if self.frame_interval_s is not None:
            return float(position * self.frame_interval_s)
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sequence_id": self.sequence_id,
            "axes": self.axes,
            "frame_indices": list(self.frame_indices),
            "source_uri": self.source_uri,
            "input_sha256": self.input_sha256,
            "timestamps_s": None if self.timestamps_s is None else list(self.timestamps_s),
            "frame_interval_s": self.frame_interval_s,
            "pixel_size_um": None if self.pixel_size_um is None else list(self.pixel_size_um),
            "specimen_id": self.specimen_id,
            "acquisition_id": self.acquisition_id,
            "split_group": self.split_group,
            "channel": self.channel,
            "crop_origin_rc": list(self.crop_origin_rc),
            "extras": dict(self.extras),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SequenceMetadata":
        allowed = {
            "schema_version", "sequence_id", "axes", "frame_indices", "source_uri",
            "input_sha256", "timestamps_s", "frame_interval_s", "pixel_size_um",
            "specimen_id", "acquisition_id", "split_group", "channel", "crop_origin_rc", "extras",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(f"Unknown SequenceMetadata fields: {', '.join(sorted(unknown))}")
        return cls(**dict(payload))


@dataclass
class AuxiliaryMasks:
    """Optional producer-neutral masks aligned to the raw sequence grid."""

    valid_region: Optional[np.ndarray] = None
    exclusion_region: Optional[np.ndarray] = None
    prior_structure: Optional[np.ndarray] = None
    parent_labels: Optional[np.ndarray] = None
    axes: str = "TYX"
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def validate(self, frame_shape: Sequence[int]) -> None:
        if self.axes not in ("YX", "TYX"):
            raise ValueError("Auxiliary mask axes must be 'YX' or 'TYX'")
        time, rows, columns = (int(value) for value in frame_shape)
        permitted = {(rows, columns), (time, rows, columns), (time - 1, rows, columns)}
        for name in ("valid_region", "exclusion_region", "prior_structure", "parent_labels"):
            value = getattr(self, name)
            if value is None:
                continue
            array = np.asarray(value)
            if tuple(array.shape) not in permitted:
                raise ValueError(f"{name} shape {array.shape} is not aligned to frames {tuple(frame_shape)}")
            if name == "parent_labels":
                if array.dtype.kind not in "uib" or np.any(array < 0):
                    raise ValueError("parent_labels must contain nonnegative integers")
            elif array.dtype.kind not in "buif":
                raise ValueError(f"{name} must be numeric or Boolean")

    def plane(self, name: str, transition_index: int, frame_count: int) -> Optional[np.ndarray]:
        value = getattr(self, name)
        if value is None:
            return None
        array = np.asarray(value)
        if array.ndim == 2:
            return array
        if array.shape[0] == frame_count:
            position = transition_index if name in ("prior_structure", "parent_labels") else transition_index + 1
            return array[position]
        return array[transition_index]


@dataclass
class BudEvent:
    """A deterministic discrete candidate aligned to the later frame."""

    event_id: str
    label_id: int
    transition_index: int
    previous_frame: int
    onset_frame: int
    centroid_rc: Sequence[float]
    bbox_rc: Sequence[int]
    area_px: int
    confidence: float
    confidence_kind: str = "uncalibrated_component_mean"
    onset_time_s: Optional[float] = None
    centroid_xy_um: Optional[Sequence[float]] = None
    area_um2: Optional[float] = None
    extent_plane: Optional[int] = None
    extent_label: Optional[int] = None
    parent: Optional[Mapping[str, Any]] = None
    quality_flags: Sequence[str] = field(default_factory=tuple)
    merged_candidate_ids: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.event_id = _nonempty(self.event_id, "event_id")
        self.label_id = int(self.label_id)
        self.transition_index = int(self.transition_index)
        self.previous_frame = int(self.previous_frame)
        self.onset_frame = int(self.onset_frame)
        self.area_px = int(self.area_px)
        if self.label_id <= 0 or self.area_px <= 0:
            raise ValueError("label_id and area_px must be positive")
        if self.transition_index < 0 or self.onset_frame <= self.previous_frame:
            raise ValueError("event transition and frame ordering are invalid")
        if len(self.centroid_rc) != 2 or not all(np.isfinite(float(v)) for v in self.centroid_rc):
            raise ValueError("centroid_rc must contain two finite values")
        self.centroid_rc = (float(self.centroid_rc[0]), float(self.centroid_rc[1]))
        self.bbox_rc = tuple(_integer_list(self.bbox_rc, "bbox_rc"))
        if len(self.bbox_rc) != 4:
            raise ValueError("bbox_rc must contain four values")
        self.confidence = float(self.confidence)
        if not np.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")
        self.confidence_kind = _nonempty(self.confidence_kind, "confidence_kind")
        if self.centroid_xy_um is not None:
            if len(self.centroid_xy_um) != 2:
                raise ValueError("centroid_xy_um must contain [x, y]")
            self.centroid_xy_um = tuple(float(v) for v in self.centroid_xy_um)
        if self.area_um2 is not None:
            self.area_um2 = float(self.area_um2)
        self.extent_plane = self.transition_index if self.extent_plane is None else int(self.extent_plane)
        self.extent_label = self.label_id if self.extent_label is None else int(self.extent_label)
        self.parent = None if self.parent is None else dict(self.parent)
        self.quality_flags = tuple(sorted(set(str(item) for item in self.quality_flags)))
        self.merged_candidate_ids = tuple(str(item) for item in self.merged_candidate_ids)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id, "label_id": self.label_id,
            "transition_index": self.transition_index, "previous_frame": self.previous_frame,
            "onset_frame": self.onset_frame, "onset_time_s": self.onset_time_s,
            "centroid_rc": list(self.centroid_rc),
            "centroid_xy_um": None if self.centroid_xy_um is None else list(self.centroid_xy_um),
            "bbox_rc": list(self.bbox_rc), "area_px": self.area_px, "area_um2": self.area_um2,
            "confidence": self.confidence, "confidence_kind": self.confidence_kind,
            "extent_plane": self.extent_plane, "extent_label": self.extent_label,
            "parent": self.parent, "quality_flags": list(self.quality_flags),
            "merged_candidate_ids": list(self.merged_candidate_ids),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BudEvent":
        return cls(**dict(payload))


@dataclass
class BudResult:
    """Dense and discrete Branch.Bud inference output."""

    probability: np.ndarray
    event_labels: np.ndarray
    events: Sequence[BudEvent]
    metadata: SequenceMetadata
    run_manifest: Mapping[str, Any] = field(default_factory=dict)
    warnings: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        self.probability = np.asarray(self.probability, dtype=np.float32)
        self.event_labels = np.asarray(self.event_labels, dtype=np.uint32)
        if self.probability.ndim != 3 or self.probability.shape[0] != self.metadata.frame_count - 1:
            raise ValueError(f"probability must have shape [T-1,Y,X], got {self.probability.shape}")
        if self.event_labels.shape != self.probability.shape:
            raise ValueError("event_labels shape must match probability")
        if not np.all(np.isfinite(self.probability)) or np.any(self.probability < 0) or np.any(self.probability > 1):
            raise ValueError("probability must contain finite values in [0, 1]")
        self.events = list(self.events)
        known = {event.label_id for event in self.events}
        present = set(int(item) for item in np.unique(self.event_labels) if item)
        if known != present:
            raise ValueError("event label IDs and event records do not correspond")
        self.run_manifest = dict(self.run_manifest)
        self.warnings = tuple(sorted(set(str(item) for item in self.warnings)))

    def events_payload(self) -> Dict[str, Any]:
        return {
            "schema_version": EVENTS_SCHEMA,
            "sequence": self.metadata.to_dict(),
            "events": [event.to_dict() for event in self.events],
            "warnings": list(self.warnings),
        }


@dataclass
class AnnotationEvent:
    """A reviewed event or hard-negative annotation."""

    event_id: str
    label_id: int
    transition_index: int
    previous_frame: int
    onset_frame: int
    status: str = "confirmed"
    onset_interval: Optional[Sequence[int]] = None
    extent_uncertain: bool = False
    attachment_uncertain: bool = False
    persistence_confirmed_through_frame: Optional[int] = None
    hard_negative_reason: Optional[str] = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.event_id = _nonempty(self.event_id, "event_id")
        self.label_id = int(self.label_id)
        self.transition_index = int(self.transition_index)
        self.previous_frame = int(self.previous_frame)
        self.onset_frame = int(self.onset_frame)
        if self.label_id <= 0 or self.transition_index < 0:
            raise ValueError("annotation label_id must be positive and transition_index nonnegative")
        if self.status not in ANNOTATION_STATUSES:
            raise ValueError(f"Unknown annotation status {self.status!r}")
        if self.onset_interval is not None:
            self.onset_interval = tuple(_integer_list(self.onset_interval, "onset_interval"))
            if len(self.onset_interval) != 2 or self.onset_interval[1] < self.onset_interval[0]:
                raise ValueError("onset_interval must contain an ordered [first,last] pair")
        self.provenance = dict(self.provenance)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id, "label_id": self.label_id,
            "transition_index": self.transition_index, "previous_frame": self.previous_frame,
            "onset_frame": self.onset_frame, "status": self.status,
            "onset_interval": None if self.onset_interval is None else list(self.onset_interval),
            "extent_uncertain": bool(self.extent_uncertain),
            "attachment_uncertain": bool(self.attachment_uncertain),
            "persistence_confirmed_through_frame": self.persistence_confirmed_through_frame,
            "hard_negative_reason": self.hard_negative_reason, "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AnnotationEvent":
        return cls(**dict(payload))


@dataclass
class EvaluationResult:
    """Serializable aggregate and per-sequence evaluation report."""

    profile: str
    metrics: Mapping[str, Any]
    per_sequence: Sequence[Mapping[str, Any]] = field(default_factory=tuple)
    exclusions: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": "branch.bud.evaluation/v1", "profile": self.profile,
            "metrics": dict(self.metrics), "per_sequence": [dict(item) for item in self.per_sequence],
            "exclusions": dict(self.exclusions),
        }
