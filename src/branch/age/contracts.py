"""Versioned, producer-neutral contracts for the independent Branch.Age module."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

SEQUENCE_SCHEMA = "branch.age.sequence/v1"
RESULT_SCHEMA = "branch.age.result/v1"
RUN_SCHEMA = "branch.age.run/v1"
CHECKPOINT_SCHEMA = "branch.age.checkpoint/v1"
DATASET_SCHEMA = "branch.age.dataset/v1"
EVALUATION_SCHEMA = "branch.age.evaluation/v1"
TEMPORAL_HISTORY = 64
MAX_AGE_FRAMES = 63


def _nonempty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _indices(values: Sequence[int], name: str) -> np.ndarray:
    result = np.asarray(values)
    if result.ndim != 1 or result.dtype.kind not in "iuf" or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a one-dimensional finite integer sequence")
    if np.any(result != np.floor(result)):
        raise ValueError(f"{name} must contain integers")
    result = result.astype(np.int64)
    if result.size and np.any(np.diff(result) != 1):
        raise ValueError(f"{name} must be strictly contiguous with unit spacing")
    return result


def _positive_pair(value: Optional[Sequence[float]], name: str) -> Optional[Tuple[float, float]]:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"{name} must contain [row, column]")
    result = tuple(float(item) for item in value)
    if not all(np.isfinite(item) and item > 0 for item in result):
        raise ValueError(f"{name} values must be finite and positive")
    return result


@dataclass
class AgeSequenceMetadata:
    """Describe a grayscale temporal movie in the canonical ``TYX`` grid."""

    sequence_id: str
    frame_indices: Sequence[int]
    axes: str = "TYX"
    storage_axes: Optional[str] = None
    axis_assertion_verified: bool = False
    sampling_verified: bool = False
    registration_state: str = "unknown"
    schema_version: str = SEQUENCE_SCHEMA
    source_uri: Optional[str] = None
    input_sha256: Optional[str] = None
    timestamps: Optional[Sequence[float]] = None
    frame_interval: Optional[float] = None
    time_unit: Optional[str] = None
    pixel_size: Optional[Sequence[float]] = None
    pixel_unit: Optional[str] = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sequence_id = _nonempty(self.sequence_id, "sequence_id")
        if self.schema_version != SEQUENCE_SCHEMA:
            raise ValueError(
                f"Unsupported AGE sequence schema {self.schema_version!r}; expected {SEQUENCE_SCHEMA!r}"
            )
        self.axes = str(self.axes).upper()
        if self.axes != "TYX":
            raise ValueError(f"Canonical Branch.Age axes must be 'TYX', got {self.axes!r}")
        if self.storage_axes is not None:
            self.storage_axes = _nonempty(str(self.storage_axes).upper(), "storage_axes")
        else:
            self.storage_axes = self.axes
        self.frame_indices = _indices(self.frame_indices, "frame_indices")
        if self.frame_indices.size < TEMPORAL_HISTORY:
            raise ValueError(f"Branch.Age requires at least {TEMPORAL_HISTORY} contiguous frames")
        self.axis_assertion_verified = bool(self.axis_assertion_verified)
        self.sampling_verified = bool(self.sampling_verified)
        if self.registration_state not in ("registered", "unregistered", "unknown"):
            raise ValueError("registration_state must be registered, unregistered, or unknown")
        if self.timestamps is not None:
            values = np.asarray(self.timestamps, dtype=np.float64)
            if values.shape != self.frame_indices.shape or not np.all(np.isfinite(values)):
                raise ValueError("timestamps must be finite and match frame_indices")
            differences = np.diff(values)
            if np.any(differences <= 0) or not np.allclose(
                differences, differences[0], rtol=1e-5, atol=1e-8
            ):
                raise ValueError("timestamps must be strictly increasing and uniformly sampled")
            self.timestamps = tuple(float(item) for item in values)
            if self.frame_interval is None and differences.size:
                self.frame_interval = float(differences[0])
        if self.frame_interval is not None:
            self.frame_interval = float(self.frame_interval)
            if not np.isfinite(self.frame_interval) or self.frame_interval <= 0:
                raise ValueError("frame_interval must be finite and positive")
        if (self.timestamps is not None or self.frame_interval is not None) and not self.time_unit:
            raise ValueError("time_unit is required when timing metadata is supplied")
        if self.time_unit is not None:
            self.time_unit = _nonempty(self.time_unit, "time_unit")
        self.pixel_size = _positive_pair(self.pixel_size, "pixel_size")
        if self.pixel_size is not None and not self.pixel_unit:
            raise ValueError("pixel_unit is required when pixel_size is supplied")
        if self.pixel_unit is not None:
            self.pixel_unit = _nonempty(self.pixel_unit, "pixel_unit")
        if self.source_uri is not None:
            self.source_uri = _nonempty(self.source_uri, "source_uri")
        if self.input_sha256 is not None:
            digest = str(self.input_sha256).lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("input_sha256 must be a 64-character hexadecimal digest")
            self.input_sha256 = digest
        self.provenance = dict(self.provenance)

    @property
    def frame_count(self) -> int:
        return int(self.frame_indices.size)

    @property
    def sampling_status(self) -> str:
        return "verified" if self.sampling_verified else "asserted"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sequence_id": self.sequence_id,
            "axes": self.axes,
            "storage_axes": self.storage_axes,
            "axis_assertion_verified": self.axis_assertion_verified,
            "sampling_verified": self.sampling_verified,
            "sampling_status": self.sampling_status,
            "registration_state": self.registration_state,
            "frame_indices": self.frame_indices.tolist(),
            "source_uri": self.source_uri,
            "input_sha256": self.input_sha256,
            "timestamps": None if self.timestamps is None else list(self.timestamps),
            "frame_interval": self.frame_interval,
            "time_unit": self.time_unit,
            "pixel_size": None if self.pixel_size is None else list(self.pixel_size),
            "pixel_unit": self.pixel_unit,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AgeSequenceMetadata":
        values = dict(payload)
        values.pop("sampling_status", None)
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown AgeSequenceMetadata fields: {', '.join(sorted(unknown))}")
        return cls(**values)


@dataclass
class AgeField:
    """One AGE-derived field with its own physical-frame domain."""

    values: np.ndarray
    validity_mask: np.ndarray
    confidence_map: np.ndarray
    capped_mask: np.ndarray
    source_frame_indices: Sequence[int]
    kind: str = "forward_age"
    birth_frame_map: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.kind not in ("forward_age", "reverse_survival", "stability"):
            raise ValueError(f"Unsupported AGE field kind {self.kind!r}")
        self.values = np.asarray(self.values, dtype=np.float32)
        self.validity_mask = np.asarray(self.validity_mask, dtype=bool)
        self.confidence_map = np.asarray(self.confidence_map, dtype=np.float32)
        self.capped_mask = np.asarray(self.capped_mask, dtype=bool)
        if self.values.ndim != 3:
            raise ValueError(f"AGE field values must have shape [N,Y,X], got {self.values.shape}")
        for name, value in (
            ("validity_mask", self.validity_mask),
            ("confidence_map", self.confidence_map),
            ("capped_mask", self.capped_mask),
        ):
            if value.shape != self.values.shape:
                raise ValueError(f"{name} must match AGE field values")
        if not np.all(np.isfinite(self.values)) or np.any(self.values < 0) or np.any(
            self.values > MAX_AGE_FRAMES
        ):
            raise ValueError(f"AGE values must be finite and in [0,{MAX_AGE_FRAMES}]")
        if not np.all(np.isfinite(self.confidence_map)) or np.any(
            (self.confidence_map < 0) | (self.confidence_map > 1)
        ):
            raise ValueError("confidence_map must be finite and in [0,1]")
        if np.any(self.values[~self.validity_mask] != 0):
            raise ValueError("AGE values outside validity must be zero")
        if np.any(self.confidence_map[~self.validity_mask] != 0):
            raise ValueError("AGE confidence outside validity must be zero")
        if np.any(self.capped_mask & ~self.validity_mask):
            raise ValueError("capped_mask cannot be true outside validity")
        self.source_frame_indices = _indices(self.source_frame_indices, "source_frame_indices")
        if self.source_frame_indices.size != self.values.shape[0]:
            raise ValueError("source_frame_indices length must match AGE field planes")
        if self.birth_frame_map is not None:
            self.birth_frame_map = np.asarray(self.birth_frame_map, dtype=np.float32)
            if self.birth_frame_map.shape != self.values.shape:
                raise ValueError("birth_frame_map must match AGE field values")
            expected_nan = ~self.validity_mask | self.capped_mask
            if np.any(np.isfinite(self.birth_frame_map[expected_nan])):
                raise ValueError("birth_frame_map must be NaN outside exact valid pixels")
            if not np.all(np.isfinite(self.birth_frame_map[~expected_nan])):
                raise ValueError("birth_frame_map must be finite on exact valid pixels")

    def to_manifest(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "shape": list(self.values.shape),
            "dtype": str(self.values.dtype),
            "source_frame_indices": self.source_frame_indices.tolist(),
            "valid_pixel_count": int(self.validity_mask.sum()),
            "capped_pixel_count": int(self.capped_mask.sum()),
            "has_birth_frame_map": self.birth_frame_map is not None,
        }


@dataclass
class AgeResult:
    """Independent forward AGE result with optional reverse and stability fields."""

    forward: AgeField
    metadata: AgeSequenceMetadata
    reverse_survival: Optional[AgeField] = None
    stability: Optional[AgeField] = None
    run_manifest: Mapping[str, Any] = field(default_factory=dict)
    warnings: Sequence[str] = field(default_factory=tuple)
    schema_version: str = RESULT_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != RESULT_SCHEMA:
            raise ValueError(f"Unsupported AGE result schema {self.schema_version!r}")
        if self.forward.kind != "forward_age":
            raise ValueError("AgeResult.forward must have kind='forward_age'")
        expected_forward = self.metadata.frame_indices[TEMPORAL_HISTORY - 1 :]
        if not np.array_equal(self.forward.source_frame_indices, expected_forward):
            raise ValueError("Forward AGE source indices must map output i to source frame i+63")
        frame_shape = self.forward.values.shape[1:]
        if self.reverse_survival is not None:
            if self.reverse_survival.kind != "reverse_survival":
                raise ValueError("reverse_survival field has the wrong kind")
            expected_reverse = self.metadata.frame_indices[: self.metadata.frame_count - TEMPORAL_HISTORY + 1]
            if not np.array_equal(self.reverse_survival.source_frame_indices, expected_reverse):
                raise ValueError("Reverse-survival source indices are misaligned")
            if self.reverse_survival.values.shape[1:] != frame_shape:
                raise ValueError("Reverse-survival spatial shape must match forward AGE")
        if self.stability is not None:
            if self.stability.kind != "stability":
                raise ValueError("stability field has the wrong kind")
            expected_stability = self.metadata.frame_indices[
                TEMPORAL_HISTORY - 1 : self.metadata.frame_count - TEMPORAL_HISTORY + 1
            ]
            if not np.array_equal(self.stability.source_frame_indices, expected_stability):
                raise ValueError("Stability source indices are misaligned")
            if self.stability.values.shape[1:] != frame_shape:
                raise ValueError("Stability spatial shape must match forward AGE")
        self.run_manifest = dict(self.run_manifest)
        self.warnings = tuple(sorted(set(str(item) for item in self.warnings)))

    @property
    def age_frames(self) -> np.ndarray:
        return self.forward.values

    @property
    def validity_mask(self) -> np.ndarray:
        return self.forward.validity_mask

    @property
    def confidence_map(self) -> np.ndarray:
        return self.forward.confidence_map

    @property
    def capped_mask(self) -> np.ndarray:
        return self.forward.capped_mask

    @property
    def birth_frame_map(self) -> Optional[np.ndarray]:
        return self.forward.birth_frame_map

    @property
    def source_frame_indices(self) -> np.ndarray:
        return self.forward.source_frame_indices

    def manifest_payload(self) -> Dict[str, Any]:
        payload = dict(self.run_manifest)
        payload.update(
            {
                "schema_version": RUN_SCHEMA,
                "result_schema_version": self.schema_version,
                "sequence": self.metadata.to_dict(),
                "forward": self.forward.to_manifest(),
                "reverse_survival": None
                if self.reverse_survival is None
                else self.reverse_survival.to_manifest(),
                "stability": None if self.stability is None else self.stability.to_manifest(),
                "warnings": list(self.warnings),
            }
        )
        return payload


@dataclass(frozen=True)
class AgeProgress:
    completed: int
    total: int
    phase: str
    source_frame: Optional[int] = None

    def __post_init__(self) -> None:
        if self.total < 0 or self.completed < 0 or self.completed > self.total:
            raise ValueError("AGE progress counts are invalid")
        _nonempty(self.phase, "phase")
