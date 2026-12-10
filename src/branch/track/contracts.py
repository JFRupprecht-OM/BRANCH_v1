"""Versioned, producer-neutral contracts for Branch.Track.

Imports numpy and the standard library only. No networkx, no skan, no torch, no
I/O -- so the schema tests run anywhere, including where the graph stack is
absent. ``tests/track/test_import_boundaries.py`` enforces this.

Two conventions bite repeatedly and are stated once here:

* **Coordinates are ``(row, column)``**, i.e. ``(Y, X)``. The legacy code calls
  these ``x, y`` and ``x`` is the *row*. Everything in this package uses
  ``row``/``column``.
* **Track has no temporal offset.** Output plane ``i`` corresponds to input
  frame ``i``, unlike Bud (``+1``) and Age (``+63``). A link lives *between*
  frames: its ``frame`` is the source frame ``f`` and its target is ``f + 1``.
* **Under a frame range, the ``frame`` column is LOCAL to the range.**
  ``Detection.frame``, ``Observation.frame`` and the ``.npz`` frame column all
  count ``0 … n-1`` over the *selected* frames, while
  ``SequenceMetadata.frame_indices`` holds the corresponding **absolute** source
  indices. Tracking ``--frame-range 5-9`` therefore emits frames ``0…4`` with
  ``frame_indices == [5,…,9]``; map through ``frame_indices[i]`` to recover the
  acquisition frame. This matters beyond bookkeeping: the length series computes
  its time axis as ``dt/60 * (arange + min_t)``, so the convention propagates
  into a published axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SEQUENCE_SCHEMA = "branch.track.sequence/v1"
DETECTIONS_SCHEMA = "branch.track.detections/v1"
LINKS_SCHEMA = "branch.track.links/v1"
TRAJECTORIES_SCHEMA = "branch.track.trajectories/v1"
BRANCHES_SCHEMA = "branch.track.branches/v1"
RUN_SCHEMA = "branch.track.run/v1"

#: Detection kinds. A junction is any node of degree != 1, which deliberately
#: includes degree 0 and degree 2 -- an inherited quirk of
#: ``branchtrack.get_tips_and_junctions``, kept because the packaged artifacts
#: encode it.
DETECTION_KINDS = ("tip", "junction", "basis")

#: How detections within a frame are ordered before anything consumes them.
#: ``reference_insertion_v0`` is the graph's own iteration order, which is what
#: the packaged artifacts encode, and is the default. ``row_major_v1`` sorts on
#: the full detection identity -- position alone is not a total order, because a
#: basis is recorded at its junction coordinate and 2.8 bases share each
#: junction on the real corpus.
DETECTION_ORDERS = ("reference_insertion_v0", "row_major_v1")


class LabelProfile(str, Enum):
    """What the label ``2`` means in a skeleton stack.

    The meaning is a property of the acquisition, never of the filename, and it
    is never guessed. Each profile also fixes the ``(has_contact, has_root)``
    pair the graph builder is called with -- ``binary_v1`` is the only one that
    disables root handling, which is a structural graph difference and not
    bookkeeping.
    """

    SOMA_MARKED = "soma_marked_v1"
    CONTACT_MARKED = "contact_marked_v1"
    BINARY = "binary_v1"

    @property
    def builder_flags(self) -> Tuple[bool, bool]:
        """``(has_contact, has_root)`` for this profile."""
        return {
            LabelProfile.SOMA_MARKED: (False, True),
            LabelProfile.CONTACT_MARKED: (True, True),
            LabelProfile.BINARY: (False, False),
        }[self]

    @property
    def contact_semantics(self) -> str:
        """What a ``True`` in the ``is_contact`` column actually means here.

        ``is_contact`` is computed against the *raw* label 2, so under
        ``soma_marked_v1`` a ``True`` marks proximity to the soma, not a contact
        event. The column is ported verbatim and the meaning recorded, rather
        than the column being changed.
        """
        return {
            LabelProfile.SOMA_MARKED: "soma",
            LabelProfile.CONTACT_MARKED: "contact",
            LabelProfile.BINARY: "none",
        }[self]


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
    """Describe a skeleton time sequence on the canonical (time, row, column) grid."""

    sequence_id: str
    frame_indices: Sequence[int]
    axes: str = "TYX"
    schema_version: str = SEQUENCE_SCHEMA
    source_uri: Optional[str] = None
    input_sha256: Optional[str] = None
    frame_interval_s: Optional[float] = None
    pixel_size_um: Optional[Sequence[float]] = None
    specimen_id: Optional[str] = None
    acquisition_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.sequence_id = _nonempty(self.sequence_id, "sequence_id")
        self.axes = _nonempty(self.axes, "axes").upper()
        if self.axes != "TYX":
            raise ValueError(f"Branch.Track v1 works on TYX sequences, got {self.axes!r}")
        self.frame_indices = _integer_list(self.frame_indices, "frame_indices")
        if len(self.frame_indices) == 0:
            raise ValueError("frame_indices must not be empty")
        if any(b <= a for a, b in zip(self.frame_indices, self.frame_indices[1:])):
            raise ValueError("frame_indices must be strictly increasing")
        self.pixel_size_um = _float_pair(self.pixel_size_um, "pixel_size_um")
        if self.frame_interval_s is not None:
            interval = float(self.frame_interval_s)
            if not np.isfinite(interval) or interval <= 0:
                raise ValueError("frame_interval_s must be finite and positive")
            self.frame_interval_s = interval

    @property
    def frame_count(self) -> int:
        return len(self.frame_indices)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "sequence_id": self.sequence_id,
            "axes": self.axes,
            "frame_indices": list(self.frame_indices),
            "source_uri": self.source_uri,
            "input_sha256": self.input_sha256,
            "frame_interval_s": self.frame_interval_s,
            "pixel_size_um": list(self.pixel_size_um) if self.pixel_size_um else None,
            "specimen_id": self.specimen_id,
            "acquisition_id": self.acquisition_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SequenceMetadata":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass(frozen=True)
class Detection:
    """One tip, junction or basis in one frame.

    ``node`` is the graph vertex. For a basis, identity is the **pair**
    ``(node, edge_target)``: the recorded position is the junction coordinate,
    so several bases share it and position alone cannot order them.
    """

    frame: int
    index: int
    kind: str
    node: Tuple[int, int]
    edge_target: Optional[Tuple[int, int]] = None
    angle: Optional[float] = None

    def __post_init__(self) -> None:
        if self.kind not in DETECTION_KINDS:
            raise ValueError(f"kind must be one of {DETECTION_KINDS}, got {self.kind!r}")
        if self.kind == "basis" and self.edge_target is None:
            raise ValueError("a basis detection requires edge_target; its identity is (node, edge_target)")
        if self.frame < 0 or self.index < 0:
            raise ValueError("frame and index must be non-negative")

    @property
    def row(self) -> int:
        return int(self.node[0])

    @property
    def column(self) -> int:
        return int(self.node[1])

    @property
    def identity(self) -> Tuple[int, ...]:
        """The canonical sort key: a total order, unlike ``(row, column)``."""
        if self.edge_target is None:
            return (int(self.node[0]), int(self.node[1]))
        return (int(self.node[0]), int(self.node[1]),
                int(self.edge_target[0]), int(self.edge_target[1]))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame": int(self.frame), "index": int(self.index), "kind": self.kind,
            "node": [int(self.node[0]), int(self.node[1])],
            "edge_target": None if self.edge_target is None
                           else [int(self.edge_target[0]), int(self.edge_target[1])],
            "angle": None if self.angle is None else float(self.angle),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Detection":
        target = payload.get("edge_target")
        return cls(
            frame=int(payload["frame"]), index=int(payload["index"]), kind=payload["kind"],
            node=(int(payload["node"][0]), int(payload["node"][1])),
            edge_target=None if target is None else (int(target[0]), int(target[1])),
            angle=None if payload.get("angle") is None else float(payload["angle"]),
        )


@dataclass(frozen=True)
class Link:
    """An accepted assignment from frame ``frame`` to frame ``frame + 1``.

    The three margin fields are **newly proposed diagnostics**, not part of the
    reference. ``min_cost_flow`` returns an assignment, not a posterior, so no
    probability is manufactured. ``second_best_local_cost`` is a *local*
    statistic -- the runner-up for this source detection -- and is deliberately
    not named as if it were an assignment-level confidence.
    """

    frame: int
    source_index: int
    target_index: int
    kind: str
    cost: float
    second_best_local_cost: float = float("inf")
    gated_out: int = 0

    def __post_init__(self) -> None:
        if self.kind not in DETECTION_KINDS:
            raise ValueError(f"kind must be one of {DETECTION_KINDS}, got {self.kind!r}")

    @property
    def local_margin(self) -> float:
        return float(self.second_best_local_cost) - float(self.cost)

    def to_dict(self) -> Dict[str, Any]:
        runner_up = float(self.second_best_local_cost)
        return {
            "frame": int(self.frame), "source_index": int(self.source_index),
            "target_index": int(self.target_index), "kind": self.kind,
            "cost": float(self.cost),
            "second_best_local_cost": None if np.isinf(runner_up) else runner_up,
            "local_margin": None if np.isinf(runner_up) else self.local_margin,
            "gated_out": int(self.gated_out),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Link":
        runner_up = payload.get("second_best_local_cost")
        return cls(
            frame=int(payload["frame"]), source_index=int(payload["source_index"]),
            target_index=int(payload["target_index"]), kind=payload["kind"],
            cost=float(payload["cost"]),
            second_best_local_cost=float("inf") if runner_up is None else float(runner_up),
            gated_out=int(payload.get("gated_out", 0)),
        )


@dataclass(frozen=True)
class Observation:
    """One trajectory sample."""

    frame: int
    detection_index: int
    row: float
    column: float
    angle: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"frame": int(self.frame), "detection_index": int(self.detection_index),
                "row": float(self.row), "column": float(self.column),
                "angle": None if self.angle is None else float(self.angle)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Observation":
        return cls(frame=int(payload["frame"]),
                   detection_index=int(payload["detection_index"]),
                   row=float(payload["row"]), column=float(payload["column"]),
                   angle=None if payload.get("angle") is None else float(payload["angle"]))


@dataclass
class Trajectory:
    """A maximal chain of links.

    **Frames are contiguous.** The reference has no gap closing, so a missed
    detection ends a trajectory and starts a new one, and
    ``track_branch.get_branches`` silently relies on that when it indexes by
    ``t - t_min``. ``__post_init__`` asserts it, so any future gap-closing work
    fails loudly here instead of mis-indexing there.

    This is *trajectory* contiguity. ``TrackedBranch.frames`` is a different
    property and may have holes -- see that class.
    """

    track_id: int
    kind: str
    observations: List[Observation] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.kind not in DETECTION_KINDS:
            raise ValueError(f"kind must be one of {DETECTION_KINDS}, got {self.kind!r}")
        if not self.observations:
            raise ValueError("a trajectory needs at least one observation")
        frames = [int(o.frame) for o in self.observations]
        if frames != sorted(frames):
            raise ValueError(f"track {self.track_id}: observations must be ordered by frame")
        expected = list(range(frames[0], frames[0] + len(frames)))
        if frames != expected:
            raise ValueError(
                f"track {self.track_id}: trajectory frames must be contiguous "
                f"(v1 has no gap closing); got {frames}"
            )

    @property
    def first_frame(self) -> int:
        return int(self.observations[0].frame)

    @property
    def last_frame(self) -> int:
        return int(self.observations[-1].frame)

    @property
    def lifetime(self) -> int:
        return self.last_frame - self.first_frame + 1

    def to_dict(self) -> Dict[str, Any]:
        return {"track_id": int(self.track_id), "kind": self.kind,
                "first_frame": self.first_frame, "last_frame": self.last_frame,
                "observations": [o.to_dict() for o in self.observations]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Trajectory":
        return cls(track_id=int(payload["track_id"]), kind=payload["kind"],
                   observations=[Observation.from_dict(o) for o in payload["observations"]])


@dataclass
class TrackedBranch:
    """A tip trajectory plus the graph paths that root it, frame by frame.

    **``frames`` may have holes**, unlike ``Trajectory``. ``get_branches``
    emits an empty path when the tip is unreachable from the chosen basis, and
    the length series then drops that frame. The real 26-movie corpus contains
    no such hole -- proven by the never-interpolated ``angle`` column having no
    NaN -- so this case is reachable only from constructed input, and is exactly
    where the reference's rank-versus-frame indexing goes wrong.

    ``branch_index`` is the ``branches/<i>/`` label, and ``emitted_count`` is the
    sort key it came from: the number of ``(frame, path, link_path)`` tuples
    ``get_branches`` emitted, **not** the lifetime. Boundary frames are emitted
    twice, so the count can exceed the frame span. Both are carried here rather
    than recomputed, because the numbering is a published identifier -- a reader
    holding a ``TrackedBranch`` must be able to say which packaged directory it
    corresponds to without re-running the sort that produced it.
    """

    tip_track_id: int
    frames: List[int]
    path_nodes: List[List[Tuple[int, int]]] = field(default_factory=list)
    link_path_nodes: List[List[Tuple[int, int]]] = field(default_factory=list)
    length_um: Optional[List[float]] = None
    angle_rad: Optional[List[float]] = None
    surrounding_um: Optional[List[float]] = None
    is_contact: Optional[List[bool]] = None
    displacement_px: Optional[List[float]] = None
    velocity_um_per_min: Optional[List[float]] = None
    branch_index: Optional[int] = None
    emitted_count: Optional[int] = None

    def __post_init__(self) -> None:
        self.frames = _integer_list(self.frames, "frames")
        if any(b <= a for a, b in zip(self.frames, self.frames[1:])):
            raise ValueError("branch frames must be strictly increasing")
        for name in ("branch_index", "emitted_count"):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or int(value) != value or int(value) < 0:
                raise ValueError(f"{name} must be a non-negative integer or None")
            setattr(self, name, int(value))

    @property
    def has_gap(self) -> bool:
        if not self.frames:
            return False
        return self.frames != list(range(self.frames[0], self.frames[-1] + 1))

    def to_dict(self) -> Dict[str, Any]:
        def nodes(seq):
            return [[[int(n[0]), int(n[1])] for n in path] for path in seq]
        payload = {"tip_track_id": int(self.tip_track_id), "frames": list(self.frames),
                   "path_nodes": nodes(self.path_nodes),
                   "link_path_nodes": nodes(self.link_path_nodes),
                   "branch_index": self.branch_index,
                   "emitted_count": self.emitted_count}
        for name in ("length_um", "angle_rad", "surrounding_um", "is_contact",
                     "displacement_px", "velocity_um_per_min"):
            value = getattr(self, name)
            payload[name] = None if value is None else list(value)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TrackedBranch":
        def nodes(seq):
            return [[(int(n[0]), int(n[1])) for n in path] for path in seq]
        return cls(
            tip_track_id=int(payload["tip_track_id"]), frames=list(payload["frames"]),
            path_nodes=nodes(payload.get("path_nodes", [])),
            link_path_nodes=nodes(payload.get("link_path_nodes", [])),
            **{n: payload.get(n) for n in ("length_um", "angle_rad", "surrounding_um",
                                           "is_contact", "displacement_px",
                                           "velocity_um_per_min", "branch_index",
                                           "emitted_count")},
        )


@dataclass
class TrackResult:
    """Everything one run produced. The single result container."""

    metadata: SequenceMetadata
    detections: List[Detection] = field(default_factory=list)
    links: List[Link] = field(default_factory=list)
    trajectories: List[Trajectory] = field(default_factory=list)
    branches: List[TrackedBranch] = field(default_factory=list)
    run: Dict[str, Any] = field(default_factory=dict)

    def trajectories_of(self, kind: str) -> List[Trajectory]:
        if kind not in DETECTION_KINDS:
            raise ValueError(f"kind must be one of {DETECTION_KINDS}, got {kind!r}")
        return [t for t in self.trajectories if t.kind == kind]

    def track_table(self, kind: str) -> np.ndarray:
        """``(N, 4)`` float64 ``[track_id, frame, row, column]``.

        This is the legacy ``.npz`` layout and also napari's ``Tracks`` layout,
        so no conversion is needed for either. Column order and dtype are a
        compatibility invariant.

        Rows are emitted frame by frame and, **within a frame, in detection
        index order** -- not track-id order. That is how the reference
        concatenated them and therefore what the packaged ``.npz`` files hold;
        sorting by track id instead produces the same rows in an order that does
        not match the artifacts.
        """
        rows = [
            (int(o.frame), int(o.detection_index),
             [float(t.track_id), float(o.frame), float(o.row), float(o.column)])
            for t in self.trajectories_of(kind) for o in t.observations
        ]
        if not rows:
            return np.zeros((0, 4), dtype=np.float64)
        rows.sort(key=lambda entry: (entry[0], entry[1]))
        return np.array([entry[2] for entry in rows], dtype=np.float64)
