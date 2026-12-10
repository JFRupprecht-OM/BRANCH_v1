"""Configuration for Branch.Track.

Every algorithmic default here is the reference's own, verified against
``branchtrack-copy``'s function signatures during milestone M1. A test asserts
the whole table, because a silently drifted threshold is the failure mode this
package exists to avoid.

Three parameters are deliberately **not** defaulted. They are recorded in the
packaged artifacts only implicitly, two of them provably differ from the
reference script's defaults, and the collaborator has confirmed the original
invocation is unknown. Guessing them would produce results that look right and
are not. See ``docs/BRANCH_TRACK_IMPLEMENTATION_PLAN.md`` section D.4b.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from .contracts import DETECTION_ORDERS, LabelProfile

PathLike = Union[str, Path]

#: Graph builders. ``legacy_to_graph_v0`` is ``flow_matching``'s builder and the
#: v1 default: it is what produced the packaged artifacts, so it is the only one
#: any scientific acceptance criterion is written against.
#:
#: ``dendrotree_mask2nx_v1`` is **experimental and unvalidated**. It is newer and
#: it is what ``branchtrack-copy``'s README calls, but it has **no reference
#: golden**: every committed golden is ``legacy_to_graph_v0``, and the port is
#: compared only against this package's own legacy builder, for divergence. The
#: source it was ported from lives in an untracked snapshot, so its recorded hash
#: cannot be checked without that tree. Do not use it for science until a
#: reference golden exists.
GRAPH_BUILDERS = ("legacy_to_graph_v0", "dendrotree_mask2nx_v1")

#: ``np.argsort`` defaults to quicksort, which is not stable, and 93.3% of
#: branches share a sort key on the real corpus -- so the index-to-label mapping
#: is undefined for almost every branch.
#:
#: **Measured in M7, index by index against the packaged ``branches/<i>/``.**
#: On the 19 movies whose tip table is byte-identical -- the only ones where the
#: branch sets are comparable at all -- ``quicksort`` reproduces 2,096 of 2,172
#: labels (96.5%) and 7 movies exactly, while ``stable`` manages 226 (10.4%) and
#: none exactly. The artifacts were produced by ``np.argsort`` with no ``kind``,
#: so this confirms the default rather than discovering a surprise. The residual
#: 3.5% tracks the same skan node displacement that costs 7 of 26 movies their
#: byte-identical tips.
#:
#: One consequence: the numbering depends on **numpy's** introsort, so the numpy
#: pin is load-bearing for the branch labels exactly as the skan pin is for node
#: placement. ``stable`` remains selectable for anyone who wants a numbering that
#: does not, at the cost of matching no published directory.
BRANCH_SORT_KINDS = ("quicksort", "stable")


class ProvenanceUnknown:
    """Sentinel for a parameter the packaged artifacts do not record.

    Distinct from ``None``, which means "genuinely absent". This means "we know
    a value was used and we do not know which", and reading it is an error.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "PROVENANCE_UNKNOWN"

    def __bool__(self) -> bool:
        return False


PROVENANCE_UNKNOWN = ProvenanceUnknown()


class TrackConfigError(ValueError):
    """Raised for an invalid or unusably incomplete configuration."""


@dataclass
class TrackConfig:
    """Algorithmic parameters. Defaults are the reference's, verbatim."""

    # --- graph construction ------------------------------------------------
    label_profile: LabelProfile = LabelProfile.SOMA_MARKED
    graph_builder: str = "legacy_to_graph_v0"
    #: DendroTree removes one edge per cycle basis when has_contact and has_root
    #: are both set. Off by default: BRANCH_REFACTOR_PLAN.md:216 requires the
    #: canonical path not to open cycles before PRUNE decides where to cut.
    mask2nx_cycle_removal: bool = False
    detection_order: str = "reference_insertion_v0"

    # --- detection ---------------------------------------------------------
    #: An incident edge shorter than this produces no basis (branchtrack.py:41).
    basis_min_edge_pixels: int = 4

    # --- basis / junction linking ------------------------------------------
    junction_distance_thresh: float = 30.0
    junction_max_angle: float = 2.0 * math.pi / 3.0
    junction_angle_weight: float = 10.0
    junction_birth_cost: float = 0.3
    junction_death_cost: float = 0.3

    # --- tip linking -------------------------------------------------------
    #: The manuscript prints 40 px; the code uses 48 and the code wins
    #: (owner decision, 2026-07-27). Recorded as a manuscript-correction
    #: candidate, not silently reconciled.
    tip_max_dist: float = 48.0
    tip_max_angle: float = math.pi / 2.0
    tip_birth_cost: float = 0.7
    tip_death_cost: float = 0.7
    pixel_dist_accepted: float = 5.0

    # --- branch reconstruction ---------------------------------------------
    min_jaccard: float = 0.7
    pixel_tolerance: float = 5.0

    # --- assignment --------------------------------------------------------
    #: Costs are rescaled to [0, cost_int_factor] movie-wide and then truncated
    #: to integers by the solver. The rescale is global, so tracking frame t
    #: depends on every other frame in the input.
    cost_int_factor: int = 1000

    # --- rendering and derived series --------------------------------------
    draw_length: int = 10
    min_branch_frames: int = 3
    crop_margin: int = 20
    angle_measurement_pixels: int = 8
    dist_scan_surrounding: float = 30.0
    #: Confirmed against the packaged numbering in M7; see BRANCH_SORT_KINDS.
    branch_sort_kind: str = "quicksort"

    # --- evaluation --------------------------------------------------------
    #: CT filters ``>= min_track_length`` on both sides; TF filters ``>`` on the
    #: ground truth only and does not filter predictions at all. The asymmetry
    #: is preserved deliberately: both published numbers depend on it.
    min_track_length: int = 20

    # --- provenance-unknown ------------------------------------------------
    #: Gates skel_mask.tif, the .svg and the trajectory-mask contribution. The
    #: reference script defaults to 20, but every packaged branch has a mask and
    #: no branch lives longer than 11 frames, so the artifact run used <= 3.
    #: Values 1, 2 and 3 are indistinguishable from the artifacts and all three
    #: reproduce them.
    min_time_points: Union[int, ProvenanceUnknown] = PROVENANCE_UNKNOWN
    #: Seconds per frame. The packaged CSVs encode 1 s, which matches no
    #: acquisition in the corpus -- 13 movies are named 30s and 13 are 1min --
    #: so the packaged time column is wrong by 30x or 60x. Supply the real
    #: interval; use legacy_replay to reproduce the wrong one on purpose.
    frame_interval_s: Union[float, ProvenanceUnknown] = PROVENANCE_UNKNOWN
    #: Pixels per micron. M1 determined this uniquely as 16 from the packaged
    #: artifacts, but it is still supplied rather than assumed, because it is a
    #: property of the acquisition and a future corpus may differ.
    pixels_per_um: Union[float, ProvenanceUnknown] = PROVENANCE_UNKNOWN
    #: Reproduce the packaged time axis exactly (frame_interval_s = 1) instead
    #: of a corrected one. For provenance checking only; never for science.
    legacy_replay: bool = False

    extras: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.label_profile, LabelProfile):
            self.label_profile = LabelProfile(str(self.label_profile))
        if self.graph_builder not in GRAPH_BUILDERS:
            raise TrackConfigError(
                f"graph_builder must be one of {GRAPH_BUILDERS}, got {self.graph_builder!r}")
        if self.detection_order not in DETECTION_ORDERS:
            raise TrackConfigError(
                f"detection_order must be one of {DETECTION_ORDERS}, got {self.detection_order!r}")
        if self.branch_sort_kind not in BRANCH_SORT_KINDS:
            raise TrackConfigError(
                f"branch_sort_kind must be one of {BRANCH_SORT_KINDS}, got {self.branch_sort_kind!r}")
        if self.mask2nx_cycle_removal and self.graph_builder != "dendrotree_mask2nx_v1":
            raise TrackConfigError(
                "mask2nx_cycle_removal applies only to graph_builder='dendrotree_mask2nx_v1'")
        for name in ("junction_distance_thresh", "junction_max_angle", "tip_max_dist",
                     "tip_max_angle", "pixel_dist_accepted", "pixel_tolerance",
                     "dist_scan_surrounding"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise TrackConfigError(f"{name} must be finite and positive, got {value!r}")
            setattr(self, name, value)
        if not 0.0 <= float(self.min_jaccard) <= 1.0:
            raise TrackConfigError("min_jaccard must lie in [0, 1]")
        if int(self.cost_int_factor) <= 0:
            raise TrackConfigError("cost_int_factor must be positive")
        if int(self.basis_min_edge_pixels) < 0:
            raise TrackConfigError("basis_min_edge_pixels must be non-negative")
        if self.legacy_replay and not isinstance(self.frame_interval_s, ProvenanceUnknown):
            raise TrackConfigError(
                "legacy_replay reproduces the packaged 1 s time axis and therefore sets "
                "frame_interval_s itself; do not supply both")

    # -- provenance-gated accessors ----------------------------------------

    def _require(self, name: str, hint: str):
        value = getattr(self, name)
        if isinstance(value, ProvenanceUnknown):
            raise TrackConfigError(
                f"{name} is not recorded by the packaged artifacts and has no safe default. {hint}")
        return value

    def require_min_time_points(self) -> int:
        return int(self._require(
            "min_time_points",
            "The artifact run used a value <= 3; 1, 2 and 3 all reproduce it. "
            "Pass --min-time-points explicitly and it will be recorded in run.json.",
        ))

    def require_frame_interval_s(self) -> float:
        if self.legacy_replay:
            return 1.0
        return float(self._require(
            "frame_interval_s",
            "The packaged CSVs encode 1 s, which matches no acquisition in the corpus. "
            "Pass --frame-interval-s with the real interval (30 or 60 for this corpus), "
            "or set legacy_replay to reproduce the packaged axis on purpose.",
        ))

    def require_pixels_per_um(self) -> float:
        return float(self._require(
            "pixels_per_um",
            "M1 determined 16 px/um uniquely for the packaged corpus. Pass --pixels-per-um "
            "so the value used is recorded rather than assumed.",
        ))

    @property
    def dt_source(self) -> str:
        """Where the frame interval came from, for ``run.json``."""
        if self.legacy_replay:
            return "legacy_replay"
        if isinstance(self.frame_interval_s, ProvenanceUnknown):
            return "unset"
        return "explicit"

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["label_profile"] = self.label_profile.value
        for name in ("min_time_points", "frame_interval_s", "pixels_per_um"):
            if isinstance(getattr(self, name), ProvenanceUnknown):
                payload[name] = None
        payload["dt_source"] = self.dt_source
        payload["contact_semantics"] = self.label_profile.contact_semantics
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TrackConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = sorted(set(payload) - known - {"dt_source", "contact_semantics"})
        if unknown:
            raise TrackConfigError(f"unknown configuration keys: {unknown}")
        data = {k: v for k, v in payload.items() if k in known}
        for name in ("min_time_points", "frame_interval_s", "pixels_per_um"):
            if name in data and data[name] is None:
                data[name] = PROVENANCE_UNKNOWN
        return cls(**data)

    @classmethod
    def from_json(cls, path: PathLike) -> "TrackConfig":
        target = Path(path).expanduser().resolve()
        if not target.is_file():
            raise TrackConfigError(f"configuration file was not found: {target}")
        return cls.from_dict(json.loads(target.read_text(encoding="utf-8")))
