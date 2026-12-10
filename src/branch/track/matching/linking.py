"""Cost assembly, the movie-wide rescale, and per-frame assignment.

Separate from ``matching.assignment`` on purpose: the rescale is a **movie-level**
property and burying it in the solver would hide the most surprising thing about
this tracker.

The rescale takes the minimum and maximum finite cost over *every frame pair*,
maps that range onto ``[0, cost_int_factor]``, and expresses the birth and death
prices as fractions of it. So the linking of frame ``t`` depends on every other
frame in the input: truncating or extending the frame range changes the result.
That is non-causal batch behaviour, it is the reference's, and it is why
``run.json`` records both the frame range and the ``(min, max)`` pair actually
used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .assignment import flow_match, tied_decisions
from ..config import TrackConfig
from ..contracts import Link


class LinkingError(ValueError):
    """Raised when a movie cannot be linked."""


@dataclass
class RescaleReport:
    """The movie-wide rescale actually applied."""

    minimum: float
    maximum: float
    int_factor: int
    birth: int
    death: int
    finite_costs: int
    degenerate: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {"min": self.minimum, "max": self.maximum, "int_factor": self.int_factor,
                "birth": self.birth, "death": self.death,
                "finite_costs": self.finite_costs, "degenerate": self.degenerate}


@dataclass
class LinkingResult:
    """Per-frame-pair matchings plus the rescale that produced them.

    ``links`` are **diagnostics**. They are read off the same matrices the
    solver saw, after it had already decided, so they cannot influence the
    assignment -- a property a test proves rather than asserts.
    """

    forward: List[np.ndarray] = field(default_factory=list)
    backward: List[np.ndarray] = field(default_factory=list)
    rescale: Optional[RescaleReport] = None
    tied: List[int] = field(default_factory=list)
    links: List[Link] = field(default_factory=list)


def rescale_costs(
    matrices: Sequence[np.ndarray],
    *,
    birth_cost: float,
    death_cost: float,
    int_factor: int = 1000,
) -> Tuple[List[np.ndarray], RescaleReport]:
    """Map every cost onto ``[0, int_factor]`` using the movie-wide range.

    Raises rather than guessing when there is nothing to scale:

    * **no finite cost anywhere** -- the reference dies on ``np.max`` of an empty
      array (``structure_based_point_tracking.py:101``) with a message that names
      neither the cause nor the fix;
    * **``max == min``** -- and this one is worse than a crash. The reference
      computes ``1000 / 0``, which is ``inf``; ``(cost - min) * inf`` is ``nan``;
      and ``flow_match`` tests ``nan < inf``, which is False, so it adds **no
      candidate edge at all**. Two bases at an identical position with an
      identical angle then come out as a death plus a birth in two different
      tracks. The perfect-match case silently produces the worst answer, so this
      is refused explicitly instead of reproduced.
    """
    finite = [m[np.isfinite(m)] for m in matrices if m.size]
    finite = [f for f in finite if f.size]
    if not finite:
        raise LinkingError(
            "no admissible link anywhere in this movie: every candidate pair was rejected "
            "by the distance or angle gate. Check the frame range, the label profile, and "
            "the gating thresholds before widening them.")
    values = np.concatenate(finite)
    minimum, maximum = float(values.min()), float(values.max())
    birth = int(birth_cost * int_factor)
    death = int(death_cost * int_factor)

    if maximum == minimum:
        raise LinkingError(
            f"every admissible link in this movie costs exactly {minimum}, so the movie-wide "
            "rescale has no range to normalise against. The reference does not detect this: "
            "it divides by zero, turns the costs into NaN, and then links nothing at all, "
            "which puts identical detections into different tracks. Supply more than one "
            "frame pair, or widen the gates so the costs differ.")

    factor = int_factor / (maximum - minimum)
    rescaled = [(m - minimum) * factor for m in matrices]
    report = RescaleReport(minimum=minimum, maximum=maximum, int_factor=int_factor,
                           birth=birth, death=death, finite_costs=int(values.size))
    return rescaled, report


def link_diagnostics(
    matrix: np.ndarray,
    forward: np.ndarray,
    frame: int,
    kind: str,
) -> List[Link]:
    """One :class:`Link` per accepted assignment, read off the solved matrix.

    Three numbers per link, and none of them is a probability -- ``min_cost_flow``
    returns an assignment, not a posterior, and plan section A.7 forbids
    manufacturing one:

    * ``cost`` is the **rescaled** float the solver quantised with ``int()``,
      so it is directly comparable to the birth and death prices. The raw cost
      is ``cost / factor + min``, both recorded in ``run.json``.
    * ``second_best_local_cost`` is the second-lowest **admissible** cost in the
      same row -- a *local* statistic about one source detection, not the
      runner-up of the global flow. The name says so because the old one
      (``runner_up_cost``) invited reading it as assignment-level confidence.
    * ``gated_out`` counts the candidates the distance and angle gates removed,
      which is what distinguishes "one plausible partner" from "one survivor".

    Births and deaths produce no link: a link is an accepted assignment.
    """
    records = []
    for source, target in enumerate(forward):
        if target < 0:
            continue
        row = np.asarray(matrix[source], dtype=float)
        admissible = np.sort(row[np.isfinite(row)])
        records.append(Link(
            frame=int(frame), source_index=int(source), target_index=int(target),
            kind=kind, cost=float(row[int(target)]),
            second_best_local_cost=float(admissible[1]) if admissible.size > 1
            else float("inf"),
            gated_out=int(np.count_nonzero(~np.isfinite(row)))))
    return records


def link_stage(
    matrices: Sequence[np.ndarray],
    *,
    birth_cost: float,
    death_cost: float,
    int_factor: int = 1000,
    kind: str = "basis",
    record_links: bool = True,
) -> LinkingResult:
    """Rescale, then solve every frame pair.

    ``record_links`` only controls whether the diagnostics are *collected*. It
    is threaded so a test can compare the assignments with them on and off and
    show the two are identical, which is the acceptance criterion for adding
    them at all.
    """
    rescaled, report = rescale_costs(matrices, birth_cost=birth_cost,
                                     death_cost=death_cost, int_factor=int_factor)
    result = LinkingResult(rescale=report)
    for frame, matrix in enumerate(rescaled):
        forward, backward = flow_match(matrix, report.birth, report.death)
        result.forward.append(forward)
        result.backward.append(backward)
        result.tied.append(tied_decisions(matrix, report.death))
        if record_links:
            result.links.extend(link_diagnostics(matrix, forward, frame, kind))
    return result


def basis_mapping(
    forward: Sequence[np.ndarray],
    edges: Sequence[Sequence[Tuple]],
) -> List[Dict[Tuple, Tuple]]:
    """Bases linked across a frame pair, as ``edge_t -> edge_t1``.

    These are the anchors the tip stage compares paths against. The reference
    derives them by matching track ids after chaining; taking them straight from
    the ``forward`` matching is equivalent and avoids the round trip.
    """
    mappings = []
    for t, matching in enumerate(forward):
        mapping = {}
        for i, j in enumerate(matching):
            if j >= 0:
                mapping[edges[t][i]] = edges[t + 1][int(j)]
        mappings.append(mapping)
    return mappings


def link_bases(positions: Sequence[np.ndarray], config: TrackConfig,
               *, record_links: bool = True) -> LinkingResult:
    """Geometric linking of branch bases across every frame pair."""
    from .costs import basis_cost_matrix

    matrices = [
        basis_cost_matrix(positions[t], positions[t + 1],
                          distance_thresh=config.junction_distance_thresh,
                          max_angle=config.junction_max_angle,
                          angle_weight=config.junction_angle_weight)
        for t in range(len(positions) - 1)
    ]
    return link_stage(matrices, birth_cost=config.junction_birth_cost,
                      death_cost=config.junction_death_cost,
                      int_factor=config.cost_int_factor, kind="basis",
                      record_links=record_links)


def link_tips(
    tips: Sequence[Sequence[Tuple]],
    mappings: Sequence[Dict[Tuple, Tuple]],
    shortest_paths: Sequence,
    indices: Sequence,
    graphs: Sequence,
    config: TrackConfig,
    *,
    record_links: bool = True,
) -> LinkingResult:
    """Structural linking of branch tips, anchored on the tracked bases."""
    from .costs import tip_cost_matrix

    matrices = [
        tip_cost_matrix(tips[t], tips[t + 1], mappings[t],
                        shortest_paths[t], shortest_paths[t + 1],
                        indices[t], indices[t + 1], graphs[t], graphs[t + 1],
                        max_angle=config.tip_max_angle, max_dist=config.tip_max_dist,
                        pixel_dist_accepted=config.pixel_dist_accepted)
        for t in range(len(tips) - 1)
    ]
    return link_stage(matrices, birth_cost=config.tip_birth_cost,
                      death_cost=config.tip_death_cost,
                      int_factor=config.cost_int_factor, kind="tip",
                      record_links=record_links)
