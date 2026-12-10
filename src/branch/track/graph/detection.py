"""Tips, junctions and branch bases, with a defined order.

Definitions are the reference's and are not redefined here:

* a **tip** is a node of degree exactly 1;
* a **junction** is any node of degree != 1, which includes degree 0 and
  degree 2 -- an inherited quirk, kept because the packaged artifacts encode it;
* a **branch basis** is the directed pair ``(junction, neighbour)`` for an
  incident edge whose stored pixel path is longer than
  ``basis_min_edge_pixels``. Junctions are decomposed into bases because bases
  slide against one another as a branch grows.

The basis **angle** is the angle of the straight chord from the junction to the
far endpoint of the edge, not a local tangent. That is an approximation, and it
is the reference's.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import TrackConfig
from ..contracts import Detection

Node = Tuple[int, int]


def chord_angle(source: Node, target: Node) -> float:
    """``np.angle`` of the chord from ``source`` to ``target``.

    Row is the real part and column the imaginary part, matching
    ``np.angle(v[0] + 1j*v[1] - u[0] - 1j*u[1])`` in the reference. Note this
    means the angle is measured in (row, column) space, so it is not the
    screen-space angle a viewer would draw.
    """
    return float(np.angle(complex(target[0] - source[0], target[1] - source[1])))


def neighbour_count(graph, node) -> int:
    """Number of *distinct neighbours*, which is not the same as the degree.

    The reference counts ``len([v for v in graph[node]])``
    (``branchtrack.num_nei``), and networkx's ``degree`` counts a **self-loop
    twice**. A node whose only edge is a self-loop therefore has one neighbour
    but degree two, so ``degree`` would classify it as a junction where the
    reference calls it a tip.

    Self-loops are not hypothetical here: skan emits a closed path as an edge
    from a node to itself, so any small loop in the skeleton produces one. On
    the real corpus this changed the tip count on 2 of 11 frames in the first
    movie tested. None of the synthetic fixtures contains a self-loop, so this
    was invisible to every unit test.
    """
    return len(graph[node])


def split_nodes(graph) -> Tuple[List[Node], List[Node]]:
    """Partition graph nodes into ``(tips, junctions)`` by neighbour count."""
    tips, junctions = [], []
    for node in graph:
        (tips if neighbour_count(graph, node) == 1 else junctions).append(node)
    return tips, junctions


def basis_pairs(graph, junctions: Sequence[Node], min_edge_pixels: int = 4) -> List[Tuple[Node, Node]]:
    """Directed ``(junction, neighbour)`` pairs that qualify as bases.

    An edge whose stored path has ``min_edge_pixels`` pixels or fewer produces
    no basis. The reference writes this as ``coordinates.shape[0] > 4``; a short
    stub is treated as part of the junction rather than as a branch.
    """
    pairs = []
    for u in junctions:
        for v in graph[u]:
            if graph[u][v]["coordinates"].shape[0] > min_edge_pixels:
                pairs.append((u, v))
    return pairs


def extract_detections(
    graph,
    frame: int,
    config: Optional[TrackConfig] = None,
) -> List[Detection]:
    """All detections in one frame, in the configured order.

    ``reference_insertion_v0`` -- the default -- preserves the graph's own
    iteration order, which is what the packaged artifacts encode.
    ``row_major_v1`` sorts on the full detection identity: for a basis that is
    ``(row_u, col_u, row_v, col_v)``, because position alone is **not** a total
    order. Measured on the real corpus, 219 bases occupy 84 distinct positions
    in a single frame, so sorting on ``(row, column)`` would leave most of them
    unordered and the result would depend on the sort's stability.
    """
    configuration = config or TrackConfig()
    tips, junctions = split_nodes(graph)
    pairs = basis_pairs(graph, junctions, configuration.basis_min_edge_pixels)

    detections: List[Detection] = []
    for node in tips:
        neighbours = list(graph[node])
        angle = chord_angle(node, neighbours[0]) if neighbours else None
        detections.append(Detection(frame=frame, index=0, kind="tip", node=node, angle=angle))
    for node in junctions:
        detections.append(Detection(frame=frame, index=0, kind="junction", node=node))
    for u, v in pairs:
        detections.append(Detection(frame=frame, index=0, kind="basis", node=u,
                                    edge_target=v, angle=chord_angle(u, v)))

    if configuration.detection_order == "row_major_v1":
        detections.sort(key=lambda d: (d.kind, d.identity))
    return _renumber(detections)


def _renumber(detections: Sequence[Detection]) -> List[Detection]:
    """Assign ``index`` per kind, in the order the detections now sit.

    Indices are per kind, because the assignment stages consume tips and bases
    as separate populations and the reference's ``track_id`` order follows the
    position within each.
    """
    counters: Dict[str, int] = {}
    renumbered = []
    for detection in detections:
        index = counters.get(detection.kind, 0)
        counters[detection.kind] = index + 1
        renumbered.append(Detection(frame=detection.frame, index=index, kind=detection.kind,
                                    node=detection.node, edge_target=detection.edge_target,
                                    angle=detection.angle))
    return renumbered


def of_kind(detections: Sequence[Detection], kind: str) -> List[Detection]:
    """Detections of one kind, in index order."""
    return sorted((d for d in detections if d.kind == kind), key=lambda d: d.index)


def basis_positions(detections: Sequence[Detection]) -> np.ndarray:
    """``(n, 3)`` array of ``[row, column, angle]`` for the bases.

    This is the layout the basis assignment consumes: position for the distance
    gate, angle for the angular gate and the weighted cost term.
    """
    bases = of_kind(detections, "basis")
    if not bases:
        return np.zeros((0, 3))
    return np.array([[float(b.node[0]), float(b.node[1]), float(b.angle)] for b in bases])


def tip_nodes(detections: Sequence[Detection]) -> List[Node]:
    """Tip graph nodes, in index order -- the reference's ``list_tips`` entry."""
    return [d.node for d in of_kind(detections, "tip")]


def basis_edges(detections: Sequence[Detection]) -> List[Tuple[Node, Node]]:
    """Basis ``(junction, neighbour)`` pairs, in index order."""
    return [(d.node, d.edge_target) for d in of_kind(detections, "basis")]


def detection_counts(detections: Sequence[Detection]) -> Dict[str, int]:
    counts = {kind: 0 for kind in ("tip", "junction", "basis")}
    for detection in detections:
        counts[detection.kind] += 1
    return counts
