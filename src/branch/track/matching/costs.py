"""Pairwise costs for the two linking stages.

Basis linking is geometric: Euclidean distance plus a weighted angular
difference. Tip linking is structural: how well the pixel path from a tracked
basis to the tip in one frame overlaps the corresponding path in the next.

That second cost is the method's actual idea. Two tips that look identical in
isolation are told apart by *what they hang off*, which is why the tracker beats
a single-particle tracker on a branched network.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ..graph.paths import path_coordinates

Node = Tuple[int, int]
Basis = Tuple[Node, Node]


def euclidian_dist(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``(N, M)`` Euclidean distances between two coordinate sets.

    Spelled as the reference spells it, misspelling included, so a reader
    diffing the two finds the same name.
    """
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


def angle_dist(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``(N, M)`` absolute angular differences, wrapped into ``[0, pi]``.

    ``|((a - b + pi) mod 2pi) - pi|``, so a difference of ``2pi - 0.1`` scores
    ``0.1`` rather than nearly ``2pi``.
    """
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    return np.abs(np.mod(a[:, None] - b[None, :] + np.pi, 2 * np.pi) - np.pi)


def jaccard(first: np.ndarray, second: np.ndarray, tolerance: float) -> float:
    """Symmetric overlap of two pixel paths within ``tolerance``.

    Equals the manuscript's ``m / (m + 2u)``: the reference halves the
    intersection count, and ``(m/2) / ((m/2) + u)`` is the same number, so the
    factor of two penalising unmatched points is in the published definition
    rather than an implementation artefact.

    Builds the full ``|A| x |B|`` distance matrix, which M1 measured as the
    dominant cost of the tip stage at 37 % of runtime. A spatial index would be
    faster but must first be shown to leave every link decision unchanged.
    """
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.shape[0] == 0 or b.shape[0] == 0:
        # Divergence, recorded rather than "fixed": the reference raises here
        # (`np.min` over a zero-size axis) while this returns 0.0, i.e. the
        # maximal dissimilarity `1 - jaccard`. Unreachable today -- a tip is
        # never its own rooting basis, so neither path is ever empty -- and the
        # 26-movie byte agreement is the evidence that the reachable behaviour
        # is right. If branch reconstruction makes it reachable, decide then
        # with a case that exercises it, rather than guessing now.
        return 0.0
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    a_in_b = distances.min(axis=1) < tolerance
    b_in_a = distances.min(axis=0) < tolerance
    matched = (np.sum(a_in_b) + np.sum(b_in_a)) / 2.0
    unmatched = np.sum(~a_in_b) + np.sum(~b_in_a)
    if matched + unmatched == 0:
        return 0.0
    return float(matched / (matched + unmatched))


def basis_cost_matrix(
    positions_t: np.ndarray,
    positions_t1: np.ndarray,
    *,
    distance_thresh: float,
    max_angle: float,
    angle_weight: float,
) -> np.ndarray:
    """Cost of linking each basis in one frame to each basis in the next.

    ``cost = euclid + angle_weight * angle_dist``, with ``inf`` outside either
    gate. Note the manuscript prints ``d + 10`` for this; its own commented-out
    equation and the code both say ``d + 10 * d_angle``, and the code wins.

    ``positions`` are ``(n, 3)`` arrays of ``[row, column, angle]``.
    """
    a = np.asarray(positions_t, dtype=float)
    b = np.asarray(positions_t1, dtype=float)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]))
    distance = euclidian_dist(a[:, :2], b[:, :2])
    distance[distance > distance_thresh] = np.inf
    angular = angle_dist(a[:, 2], b[:, 2])
    angular[angular > max_angle] = np.inf
    return distance + angle_weight * angular


def rooting_bases(
    floating_nodes: Sequence[Node],
    basis_nodes: Sequence[Basis],
    shortest_paths: Mapping[Node, Mapping[Node, Sequence[Node]]],
) -> Tuple[Dict[Node, List[Basis]], Dict[Basis, List[Node]]]:
    """Which bases root which tips, and the reverse.

    A basis roots a tip when the shortest path between them passes through no
    *other* basis. That restriction is what makes the structural cost local: a
    tip is compared against its own nearest anchor, not against one three
    junctions away.

    Port of ``structure_based_point_tracking.get_base``, with the reference's
    ``list.index`` scans replaced by dictionaries. Behaviour is unchanged; the
    reference's version is quadratic inside a triple loop.
    """
    undirected = {u for u, _ in basis_nodes}
    basis_to_floating: Dict[Basis, List[Node]] = {basis: [] for basis in basis_nodes}
    floating_to_basis: Dict[Node, List[Basis]] = {}

    for node in floating_nodes:
        floating_to_basis[node] = []
        reachable = shortest_paths.get(node, {})
        for basis in basis_nodes:
            path = reachable.get(basis[0])
            if path is None:
                continue
            if any(interior in undirected for interior in path[1:-1]):
                continue
            floating_to_basis[node].append(basis)
            basis_to_floating[basis].append(node)
    return floating_to_basis, basis_to_floating


def structure_distance_matrix(
    nodes_t: Sequence[Node],
    nodes_t1: Sequence[Node],
    basis_mapping: Mapping[Basis, Basis],
    shortest_paths_t: Mapping,
    shortest_paths_t1: Mapping,
    index_t: Mapping,
    index_t1: Mapping,
    *,
    pixel_dist_accepted: float = 5.0,
) -> np.ndarray:
    """``1 - jaccard`` between the basis-to-tip paths in consecutive frames.

    Only pairs sharing a *tracked* basis are comparable, so most entries stay
    ``inf``. Where several shared bases exist the smallest dissimilarity wins.

    Port of ``compute_structure_distance``, with a positional lookup replacing
    the reference's ``nodes_t1.index(...)`` inside the innermost loop.
    """
    floating_t, _ = rooting_bases(nodes_t, list(basis_mapping.keys()), shortest_paths_t)
    _, basis_t1 = rooting_bases(nodes_t1, list(basis_mapping.values()), shortest_paths_t1)
    position = {node: j for j, node in enumerate(nodes_t1)}

    matrix = np.inf * np.ones((len(nodes_t), len(nodes_t1)))
    for i, node in enumerate(nodes_t):
        for basis in floating_t[node]:
            partner = basis_mapping[basis]
            path_t = path_coordinates(index_t, shortest_paths_t[basis[0]][node])
            for other in basis_t1.get(partner, ()):
                j = position.get(other)
                if j is None:
                    continue
                path_t1 = path_coordinates(index_t1, shortest_paths_t1[partner[0]][other])
                dissimilarity = 1.0 - jaccard(path_t, path_t1, pixel_dist_accepted)
                if dissimilarity < matrix[i, j]:
                    matrix[i, j] = dissimilarity
    return matrix


def tip_cost_matrix(
    nodes_t: Sequence[Node],
    nodes_t1: Sequence[Node],
    basis_mapping: Mapping[Basis, Basis],
    shortest_paths_t: Mapping,
    shortest_paths_t1: Mapping,
    index_t: Mapping,
    index_t1: Mapping,
    graph_t,
    graph_t1,
    *,
    max_angle: float,
    max_dist: float,
    pixel_dist_accepted: float = 5.0,
) -> np.ndarray:
    """Structural dissimilarity, gated by tip angle and displacement."""
    from ..graph.detection import chord_angle

    if not nodes_t or not nodes_t1:
        return np.zeros((len(nodes_t), len(nodes_t1)))

    matrix = structure_distance_matrix(
        nodes_t, nodes_t1, basis_mapping, shortest_paths_t, shortest_paths_t1,
        index_t, index_t1, pixel_dist_accepted=pixel_dist_accepted)

    angles_t = np.array([chord_angle(u, next(iter(graph_t[u]))) for u in nodes_t])
    angles_t1 = np.array([chord_angle(u, next(iter(graph_t1[u]))) for u in nodes_t1])
    matrix[angle_dist(angles_t, angles_t1) > max_angle] = np.inf
    matrix[euclidian_dist(np.array(nodes_t, dtype=float),
                          np.array(nodes_t1, dtype=float)) > max_dist] = np.inf
    return matrix
