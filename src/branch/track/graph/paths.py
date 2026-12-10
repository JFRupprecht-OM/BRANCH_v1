"""Shortest paths through a skeleton graph, and their pixel coordinates.

It lives under the ``graph`` subpackage so ``paths`` remains distinct from
``branch.shared.paths``, which owns filesystem path resolution.

This is the memory and time hot spot. ``all_pairs_paths`` is an all-pairs
Dijkstra weighted by edge length, so it costs ``O(N^2 log N)`` per frame and its
result dominates memory. M1 measured graph construction plus this step at 26% of
total runtime.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

Node = Tuple[int, int]
CoordinateIndex = Dict[Node, Dict[Node, np.ndarray]]


class PathError(ValueError):
    """Raised when a path cannot be resolved against a graph."""


def all_pairs_paths(graph) -> Dict[Node, Dict[Node, List[Node]]]:
    """Shortest path between every reachable pair, weighted by edge length.

    Returns a plain dict of dicts. ``networkx.shortest_path`` will return an
    iterator from 3.5 onward; wrapping in ``dict`` is the migration networkx
    itself recommends, and it matches what the reference stored. The warning is
    suppressed only around this call, because the recommended form is already in
    use and the notice would otherwise fire once per frame.
    """
    import warnings

    import networkx as nx

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module="networkx")
        return dict(nx.shortest_path(graph, weight="length"))


def coordinate_index(graph) -> CoordinateIndex:
    """Map ``node -> neighbour -> the pixel path between them``.

    The reference precomputes this once per frame instead of reaching into the
    graph for every lookup, which is the single largest constant-factor win in
    the tracking stage.
    """
    return {u: {v: graph[u][v]["coordinates"] for v in graph[u]} for u in graph}


def path_coordinates(index: CoordinateIndex, path: Sequence[Node]) -> np.ndarray:
    """Concatenate the pixel paths along a node sequence, oriented start to end.

    Each stored edge runs in an arbitrary direction, so a segment is reversed
    when its first pixel is the *second* node. Interior duplicates are dropped
    by skipping the first pixel of every segment after the first, which is why
    the result is a clean polyline rather than one with repeated joints.
    """
    segments = []
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        if v in index.get(u, {}):
            coordinates = index[u][v]
        elif u in index.get(v, {}):
            coordinates = index[v][u]
        else:
            raise PathError(f"no edge between {u} and {v}; the coordinate index is incomplete")
        if np.all(coordinates[0] == np.asarray(v)):
            coordinates = coordinates[::-1]
        if i > 0:
            coordinates = coordinates[1:]
        segments.append(coordinates)
    if not segments:
        return np.zeros((0, 2))
    return np.concatenate(segments)


def path_length(coordinates: np.ndarray) -> float:
    """Summed Euclidean distance along an ordered pixel path."""
    array = np.asarray(coordinates)
    if array.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(array[1:] - array[:-1], axis=-1)))
