"""Skeleton graph of Branch.Cut.

A line-by-line port of the delivered ``graph_handling/graph_handling.py``
(2025-06-04 version): ``to_graph`` on its default-flag path, ``num_nei``,
``compute_path_length``, ``coord_to_int``, ``tip2tip_score`` and ``draw``.

The library calls and their order are kept, because the order of nodes, edges
and neighbors decides every tie downstream. This is **not** the graph builder
of ``branch.track``: that one ports a different ``to_graph`` (root disk and
attach edges, no triangle pruning), and the two must not be exchanged.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import skan
from skimage import morphology

from .contracts import CutError


def num_nei(graph: nx.Graph, node) -> int:
    """Number of neighbors of ``node``; a self-loop counts the node once."""
    return len([v for v in graph[node]])


def compute_path_length(path_coordinates: np.ndarray):
    """Euclidean length of an ordered pixel path of shape ``(n, 2)``."""
    plus = path_coordinates[1:]
    minus = path_coordinates[:-1]
    dist = np.linalg.norm(plus - minus, axis=-1)
    return np.sum(dist)


def coord_to_int(node):
    """A node as integer ``(row, column)``, truncating a float node toward zero.

    The delivered function tries ``int(x.item())`` and falls back to
    ``int(x)``; both give the same integers for numpy scalars and Python
    numbers, which are the only node types this graph holds.
    """
    return int(node[0]), int(node[1])


def to_graph(skeleton_img: np.ndarray) -> nx.Graph:
    """Turn a skeleton image into a graph of path endpoints.

    Nodes are ``(row, column)`` tuples of Python integers. Each edge carries
    ``length`` and ``coordinates`` (the ordered pixels of the path, both
    endpoints included). Three rules of the delivered code are kept:

    * a path whose two ends coincide is kept as a self-loop only when it has
      more than 5 pixels;
    * a second path between two already-joined nodes, and a short closed
      path, are split at their middle pixel, which becomes a node;
    * a node with exactly two neighbors that are themselves joined, when the
      three edges of that triangle have no interior pixel, is removed.
    """
    skel_object = skan.Skeleton(morphology.skeletonize(skeleton_img))

    g = nx.Graph()
    path_lengths = None

    for n in range(skel_object.n_paths):
        path = skel_object.path_coordinates(n)
        u, v = tuple(path[0]), tuple(path[-1])
        u = (u[0].item(), u[1].item())
        v = (v[0].item(), v[1].item())
        g.add_node(u)
        g.add_node(v)
        if not g.has_edge(u, v) and (u != v or path.shape[0] > 5):
            if path_lengths is None:
                # The delivered code calls path_lengths() for every path; the
                # values are the same, so they are computed once.
                path_lengths = skel_object.path_lengths()
            g.add_edge(u, v, idx=n, length=path_lengths[n], coordinates=path)
        else:
            # Two nodes joined by more than one path: an artificial node is
            # added in the middle of the path.
            if (path.shape[0] == 2 and np.all(path[0] == path[-1])) or (path.shape[0] > 2):
                head = path.shape[0] // 2
                w = tuple(path[head])
                w = (w[0].item(), w[1].item())
                g.add_edge(u, w, length=compute_path_length(path[:head + 1]),
                           coordinates=path[:head + 1])
                g.add_edge(w, v, length=compute_path_length(path[head:]),
                           coordinates=path[head:])

    nodes_to_delete = []
    for n in g:
        if num_nei(g, n) == 2:
            v, w = [z for z in g[n]]
            if g.has_edge(v, w):
                if np.concatenate([g[n][v]['coordinates'][1:-1],
                                   g[v][w]['coordinates'][1:-1],
                                   g[w][n]['coordinates'][1:-1]]).shape[0] == 0:
                    nodes_to_delete.append(n)

    for n in nodes_to_delete:
        if n in g:
            g.remove_node(n)

    return g


def tip2tip_score(graph: nx.Graph) -> nx.Graph:
    """Count, on every edge, the tip-to-tip shortest paths that use it.

    Edges need a ``length``. The count is written as the edge attribute
    ``tip2tip``, in place.

    The delivered code calls ``dict(nx.shortest_path(graph, weight='length'))``.
    With no source and no target, networkx 3.4.2 computes exactly
    ``dict(nx.all_pairs_dijkstra_path(graph, weight='length'))`` and warns that
    the return type will change in 3.5. The direct call gives the same paths
    without depending on that change.
    """
    tips = [n for n in graph.nodes if num_nei(graph, n) == 1]
    for e in graph.edges:
        graph.edges[e]['tip2tip'] = 0
    p = dict(nx.all_pairs_dijkstra_path(graph, weight='length'))
    for i in range(len(tips)):
        if tips[i] in p.keys():
            for j in range(i + 1, len(tips)):
                if tips[j] in p[tips[i]].keys():
                    path = p[tips[i]][tips[j]]
                    for k in range(len(path) - 1):
                        graph.edges[(path[k], path[k + 1])]['tip2tip'] += 1
    return graph


def draw(graph: nx.Graph, shape, mode: str = 'tip2tip') -> np.ndarray:
    """Paint an edge attribute (``mode``) on a float canvas.

    Edges are painted in node order, then neighbor order, so a pixel shared by
    several edges keeps the value of the last one painted. ``mode='brut'``
    paints 1 on every edge.

    One difference from the delivered function: it swallows any error of one
    edge and leaves that edge unpainted. Here a missing attribute or a
    coordinate outside the canvas raises :class:`CutError`. Neither can occur
    on the production path, where every edge has been scored and every
    coordinate comes from the frame itself.
    """
    canvas = np.zeros(shape, dtype='float')
    for n in nx.nodes(graph):
        nei = list(nx.neighbors(graph, n))
        for v in nei:
            coord = np.floor(graph[n][v]['coordinates']).astype(int)
            try:
                if not mode == 'brut':
                    canvas[coord[:, 0], coord[:, 1]] = graph[n][v][mode]
                else:
                    canvas[coord[:, 0], coord[:, 1]] = 1
            except (KeyError, IndexError) as exc:
                raise CutError(
                    f"cannot paint edge {n}-{v} in mode {mode!r}: {exc!r}. The delivered "
                    "code skips such an edge silently; Branch.Cut refuses instead."
                ) from exc
    return canvas
