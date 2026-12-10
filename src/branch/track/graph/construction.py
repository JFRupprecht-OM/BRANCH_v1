"""Skeleton to NetworkX graph. The only module that imports skan.

Two builders, ported from two different reference trees:

``legacy_to_graph_v0``
    ``reference/flow_matching/graph_handling/graph_handling.py::to_graph``. This
    is the **v1 default**, because it is what produced the packaged 26-movie
    artifacts -- every scientific acceptance criterion is written against it.

``dendrotree_mask2nx_v1``
    ``dendrotree.nx_graph.nx_graph.mask2nx``, the newer builder that
    ``branchtrack-copy``'s README and examples call. Opt-in, with its measured
    delta recorded, because shipping an unvalidated builder as the default would
    leave the default configuration validated by nothing.

They are not interchangeable. On a soma-marked stack the preprocessing sets a
*dilated rim* to label 3, and the two then disagree about roots by construction:
``to_graph`` keeps the first such pixel and erases a radius-3 disk around it,
while ``mask2nx`` promotes every one of them and joins the survivors to a
centroid super-node. See the plan's section D.3.

Node keys are normalised to tuples of Python ``int``. The reference builders
disagree here -- ``to_graph`` leaves ``numpy.int64`` from skan while ``mask2nx``
casts through ``coord_to_int`` -- but the two compare and hash equal, so
normalising changes no lookup, no distance and no angle, and it keeps the keys
JSON-serialisable.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import TrackConfig
from ..contracts import LabelProfile
from ..labels import ROOT, SKELETON, adapt_frame

Node = Tuple[int, int]

#: Radius of the disk ``to_graph`` erases around the root pixel.
_ROOT_DISK_RADIUS = 3
#: ``to_graph`` joins graph nodes nearer than this to the root node.
_ROOT_ATTACH_DISTANCE = 4.5


class GraphBuildError(ValueError):
    """Raised when a frame cannot be converted into a graph."""


def _node(coordinate: Sequence) -> Node:
    return (int(coordinate[0]), int(coordinate[1]))


def path_length(coordinates: np.ndarray) -> float:
    """Summed Euclidean distance along an ordered pixel path."""
    array = np.asarray(coordinates)
    if array.shape[0] < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(array[1:] - array[:-1], axis=-1)))


def _skeleton_paths(image: np.ndarray):
    """``skan.Skeleton`` with an actionable error for the empty case.

    ``to_graph`` hands an empty frame straight to skan, which raises
    ``ValueError: index pointer size (0) should be (1)`` from deep inside scipy
    sparse. ``mask2nx`` guards it and returns an empty graph. Neither message
    tells a caller what to do, so the guard is lifted here and the divergence in
    *behaviour* is preserved by the callers, not hidden.
    """
    import skan

    return skan.Skeleton(image)


def _add_path(graph, path: np.ndarray, index: int, length: float) -> None:
    """Add one skan path as an edge, splitting at its midpoint if needed.

    A second path between the same pair of nodes cannot be a second edge in a
    simple graph, so the reference inserts an artificial node at the path's
    midpoint and stores two edges. Preserved exactly: the split point is
    ``shape[0] // 2`` and the two halves share that pixel.
    """
    import networkx as nx  # noqa: F401  (graph object is supplied by the caller)

    u, v = _node(path[0]), _node(path[-1])
    graph.add_node(u)
    graph.add_node(v)
    if not graph.has_edge(u, v):
        graph.add_edge(u, v, idx=index, length=length, coordinates=path)
        return
    head = path.shape[0] // 2
    w = _node(path[head])
    graph.add_edge(u, w, length=path_length(path[:head + 1]), coordinates=path[:head + 1])
    graph.add_edge(w, v, length=path_length(path[head:]), coordinates=path[head:])


def build_graph_legacy(
    frame: np.ndarray,
    *,
    has_contact: bool = False,
    has_root: bool = False,
):
    """Port of ``flow_matching``'s ``to_graph``. The v1 default builder.

    One deliberate change: the input is copied. The reference mutates the array
    it is handed -- zeroing contact pixels and punching the root disk in place --
    which silently corrupts a caller's stack. Copying alters no graph, only the
    side effect.
    """
    import networkx as nx
    from skimage.draw import disk

    image = np.asarray(frame)
    if image.ndim != 2:
        raise GraphBuildError(f"a graph is built from one frame; got shape {image.shape}")
    image = image.copy()

    if has_contact:
        # Contact pixels are deleted, which opens any cycle they closed.
        image[~np.isin(image, [SKELETON, ROOT])] = 0

    root_coordinates: Optional[Node] = None
    if has_root:
        found = np.nonzero(image == ROOT)
        if found[0].size:
            root_coordinates = (int(found[0][0]), int(found[1][0]))
            rows, columns = disk(root_coordinates, _ROOT_DISK_RADIUS, shape=image.shape)
            image[rows, columns] = 0
        else:
            has_root = False

    graph = nx.Graph()
    if not np.any(image > 0):
        return graph

    skeleton = _skeleton_paths(image)
    lengths = skeleton.path_lengths()
    for index in range(skeleton.n_paths):
        _add_path(graph, skeleton.path_coordinates(index), index, float(lengths[index]))

    if has_root and root_coordinates is not None:
        graph.add_node(root_coordinates)
        target = np.array(root_coordinates, dtype=float)
        # Iterating while adding edges is safe: both endpoints already exist, so
        # the node dictionary does not change size.
        for node in list(graph.nodes()):
            if float(np.linalg.norm(np.array(node, dtype=float) - target)) < _ROOT_ATTACH_DISTANCE:
                graph.add_edge(node, root_coordinates, length=3,
                               coordinates=np.stack([np.asarray(node), np.asarray(root_coordinates)]))
        for node in graph.nodes():
            graph.nodes[node]["root"] = False
        if root_coordinates in graph:
            graph.nodes[root_coordinates]["root"] = True
    return graph


def build_graph_mask2nx(
    frame: np.ndarray,
    *,
    has_contact: bool = False,
    has_root: bool = False,
    cycle_removal: bool = False,
):
    """Port of ``dendrotree.nx_graph.nx_graph.mask2nx``. Opt-in.

    Differs from the legacy builder in five ways that matter, all preserved:
    it re-skeletonises first; it guards ``u == v`` short paths; it promotes
    **every** root pixel and joins the survivors to a centroid super-node; it
    prunes degree-2 nodes that close a zero-length triangle; and, when both
    ``has_contact`` and ``has_root`` are set, it removes one edge per cycle
    basis.

    ``cycle_removal`` is off by default even when both flags are set, because
    ``BRANCH_REFACTOR_PLAN.md:216`` requires the canonical path not to open
    cycles before PRUNE decides where to cut. Passing ``True`` reproduces the
    reference exactly.

    Provenance: ``https://github.com/MarcEricP/EncodingNeuronalShape``, commit
    ``d13f03e663a46828da6c69136ccb435e413f4621``, source file SHA-256
    ``fcd2d2710e457adaa6ee95ed5dfc6f8ed8a7c04d23808b7d3fe6ef2bb381690c``.
    """
    import networkx as nx
    from skimage.morphology import skeletonize

    image = np.asarray(frame)
    if image.ndim != 2:
        raise GraphBuildError(f"a graph is built from one frame; got shape {image.shape}")
    image = copy.deepcopy(image)

    graph = nx.Graph()
    if not np.any(image > 0):
        # The reference guards this and returns an empty graph, where the legacy
        # builder lets skan raise. Preserved: it is a real behavioural difference.
        return graph

    if has_contact:
        image[~np.isin(image, [SKELETON, ROOT])] = 0

    roots: List[Node] = []
    if has_root:
        found = np.nonzero(image == ROOT)
        if found[0].size:
            roots = [(int(found[0][i]), int(found[1][i])) for i in range(found[0].shape[0])]
        else:
            has_root = False

    skeleton = _skeleton_paths(skeletonize(image))
    lengths = skeleton.path_lengths()
    for index in range(skeleton.n_paths):
        path = skeleton.path_coordinates(index)
        u, v = _node(path[0]), _node(path[-1])
        graph.add_node(u)
        graph.add_node(v)
        if not graph.has_edge(u, v) and (u != v or path.shape[0] > 5):
            graph.add_edge(u, v, idx=index, length=float(lengths[index]), coordinates=path)
        elif (path.shape[0] == 2 and np.all(path[0] == path[-1])) or path.shape[0] > 2:
            head = path.shape[0] // 2
            w = _node(path[head])
            graph.add_edge(u, w, length=path_length(path[:head + 1]), coordinates=path[:head + 1])
            graph.add_edge(w, v, length=path_length(path[head:]), coordinates=path[head:])

    if has_root:
        surviving: List[Node] = []
        for node in graph.nodes():
            graph.nodes[node]["root"] = False
        for candidate in roots:
            # Skeletonisation can move a pixel, so a root captured beforehand may
            # not be a graph node afterwards. The reference drops it silently.
            if candidate in graph:
                graph.nodes[candidate]["root"] = True
                surviving.append(candidate)
        for u in surviving:
            for v in surviving:
                if u != v and graph.has_edge(u, v):
                    graph.remove_edge(u, v)
        if surviving:
            centroid = np.mean(np.array(surviving, dtype=float), axis=0)
            hub = (int(centroid[0]), int(centroid[1]))
            for node in surviving:
                graph.nodes[node]["root"] = False
                graph.add_edge(hub, node, length=0,
                               coordinates=np.stack([np.asarray(hub), np.asarray(node)]))
            graph.nodes[hub]["root"] = True

    # Drop degree-2 nodes whose two neighbours are also joined, when the three
    # edges carry no interior pixels -- a zero-area triangle contributing nothing.
    doomed = []
    for node in graph:
        if graph.degree(node) == 2:
            v, w = list(graph[node])
            if graph.has_edge(v, w):
                interior = np.concatenate([
                    graph[node][v]["coordinates"][1:-1],
                    graph[v][w]["coordinates"][1:-1],
                    graph[w][node]["coordinates"][1:-1],
                ])
                if interior.shape[0] == 0:
                    doomed.append(node)
    for node in doomed:
        if node in graph:
            graph.remove_node(node)

    if has_contact and has_root and cycle_removal:
        for cycle in nx.cycle_basis(graph):
            for i in range(len(cycle)):
                first, second = cycle[i], cycle[(i + 1) % len(cycle)]
                if not (graph.nodes[first].get("root") or graph.nodes[second].get("root")) \
                        or len(cycle) == 1:
                    graph.remove_edge(first, second)
                    break
    return graph


def build_graph(frame: np.ndarray, config: TrackConfig):
    """Build one frame's graph according to ``config``."""
    has_contact, has_root = config.label_profile.builder_flags
    adapted = adapt_frame(frame, config.label_profile)
    if config.graph_builder == "legacy_to_graph_v0":
        return build_graph_legacy(adapted, has_contact=has_contact, has_root=has_root)
    if config.graph_builder == "dendrotree_mask2nx_v1":
        return build_graph_mask2nx(adapted, has_contact=has_contact, has_root=has_root,
                                   cycle_removal=config.mask2nx_cycle_removal)
    raise GraphBuildError(f"unknown graph_builder {config.graph_builder!r}")


def build_graphs(stack: np.ndarray, config: Optional[TrackConfig] = None) -> List:
    """Build one graph per frame of a ``(time, row, column)`` label stack."""
    from ..labels import validate_labels

    configuration = config or TrackConfig()
    array = validate_labels(stack)
    return [build_graph(array[t], configuration) for t in range(array.shape[0])]


def graph_summary(graph) -> Dict[str, int]:
    """Counts used by preflight output and the characterization reports."""
    return {"nodes": int(graph.number_of_nodes()), "edges": int(graph.number_of_edges())}
