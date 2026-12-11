"""Cycle search and cut selection of Branch.Cut.

A line-by-line port of the delivered ``tree_structure/acyclic_functions.py``
(2025-06-04 version), on the path the run script uses: ``make_graph`` and
``get_cut_points`` in graph mode (``skel=None``), with their helpers.

Function names, call order and tie-breaking are the delivered code's. Ties take
the first ``argmin``, and the order of cycles comes from networkx, so no call
is reordered or replaced. Two things differ, and only two:

* where the delivered code drops into ``pdb.set_trace()``, which hangs a batch
  run without a message, this module raises :class:`CutError`;
* ``get_cut_points`` also returns the value of each cut and whether the
  iteration cap stopped it, which the delivered function discards.
"""

from __future__ import annotations

from typing import List, NamedTuple, Tuple

import networkx as nx
import numpy as np
from skimage import measure

from .contracts import CutError
from .graph import coord_to_int, to_graph


class CutSearch(NamedTuple):
    """Result of one cut search.

    ``points`` is exactly what the delivered ``get_cut_points`` returns:
    ``np.array`` of the cut pixels in the order they were made, of shape
    ``(k, 2)``, or of shape ``(0,)`` when there is none.
    """

    points: np.ndarray
    values: Tuple[float, ...]
    capped: bool


def graph_from_cycle(cycles) -> nx.Graph:
    graph2 = nx.Graph()
    for (j, cycle) in zip(range(len(cycles)), cycles):
        for i in range(len(cycle) - 1):
            graph2.add_edge(cycle[i], cycle[i + 1])
            graph2[cycle[i]][cycle[i + 1]]['cycle'] = j + 1
        graph2.add_edge(cycle[-1], cycle[0])
        graph2[cycle[-1]][cycle[0]]['cycle'] = j + 1
    return graph2


def copy_edges_keys(graph_target: nx.Graph, graph_source: nx.Graph) -> nx.Graph:
    for e in graph_target.edges:
        for key in graph_source.edges[e].keys():
            graph_target.edges[e][key] = graph_source.edges[e][key]
    return graph_target


def order_cycles(cycles, graph_source: nx.Graph) -> List[list]:
    """Order the nodes of each cycle along the cycle.

    The cycle is re-found in the subgraph induced by its nodes, and the first
    basis cycle of that subgraph is kept, as in the delivered code. When the
    induced subgraph holds a chord, that first cycle can be a shorter one.
    """
    cycles_ordered = []
    for cyc in cycles:
        temp_graph = graph_source.subgraph(cyc)
        temp_cyc = nx.cycle_basis(temp_graph)
        if len(temp_cyc) == 0:
            raise CutError(
                f"no cycle found among the nodes of a basis cycle ({len(cyc)} nodes); "
                "the delivered code fails here with an IndexError")
        cycles_ordered.append(temp_cyc[0])
    return cycles_ordered


def delete_cycles_in_soma(cycles, soma_nodes) -> List[list]:
    """Drop the cycles whose nodes are all soma nodes."""
    temp_cycles = []
    for c in cycles:
        keep = False
        for n in c:
            if not (n in soma_nodes):
                keep = True
        if keep:
            temp_cycles.append(c)
    return temp_cycles


def _cycle_coordinates(c, graph_source: nx.Graph, soma_nodes, avoid_intersection: bool) -> list:
    """Pixel arrays of the edges of cycle ``c`` that are not soma-to-soma.

    With ``avoid_intersection`` the two end pixels of every edge are left out,
    so a graph node is never cut.
    """
    coord = []
    for i in range(len(c) - 1):
        if not (c[i] in soma_nodes and c[i + 1] in soma_nodes):
            if avoid_intersection:
                coord.append(graph_source[c[i]][c[i + 1]]['coordinates'][1:-1])
            else:
                coord.append(graph_source[c[i]][c[i + 1]]['coordinates'])

    if not (c[-1] in soma_nodes and c[0] in soma_nodes):
        if avoid_intersection:
            coord.append(graph_source[c[-1]][c[0]]['coordinates'][1:-1])
        else:
            coord.append(graph_source[c[-1]][c[0]]['coordinates'])
    return coord


def delete_minimal_cycles(cycles, graph_source: nx.Graph, soma_nodes,
                          avoid_intersection: bool = True):
    """Drop, in place, the cycles that have no pixel to cut."""
    to_del = []
    for j in range(len(cycles)):
        c = cycles[j]
        coord = _cycle_coordinates(c, graph_source, soma_nodes, avoid_intersection)
        coord = np.concatenate(coord)

        if coord.shape[0] == 0:
            to_del.append(j)
    to_del = sorted(to_del)[::-1]
    for a in to_del:
        del cycles[a]
    return cycles


def find_pixels_to_cut(cycles_ordered, graph_source: nx.Graph, age_mask: np.ndarray,
                       soma_nodes, avoid_intersection: bool = True):
    """The lowest pixel of each cycle.

    Returns ``(to_cut, cut_value, true_minimum)``, one entry per cycle. The
    pixel is the first ``argmin`` of ``age_mask`` over the cycle's pixels.
    ``true_minimum`` is false when the cycle has more than one pixel and they
    all carry the same value, so that the lowest pixel is arbitrary.
    """
    to_cut = []
    true_minimum = []  # states that the corresponding pixel to cut is indeed a minimum
    cut_value = []

    for k in range(len(cycles_ordered)):
        c = cycles_ordered[k]

        coord = _cycle_coordinates(c, graph_source, soma_nodes, avoid_intersection)
        coord = np.concatenate(coord)

        coord_int = coord.astype(int)

        coord_age = age_mask[coord_int[:, 0], coord_int[:, 1]]
        if coord_age.shape[0] == 0:
            raise CutError(
                "a cycle without any pixel to cut reached the cut selection; the "
                "delivered code stops in a debugger here")
        min_idx = np.argmin(coord_age)

        if not (np.any(coord_age > np.min(coord_age)) or coord_age.shape[0] == 1):
            true_minimum.append(False)
        else:
            true_minimum.append(True)

        to_cut.append(coord_int[min_idx])
        cut_value.append(coord_age[min_idx])

    to_cut = np.array(to_cut)
    cut_value = np.array(cut_value)
    true_minimum = np.array(true_minimum)

    return to_cut, cut_value, true_minimum


def delete_point_from_graph(coord_point, graph: nx.Graph) -> nx.Graph:
    """Remove every edge whose pixels, truncated to integers, include the point."""
    to_del = dict([])
    for e in graph.edges:

        if np.min(np.linalg.norm(graph.edges[e]['coordinates'].astype(int) - coord_point,
                                 axis=1)) == 0:
            to_del[e] = True

        else:
            to_del[e] = False

    for e in to_del.keys():
        if to_del[e]:
            graph.remove_edge(*e)

    return graph


def make_graph(skel: np.ndarray, soma: np.ndarray, soma_node_spacing: float = 3.5):
    """Build the frame graph and join its soma nodes to the soma centroid.

    Returns ``(graph, soma_nodes)``. A graph node inside ``soma`` becomes a
    soma node when it lies more than ``soma_node_spacing`` pixels from every
    soma node kept before it, in node order. Each soma node gets a zero-length
    edge to the centroid of ``soma``, a float node appended last to
    ``soma_nodes``. Without any soma pixel the list is empty.
    """
    skel = skel.astype(float)

    graph = to_graph(skel)

    if np.any(soma > 0):

        soma_nodes = []
        for n in nx.nodes(graph):
            x, y = coord_to_int(n)
            if len(soma_nodes) > 0:
                min_dist = np.min(np.linalg.norm(np.array([x, y]) - np.array(soma_nodes),
                                                 axis=-1))
            else:
                min_dist = np.inf
            if soma[x, y] and min_dist > soma_node_spacing:
                soma_nodes.append(n)

        # find centroid
        M = measure.moments(soma, order=1)
        centroid = (M[1, 0] / M[0, 0], M[0, 1] / M[0, 0])
        centroid = (centroid[0].item(), centroid[1].item())

        # adding edges with length 0 between the nodes in the soma
        for n in soma_nodes:
            graph.add_edge(n, centroid, idx=None, length=0,
                           coordinates=np.array([n, centroid]))

        soma_nodes.append(centroid)
    else:
        soma_nodes = []

    return graph, soma_nodes


def get_cut_points(age_mask_idx: np.ndarray, graph: nx.Graph, soma_nodes,
                   true_minimum_only: bool = True, avoid_intersection: bool = True,
                   max_iterations: int = 1000) -> CutSearch:
    """Cut cycles one pixel at a time until none is left to cut.

    Each iteration takes the minimum cycle basis weighted by edge length,
    finds the lowest pixel of every cycle, cuts the lowest of those, and
    recomputes the basis. With ``true_minimum_only`` a cycle whose pixels all
    carry the same value is not a candidate, and the search stops when no
    candidate is left. The search also stops after ``max_iterations``.
    """
    age_dil = age_mask_idx

    # finds minimal cycles
    cycles = nx.cycle_basis(graph)

    graph2 = graph_from_cycle(cycles)

    graph2 = copy_edges_keys(graph2, graph)

    cycles = nx.minimum_cycle_basis(graph2, weight='length')

    # orders the cycles
    cycles_ordered = order_cycles(cycles, graph2)

    # delete cycles that are completely in the soma
    cycles_ordered = delete_cycles_in_soma(cycles_ordered, soma_nodes)

    cycles_ordered = delete_minimal_cycles(cycles_ordered, graph2, soma_nodes,
                                           avoid_intersection=avoid_intersection)

    num_iter = 0

    res_cut_point = []
    res_cut_value = []

    while len(cycles_ordered) > 0 and num_iter < max_iterations:
        num_iter += 1
        # find the pixels in the skeleton where to cut
        to_cut_all, cut_value_all, true_minimum_all = find_pixels_to_cut(
            cycles_ordered, graph2, age_dil, soma_nodes,
            avoid_intersection=avoid_intersection)

        if not true_minimum_only:
            true_minimum_all = np.ones(true_minimum_all.shape[0], dtype=bool)

        to_cut = to_cut_all[true_minimum_all]
        cut_value = cut_value_all[true_minimum_all]

        if np.any(true_minimum_all):
            temp_idx = np.argmin(cut_value)
            cut_point = to_cut[temp_idx]

            res_cut_point.append(cut_point)
            res_cut_value.append(float(cut_value[temp_idx]))

            # delete edges from graph
            graph2 = delete_point_from_graph(cut_point, graph2)

            cycles = nx.minimum_cycle_basis(graph2, weight='length')

            # orders the cycles
            cycles_ordered = order_cycles(cycles, graph2)

            # delete cycles that are completely in the soma
            cycles_ordered = delete_cycles_in_soma(cycles_ordered, soma_nodes)

            cycles_ordered = delete_minimal_cycles(cycles_ordered, graph2, soma_nodes,
                                                   avoid_intersection=avoid_intersection)
        else:
            cycles_ordered = []

    capped = len(cycles_ordered) > 0
    return CutSearch(np.array(res_cut_point), tuple(res_cut_value), capped)
