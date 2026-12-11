"""Hand-computed tests of the cut selection.

Every graph here is built by hand, edge by edge, so the expected cut can be
read off the picture in the docstring. No skeleton library is involved.
"""

import unittest

import networkx as nx
import numpy as np

from branch.cut.contracts import CutError
from branch.cut.cycles import (
    CutSearch,
    copy_edges_keys,
    delete_cycles_in_soma,
    delete_minimal_cycles,
    delete_point_from_graph,
    find_pixels_to_cut,
    get_cut_points,
    graph_from_cycle,
    order_cycles,
)
from branch.cut.graph import compute_path_length


def line(start, stop):
    """The pixels of a horizontal or vertical segment, both ends included."""
    (r0, c0), (r1, c1) = start, stop
    if r0 == r1:
        step = 1 if c1 >= c0 else -1
        return np.array([[r0, c] for c in range(c0, c1 + step, step)])
    step = 1 if r1 >= r0 else -1
    return np.array([[r, c0] for r in range(r0, r1 + step, step)])


def add(graph, start, stop, pixels=None):
    pixels = line(start, stop) if pixels is None else np.array(pixels)
    graph.add_edge(start, stop, length=compute_path_length(pixels), coordinates=pixels)


def square():
    """One cycle, four nodes at the corners, three interior pixels per side::

        A(0,0) --- B(0,4)
          |          |
        D(4,0) --- C(4,4)
    """
    graph = nx.Graph()
    add(graph, (0, 0), (0, 4))
    add(graph, (0, 4), (4, 4))
    add(graph, (4, 4), (4, 0))
    add(graph, (4, 0), (0, 0))
    return graph


def ladder():
    """Two cycles that share the side B-E::

        A(0,0) --- B(0,4) --- C(0,8)
          |          |          |
        D(4,0) --- E(4,4) --- F(4,8)
    """
    graph = nx.Graph()
    add(graph, (0, 0), (0, 4))
    add(graph, (0, 4), (0, 8))
    add(graph, (4, 0), (4, 4))
    add(graph, (4, 4), (4, 8))
    add(graph, (0, 0), (4, 0))
    add(graph, (0, 4), (4, 4))
    add(graph, (0, 8), (4, 8))
    return graph


def flat(value=5.0, shape=(6, 10)):
    return np.full(shape, value)


class CutSelectionTests(unittest.TestCase):
    def test_the_planted_minimum_is_cut(self) -> None:
        age = flat()
        age[4, 2] = 1.0
        search = get_cut_points(age, square(), [])
        self.assertIsInstance(search, CutSearch)
        self.assertEqual(search.points.tolist(), [[4, 2]])
        self.assertEqual(search.values, (1.0,))
        self.assertFalse(search.capped)

    def test_a_graph_node_is_never_cut(self) -> None:
        """The lowest value sits on corner B; the cut goes to the lowest interior pixel."""
        age = flat()
        age[0, 4] = 0.1
        age[2, 4] = 1.0
        search = get_cut_points(age, square(), [])
        self.assertEqual(search.points.tolist(), [[2, 4]])
        self.assertEqual(search.values, (1.0,))

    def test_without_avoid_intersection_a_node_can_be_cut(self) -> None:
        age = flat()
        age[0, 4] = 0.1
        age[2, 4] = 1.0
        search = get_cut_points(age, square(), [], avoid_intersection=False)
        self.assertEqual(search.points.tolist()[0], [0, 4])

    def test_a_tie_takes_the_first_pixel_of_the_edge(self) -> None:
        """(0,1) and (0,3) tie on side A-B, stored from A to B: (0,1) comes first."""
        age = flat()
        age[0, 1] = 1.0
        age[0, 3] = 1.0
        search = get_cut_points(age, square(), [])
        self.assertEqual(search.points.tolist(), [[0, 1]])

    def test_a_flat_cycle_is_skipped_by_the_stability_rule(self) -> None:
        search = get_cut_points(flat(), square(), [], true_minimum_only=True)
        self.assertEqual(search.points.shape, (0,))
        self.assertEqual(search.values, ())
        self.assertFalse(search.capped)

    def test_a_cycle_without_any_value_is_skipped(self) -> None:
        """All +inf, as in a frame no age map covers."""
        search = get_cut_points(flat(np.inf), square(), [], true_minimum_only=True)
        self.assertEqual(search.points.shape, (0,))

    def test_a_flat_cycle_is_cut_by_the_tip_rule(self) -> None:
        graph = square()
        search = get_cut_points(flat(), graph, [], true_minimum_only=False)
        self.assertEqual(search.points.shape, (1, 2))
        row, column = search.points[0].tolist()
        corners = {(0, 0), (0, 4), (4, 4), (4, 0)}
        on_square = row in (0, 4) or column in (0, 4)
        self.assertTrue(on_square and (row, column) not in corners)
        self.assertEqual(search.values, (5.0,))

    def test_a_single_pixel_cycle_is_cut_even_without_a_value(self) -> None:
        """Only (0,1) can be cut; one pixel counts as a true minimum, even at +inf."""
        graph = nx.Graph()
        add(graph, (0, 0), (0, 2))
        add(graph, (0, 2), (1, 1), pixels=[[0, 2], [1, 1]])
        add(graph, (1, 1), (0, 0), pixels=[[1, 1], [0, 0]])
        search = get_cut_points(flat(np.inf, (3, 3)), graph, [])
        self.assertEqual(search.points.tolist(), [[0, 1]])
        self.assertEqual(search.values, (float("inf"),))

    def test_a_cycle_inside_the_soma_is_ignored(self) -> None:
        graph = square()
        age = flat()
        age[4, 2] = 1.0
        search = get_cut_points(age, graph, list(graph.nodes))
        self.assertEqual(search.points.shape, (0,))

    def test_an_edge_between_two_soma_nodes_is_not_a_candidate(self) -> None:
        """A and B are soma nodes: the minimum on A-B is passed over."""
        age = flat()
        age[0, 2] = 0.1
        age[2, 4] = 1.0
        search = get_cut_points(age, square(), [(0, 0), (0, 4)])
        self.assertEqual(search.points.tolist(), [[2, 4]])

    def test_two_cycles_are_cut_lowest_first(self) -> None:
        age = flat()
        age[0, 2] = 1.0   # left cycle, side A-B
        age[0, 6] = 2.0   # right cycle, side B-C
        age[2, 4] = 3.0   # shared side B-E
        search = get_cut_points(age, ladder(), [])
        self.assertEqual(search.points.tolist(), [[0, 2], [0, 6]])
        self.assertEqual(search.values, (1.0, 2.0))

    def test_the_basis_is_recomputed_after_each_cut(self) -> None:
        """The shared side is lowest: cutting it leaves the outer cycle, cut next."""
        age = flat()
        age[2, 4] = 0.5   # shared side B-E
        age[0, 2] = 1.0   # left cycle
        age[0, 6] = 2.0   # right cycle
        search = get_cut_points(age, ladder(), [])
        self.assertEqual(search.points.tolist(), [[2, 4], [0, 2]])
        self.assertEqual(search.values, (0.5, 1.0))

    def test_the_result_has_no_cycle_left(self) -> None:
        graph = ladder()
        age = flat()
        age[0, 2] = 1.0
        age[0, 6] = 2.0
        search = get_cut_points(age, graph, [])
        for point in search.points:
            delete_point_from_graph(point, graph)
        self.assertEqual(nx.cycle_basis(graph), [])

    def test_the_iteration_cap_stops_the_search(self) -> None:
        age = flat()
        age[0, 2] = 1.0
        age[0, 6] = 2.0
        search = get_cut_points(age, ladder(), [], max_iterations=1)
        self.assertEqual(search.points.tolist(), [[0, 2]])
        self.assertTrue(search.capped)

    def test_the_input_graph_is_not_modified(self) -> None:
        graph = ladder()
        edges_before = sorted(graph.edges)
        age = flat()
        age[0, 2] = 1.0
        get_cut_points(age, graph, [])
        self.assertEqual(sorted(graph.edges), edges_before)

    def test_a_tree_needs_no_cut(self) -> None:
        graph = nx.Graph()
        add(graph, (0, 0), (0, 4))
        add(graph, (0, 4), (4, 4))
        search = get_cut_points(flat(), graph, [])
        self.assertEqual(search.points.shape, (0,))


class HelperTests(unittest.TestCase):
    def test_graph_from_cycle_closes_each_cycle(self) -> None:
        graph = graph_from_cycle([["a", "b", "c"], ["c", "d", "e"]])
        self.assertEqual(sorted(sorted(edge) for edge in graph.edges),
                         [["a", "b"], ["a", "c"], ["b", "c"], ["c", "d"], ["c", "e"],
                          ["d", "e"]])
        self.assertEqual(graph["a"]["b"]["cycle"], 1)
        self.assertEqual(graph["d"]["e"]["cycle"], 2)

    def test_copy_edges_keys_copies_every_attribute(self) -> None:
        source = square()
        target = graph_from_cycle([list(source.nodes)])
        copy_edges_keys(target, source)
        for edge in target.edges:
            self.assertIn("coordinates", target.edges[edge])
            self.assertEqual(target.edges[edge]["length"], 4.0)

    def test_order_cycles_returns_the_nodes_along_the_cycle(self) -> None:
        graph = square()
        shuffled = [(0, 0), (4, 4), (0, 4), (4, 0)]
        (ordered,) = order_cycles([shuffled], graph)
        self.assertEqual(sorted(ordered), sorted(shuffled))
        for index in range(4):
            self.assertTrue(graph.has_edge(ordered[index], ordered[(index + 1) % 4]))

    def test_order_cycles_refuses_nodes_without_a_cycle(self) -> None:
        graph = nx.Graph()
        add(graph, (0, 0), (0, 4))
        with self.assertRaises(CutError):
            order_cycles([[(0, 0), (0, 4)]], graph)

    def test_delete_cycles_in_soma_keeps_a_cycle_with_one_outside_node(self) -> None:
        cycles = [["s1", "s2", "s3"], ["s1", "s2", "x"]]
        self.assertEqual(delete_cycles_in_soma(cycles, ["s1", "s2", "s3"]),
                         [["s1", "s2", "x"]])

    def test_delete_minimal_cycles_drops_a_cycle_without_interior_pixel(self) -> None:
        graph = nx.Graph()
        add(graph, (0, 0), (0, 1), pixels=[[0, 0], [0, 1]])
        add(graph, (0, 1), (1, 1), pixels=[[0, 1], [1, 1]])
        add(graph, (1, 1), (0, 0), pixels=[[1, 1], [0, 0]])
        cycles = [[(0, 0), (0, 1), (1, 1)]]
        self.assertEqual(delete_minimal_cycles(cycles, graph, []), [])
        cycles = [[(0, 0), (0, 1), (1, 1)]]
        self.assertEqual(len(delete_minimal_cycles(cycles, graph, [],
                                                   avoid_intersection=False)), 1)

    def test_find_pixels_to_cut_reports_the_minimum_of_each_cycle(self) -> None:
        graph = ladder()
        age = flat()
        age[0, 2] = 1.0
        age[0, 6] = 2.0
        left = [(0, 0), (0, 4), (4, 4), (4, 0)]
        right = [(0, 4), (0, 8), (4, 8), (4, 4)]
        to_cut, value, true_minimum = find_pixels_to_cut([left, right], graph, age, [])
        self.assertEqual(to_cut.tolist(), [[0, 2], [0, 6]])
        self.assertEqual(value.tolist(), [1.0, 2.0])
        self.assertEqual(true_minimum.tolist(), [True, True])

    def test_find_pixels_to_cut_flags_a_flat_cycle(self) -> None:
        cycle = [(0, 0), (0, 4), (4, 4), (4, 0)]
        _, _, true_minimum = find_pixels_to_cut([cycle], square(), flat(), [])
        self.assertEqual(true_minimum.tolist(), [False])

    def test_find_pixels_to_cut_refuses_a_cycle_without_pixel(self) -> None:
        """The delivered code stops in a debugger here; the port raises."""
        graph = nx.Graph()
        add(graph, (0, 0), (0, 1), pixels=[[0, 0], [0, 1]])
        add(graph, (0, 1), (1, 1), pixels=[[0, 1], [1, 1]])
        add(graph, (1, 1), (0, 0), pixels=[[1, 1], [0, 0]])
        with self.assertRaises(CutError):
            find_pixels_to_cut([[(0, 0), (0, 1), (1, 1)]], graph, flat(), [])

    def test_delete_point_from_graph_removes_the_edge_through_the_point(self) -> None:
        graph = square()
        delete_point_from_graph(np.array([4, 2]), graph)
        self.assertFalse(graph.has_edge((4, 4), (4, 0)))
        self.assertEqual(graph.number_of_edges(), 3)

    def test_delete_point_from_graph_truncates_float_coordinates(self) -> None:
        """A soma edge ends on the float centroid; (2.7, 2.2) is read as (2, 2)."""
        graph = nx.Graph()
        graph.add_edge((0, 0), (2.7, 2.2), length=0,
                       coordinates=np.array([(0, 0), (2.7, 2.2)]))
        delete_point_from_graph(np.array([2, 2]), graph)
        self.assertEqual(graph.number_of_edges(), 0)


if __name__ == "__main__":
    unittest.main()
