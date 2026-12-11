"""Hand-computed tests of the skeleton graph.

The images are straight one-pixel lines, which thinning leaves unchanged, so
the expected nodes and lengths can be counted on the picture.
"""

import unittest

import networkx as nx
import numpy as np

from branch.cut.contracts import CutError
from branch.cut.graph import (
    compute_path_length,
    coord_to_int,
    draw,
    num_nei,
    tip2tip_score,
    to_graph,
)


def canvas(shape=(40, 40)) -> np.ndarray:
    return np.zeros(shape, dtype=float)


def hand_edge(graph, start, stop, pixels, **attributes):
    pixels = np.array(pixels)
    graph.add_edge(start, stop, length=compute_path_length(pixels), coordinates=pixels,
                   **attributes)


class ToGraphTests(unittest.TestCase):
    def test_a_line_is_one_edge_between_its_two_ends(self) -> None:
        image = canvas()
        image[10, 5:26] = 1          # 21 pixels
        graph = to_graph(image)
        self.assertEqual(sorted(graph.nodes), [(10, 5), (10, 25)])
        self.assertEqual(graph.number_of_edges(), 1)
        edge = graph[(10, 5)][(10, 25)]
        self.assertEqual(edge["length"], 20.0)
        self.assertEqual(edge["coordinates"].shape, (21, 2))

    def test_nodes_are_python_integers(self) -> None:
        image = canvas()
        image[10, 5:26] = 1
        for node in to_graph(image).nodes:
            self.assertEqual([type(value) for value in node], [int, int])

    def test_a_t_junction_gives_three_edges(self) -> None:
        image = canvas()
        image[20, 5:36] = 1          # horizontal bar
        image[5:20, 20] = 1          # stem down to the bar
        graph = to_graph(image)
        self.assertEqual(graph.number_of_edges(), 3)
        degrees = sorted(num_nei(graph, node) for node in graph.nodes)
        self.assertEqual(degrees, [1, 1, 1, 3])
        tips = sorted(node for node in graph.nodes if num_nei(graph, node) == 1)
        self.assertEqual(tips, [(5, 20), (20, 5), (20, 35)])

    def test_edge_length_is_the_length_of_its_pixels(self) -> None:
        image = canvas()
        image[20, 5:36] = 1
        image[5:20, 20] = 1
        graph = to_graph(image)
        for _, _, data in graph.edges(data=True):
            self.assertAlmostEqual(float(data["length"]),
                                   float(compute_path_length(data["coordinates"])))

    def test_an_isolated_ring_is_one_self_loop(self) -> None:
        """A closed path longer than 5 pixels, with no junction, joins a node to itself."""
        image = canvas()
        image[10, 10:30] = 1
        image[29, 10:30] = 1
        image[10:30, 10] = 1
        image[10:30, 29] = 1
        graph = to_graph(image)
        self.assertEqual(graph.number_of_nodes(), 1)
        (node,) = graph.nodes
        self.assertTrue(graph.has_edge(node, node))
        self.assertEqual(len(nx.cycle_basis(graph)), 1)

    def test_a_second_path_between_two_nodes_is_split_in_the_middle(self) -> None:
        """A ring with two tails: its two halves join the same two junctions.

        The first half becomes one edge. The second cannot be a parallel edge,
        so its middle pixel becomes a node and it becomes two edges.
        """
        image = canvas((60, 60))
        image[10, 20:41] = 1
        image[50, 20:41] = 1
        image[10:51, 20] = 1
        image[10:51, 40] = 1
        image[30, 5:20] = 1          # tail on the left side
        image[30, 41:56] = 1         # tail on the right side
        graph = to_graph(image)
        degrees = sorted(num_nei(graph, node) for node in graph.nodes)
        self.assertEqual(degrees, [1, 1, 2, 3, 3])
        self.assertEqual(graph.number_of_edges(), 5)
        self.assertEqual(len(nx.cycle_basis(graph)), 1)
        (middle,) = [node for node in graph.nodes if num_nei(graph, node) == 2]
        first, second = [graph[middle][neighbor] for neighbor in graph[middle]]
        # The two pieces share the middle pixel and nothing else.
        self.assertEqual(tuple(first["coordinates"][-1]), middle)
        self.assertEqual(tuple(second["coordinates"][0]), middle)
        # The split is at pixel n // 2 of the path.
        total = first["coordinates"].shape[0] + second["coordinates"].shape[0] - 1
        self.assertEqual(first["coordinates"].shape[0] - 1, total // 2)

    def test_the_input_image_is_not_modified(self) -> None:
        image = canvas()
        image[10, 5:26] = 1
        before = image.copy()
        to_graph(image)
        np.testing.assert_array_equal(image, before)


class SmallFunctionTests(unittest.TestCase):
    def test_compute_path_length(self) -> None:
        path = np.array([[0, 0], [0, 1], [1, 2]])
        self.assertAlmostEqual(float(compute_path_length(path)), 1.0 + 2.0 ** 0.5)
        self.assertEqual(float(compute_path_length(np.array([[3, 3]]))), 0.0)

    def test_coord_to_int_truncates(self) -> None:
        self.assertEqual(coord_to_int((99.5, 17.9)), (99, 17))
        self.assertEqual(coord_to_int((np.int64(4), np.int64(7))), (4, 7))
        self.assertEqual(coord_to_int((np.float64(4.99), 7)), (4, 7))

    def test_num_nei_counts_a_self_loop_once(self) -> None:
        graph = nx.Graph()
        graph.add_edge("a", "a")
        graph.add_edge("a", "b")
        self.assertEqual(num_nei(graph, "a"), 2)
        self.assertEqual(num_nei(graph, "b"), 1)


class TipToTipTests(unittest.TestCase):
    def y_graph(self):
        """Three tips a, b, c joined at j: every edge lies on two of the three paths."""
        graph = nx.Graph()
        hand_edge(graph, (0, 0), (0, 3), [[0, 0], [0, 1], [0, 2], [0, 3]])     # a - j
        hand_edge(graph, (0, 3), (0, 6), [[0, 3], [0, 4], [0, 5], [0, 6]])     # j - b
        hand_edge(graph, (0, 3), (3, 3), [[0, 3], [1, 3], [2, 3], [3, 3]])     # j - c
        return graph

    def h_graph(self):
        """Tips a, b on j1 and c, d on j2::

            a           c
            |           |
            j1 ------- j2
            |           |
            b           d

        The bar lies on 4 of the 6 tip pairs, each leg on 3.
        """
        graph = nx.Graph()
        hand_edge(graph, (0, 0), (2, 0), [[0, 0], [1, 0], [2, 0]])             # a - j1
        hand_edge(graph, (4, 0), (2, 0), [[4, 0], [3, 0], [2, 0]])             # b - j1
        hand_edge(graph, (2, 0), (2, 4), [[2, 0], [2, 1], [2, 2], [2, 3], [2, 4]])
        hand_edge(graph, (0, 4), (2, 4), [[0, 4], [1, 4], [2, 4]])             # c - j2
        hand_edge(graph, (4, 4), (2, 4), [[4, 4], [3, 4], [2, 4]])             # d - j2
        return graph

    def test_y_scores(self) -> None:
        graph = tip2tip_score(self.y_graph())
        self.assertEqual(sorted(data["tip2tip"] for _, _, data in graph.edges(data=True)),
                         [2, 2, 2])

    def test_h_scores(self) -> None:
        graph = tip2tip_score(self.h_graph())
        self.assertEqual(graph[(2, 0)][(2, 4)]["tip2tip"], 4)
        legs = [graph[u][v]["tip2tip"] for u, v in graph.edges if {u, v} != {(2, 0), (2, 4)}]
        self.assertEqual(legs, [3, 3, 3, 3])

    def test_a_cycle_without_tip_scores_zero(self) -> None:
        graph = nx.Graph()
        hand_edge(graph, (0, 0), (0, 2), [[0, 0], [0, 1], [0, 2]])
        hand_edge(graph, (0, 2), (2, 2), [[0, 2], [1, 2], [2, 2]])
        hand_edge(graph, (2, 2), (0, 0), [[2, 2], [1, 1], [0, 0]])
        graph = tip2tip_score(graph)
        self.assertEqual([data["tip2tip"] for _, _, data in graph.edges(data=True)], [0, 0, 0])

    def test_draw_paints_the_score_on_the_pixels(self) -> None:
        graph = tip2tip_score(self.h_graph())
        image = draw(graph, (5, 5), mode="tip2tip")
        self.assertEqual(image.dtype, np.float64)
        self.assertEqual(image[2, 2], 4.0)        # the bar
        self.assertEqual(image[1, 0], 3.0)        # a leg
        self.assertEqual(image[0, 2], 0.0)        # off the graph
        # A junction pixel belongs to three edges; it holds one of their scores.
        self.assertIn(image[2, 0], (3.0, 4.0))

    def test_draw_brut_paints_ones(self) -> None:
        image = draw(self.y_graph(), (4, 7), mode="brut")
        self.assertEqual(int(image.sum()), 10)    # 4 + 4 + 4 pixels, the junction shared

    def test_draw_floors_float_coordinates(self) -> None:
        graph = nx.Graph()
        graph.add_edge((0, 0), (2.7, 2.2), brut=1,
                       coordinates=np.array([(0, 0), (2.7, 2.2)]))
        image = draw(graph, (4, 4), mode="brut")
        self.assertEqual(np.argwhere(image > 0).tolist(), [[0, 0], [2, 2]])

    def test_draw_refuses_an_edge_without_the_attribute(self) -> None:
        """The delivered code leaves such an edge unpainted, silently."""
        with self.assertRaises(CutError):
            draw(self.y_graph(), (4, 7), mode="tip2tip")

    def test_draw_refuses_a_pixel_outside_the_canvas(self) -> None:
        with self.assertRaises(CutError):
            draw(self.y_graph(), (2, 2), mode="brut")


if __name__ == "__main__":
    unittest.main()
