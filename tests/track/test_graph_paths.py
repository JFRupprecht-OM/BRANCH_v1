"""Shortest paths, path coordinates and the Jaccard overlap."""

import unittest

import networkx as nx
import numpy as np

from branch.track.matching.costs import jaccard
from branch.track.graph.paths import (
    PathError,
    all_pairs_paths,
    coordinate_index,
    path_coordinates,
    path_length,
)
from branch.track.graph.construction import build_graph_legacy

from tests.track.fixtures import build


def _chain():
    """A - B - C, with the B-C segment stored back to front on purpose."""
    graph = nx.Graph()
    graph.add_edge((0, 0), (0, 4),
                   coordinates=np.array([[0, 0], [0, 1], [0, 2], [0, 3], [0, 4]]), length=4.0)
    graph.add_edge((0, 4), (0, 8),
                   coordinates=np.array([[0, 8], [0, 7], [0, 6], [0, 5], [0, 4]]), length=4.0)
    return graph


class AllPairsTests(unittest.TestCase):
    def test_returns_a_plain_dict_of_dicts(self) -> None:
        """networkx returns a generator in newer releases; the callers index it."""
        paths = all_pairs_paths(build_graph_legacy(build("binary_y")[0]))
        self.assertIsInstance(paths, dict)
        source = next(iter(paths))
        self.assertIsInstance(paths[source], dict)
        self.assertEqual(paths[source][source], [source])

    def test_unreachable_nodes_are_simply_absent(self) -> None:
        graph = nx.Graph()
        graph.add_edge((0, 0), (0, 1), length=1.0)
        graph.add_edge((9, 9), (9, 8), length=1.0)
        paths = all_pairs_paths(graph)
        self.assertNotIn((9, 9), paths[(0, 0)])

    def test_the_weight_is_length_not_hop_count(self) -> None:
        graph = nx.Graph()
        graph.add_edge("a", "b", length=1.0)
        graph.add_edge("b", "c", length=1.0)
        graph.add_edge("a", "c", length=100.0)   # one hop, but far
        self.assertEqual(all_pairs_paths(graph)["a"]["c"], ["a", "b", "c"])


class PathCoordinateTests(unittest.TestCase):
    def test_segments_are_oriented_and_joints_are_not_duplicated(self) -> None:
        graph = _chain()
        coordinates = path_coordinates(coordinate_index(graph), [(0, 0), (0, 4), (0, 8)])
        np.testing.assert_array_equal(coordinates[:, 1], np.arange(9))

    def test_a_reversed_stored_segment_is_flipped(self) -> None:
        graph = _chain()
        coordinates = path_coordinates(coordinate_index(graph), [(0, 4), (0, 8)])
        np.testing.assert_array_equal(coordinates[0], [0, 4])
        np.testing.assert_array_equal(coordinates[-1], [0, 8])

    def test_a_single_node_path_has_no_coordinates(self) -> None:
        self.assertEqual(path_coordinates(coordinate_index(_chain()), [(0, 0)]).shape, (0, 2))

    def test_an_empty_path_has_no_coordinates(self) -> None:
        self.assertEqual(path_coordinates(coordinate_index(_chain()), []).shape, (0, 2))

    def test_a_missing_edge_is_named(self) -> None:
        with self.assertRaisesRegex(PathError, "no edge between"):
            path_coordinates(coordinate_index(_chain()), [(0, 0), (9, 9)])

    def test_the_index_covers_both_directions(self) -> None:
        index = coordinate_index(_chain())
        self.assertIn((0, 4), index[(0, 0)])
        self.assertIn((0, 0), index[(0, 4)])


class PathLengthTests(unittest.TestCase):
    def test_hand_computed(self) -> None:
        self.assertAlmostEqual(path_length(np.array([[0, 0], [0, 3], [4, 3]])), 7.0)

    def test_degenerate_inputs_are_zero(self) -> None:
        self.assertEqual(path_length(np.zeros((0, 2))), 0.0)
        self.assertEqual(path_length(np.array([[1, 1]])), 0.0)


class JaccardTests(unittest.TestCase):
    def test_identical_paths_score_one(self) -> None:
        path = np.array([[0, 0], [0, 1], [0, 2]], dtype=float)
        self.assertAlmostEqual(jaccard(path, path, 5.0), 1.0)

    def test_disjoint_paths_score_zero(self) -> None:
        a = np.array([[0, 0], [0, 1]], dtype=float)
        b = np.array([[100, 100], [100, 101]], dtype=float)
        self.assertAlmostEqual(jaccard(a, b, 5.0), 0.0)

    def test_matches_the_manuscript_formula(self) -> None:
        """h = 1 - m/(m+2u). The reference halves the intersection count, and
        (m/2)/((m/2)+u) is the same number -- so the factor of two on unmatched
        points is in the published definition, not an implementation artefact."""
        a = np.array([[0, 0], [0, 1], [0, 2], [50, 50]], dtype=float)
        b = np.array([[0, 0], [0, 1], [0, 2]], dtype=float)
        # 3 of a within tolerance, all 3 of b within tolerance -> m = 6, u = 1
        m, u = 6.0, 1.0
        self.assertAlmostEqual(jaccard(a, b, 1.0), m / (m + 2 * u))

    def test_tolerance_is_strict(self) -> None:
        a = np.array([[0, 0]], dtype=float)
        b = np.array([[0, 5]], dtype=float)
        self.assertAlmostEqual(jaccard(a, b, 5.0), 0.0)
        self.assertAlmostEqual(jaccard(a, b, 5.001), 1.0)

    def test_an_empty_path_scores_zero(self) -> None:
        self.assertEqual(jaccard(np.zeros((0, 2)), np.array([[0, 0]], dtype=float), 5.0), 0.0)


if __name__ == "__main__":
    unittest.main()
