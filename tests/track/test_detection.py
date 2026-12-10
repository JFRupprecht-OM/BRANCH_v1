"""Detections, angles and ordering, against the M2 goldens and by hand."""

import json
import unittest
from pathlib import Path

import numpy as np

from branch.track.config import TrackConfig
from branch.track.contracts import LabelProfile
from branch.track.graph.detection import (
    basis_edges,
    basis_pairs,
    basis_positions,
    chord_angle,
    detection_counts,
    extract_detections,
    of_kind,
    split_nodes,
    tip_nodes,
)
from branch.track.graph.construction import build_graph_legacy
from branch.track.labels import adapt_frame

from tests.track.fixtures import build
from tests.track.test_graphs import PROFILES

DATA = Path(__file__).resolve().parent / "data"


def graph_for(name, frame=0):
    profile, has_contact, has_root = PROFILES[name]
    return build_graph_legacy(adapt_frame(build(name)[frame], profile),
                              has_contact=has_contact, has_root=has_root)


class GoldenAgreementTests(unittest.TestCase):
    def test_tips_match_the_reference(self) -> None:
        for name in PROFILES:
            expected = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            for t, frame_golden in enumerate(expected["frames"]):
                with self.subTest(fixture=name, frame=t):
                    detections = extract_detections(graph_for(name, t), t)
                    produced = sorted([d.row, d.column] for d in of_kind(detections, "tip"))
                    self.assertEqual(produced, frame_golden["tips"])

    def test_bases_and_angles_match_the_reference(self) -> None:
        for name in PROFILES:
            expected = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            for t, frame_golden in enumerate(expected["frames"]):
                with self.subTest(fixture=name, frame=t):
                    detections = extract_detections(graph_for(name, t), t)
                    produced = sorted(
                        ([d.node[0], d.node[1]], [d.edge_target[0], d.edge_target[1]],
                         round(float(d.angle), 12))
                        for d in of_kind(detections, "basis"))
                    golden_bases = sorted(
                        (b["node"], b["edge_target"], round(b["angle"], 12))
                        for b in frame_golden["bases"])
                    self.assertEqual(len(produced), len(golden_bases))
                    for mine, theirs in zip(produced, golden_bases):
                        self.assertEqual(list(mine[0]), theirs[0])
                        self.assertEqual(list(mine[1]), theirs[1])
                        self.assertAlmostEqual(mine[2], theirs[2], places=12)

    def test_junction_counts_match_the_reference(self) -> None:
        for name in PROFILES:
            expected = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            for t, frame_golden in enumerate(expected["frames"]):
                with self.subTest(fixture=name, frame=t):
                    detections = extract_detections(graph_for(name, t), t)
                    self.assertEqual(detection_counts(detections)["junction"],
                                     frame_golden["n_junctions"])


class SelfLoopTests(unittest.TestCase):
    """A self-loop has one neighbour but degree two.

    networkx counts a self-loop twice in ``degree``, while the reference counts
    neighbours (``branchtrack.num_nei``). Using ``degree`` classifies such a node
    as a junction where the reference calls it a tip.

    This is not hypothetical: skan emits a closed skeleton path as an edge from a
    node to itself, so any small loop produces one. Using ``degree`` cost two tip
    tracks on the first real movie tested, on 2 of its 11 frames -- and no
    synthetic fixture contains a self-loop, so every unit test passed anyway.
    """

    def _looped(self):
        import networkx as nx
        graph = nx.Graph()
        graph.add_edge((5, 5), (5, 5),
                       coordinates=np.zeros((9, 2), dtype=int), length=8.0)
        return graph

    def test_a_self_looped_node_has_one_neighbour(self) -> None:
        from branch.track.graph.detection import neighbour_count
        graph = self._looped()
        self.assertEqual(neighbour_count(graph, (5, 5)), 1)
        self.assertEqual(graph.degree((5, 5)), 2)   # the trap, stated

    def test_a_self_looped_node_is_a_tip_not_a_junction(self) -> None:
        tips, junctions = split_nodes(self._looped())
        self.assertEqual(tips, [(5, 5)])
        self.assertEqual(junctions, [])


class DegreeTests(unittest.TestCase):
    def test_a_junction_is_any_node_of_degree_other_than_one(self) -> None:
        """Degree 0 and degree 2 count as junctions -- an inherited quirk that
        the packaged artifacts encode, so it is kept rather than tidied."""
        import networkx as nx
        graph = nx.Graph()
        graph.add_node((0, 0))                       # degree 0
        graph.add_edge((1, 1), (1, 5))               # two degree-1 nodes
        graph.add_edge((1, 5), (1, 9))               # (1, 5) becomes degree 2
        tips, junctions = split_nodes(graph)
        self.assertEqual(sorted(tips), [(1, 1), (1, 9)])
        self.assertEqual(sorted(junctions), [(0, 0), (1, 5)])


class BasisFilterTests(unittest.TestCase):
    def test_a_short_stub_produces_no_basis(self) -> None:
        """The reference writes coordinates.shape[0] > 4: a stub of four pixels
        or fewer is part of the junction, not a branch."""
        graph = graph_for("degenerate_rescale")
        _, junctions = split_nodes(graph)
        self.assertEqual(len(basis_pairs(graph, junctions, min_edge_pixels=4)), 1)

    def test_lowering_the_filter_admits_the_stubs(self) -> None:
        graph = graph_for("degenerate_rescale")
        _, junctions = split_nodes(graph)
        self.assertGreater(len(basis_pairs(graph, junctions, min_edge_pixels=0)), 1)


class AngleTests(unittest.TestCase):
    def test_chord_angle_is_measured_in_row_column_space(self) -> None:
        """Row is the real part -- matching np.angle(v0 + 1j*v1 - u0 - 1j*u1).

        So 'east' along the column axis is +pi/2 here, not 0. Stated explicitly
        because the natural reading is the screen-space one, and it is wrong.
        """
        origin = (10, 10)
        self.assertAlmostEqual(chord_angle(origin, (20, 10)), 0.0)
        self.assertAlmostEqual(chord_angle(origin, (10, 20)), np.pi / 2)
        self.assertAlmostEqual(chord_angle(origin, (0, 10)), np.pi)
        self.assertAlmostEqual(chord_angle(origin, (10, 0)), -np.pi / 2)

    def test_the_four_bases_of_a_cross_have_the_four_cardinal_angles(self) -> None:
        detections = extract_detections(graph_for("two_bases_one_junction"), 0)
        angles = sorted(round(float(d.angle), 6) for d in of_kind(detections, "basis"))
        expected = sorted(round(a, 6) for a in (0.0, np.pi / 2, -np.pi / 2, np.pi))
        self.assertEqual(angles, expected)


class OrderingTests(unittest.TestCase):
    def test_co_located_bases_are_ordered_totally(self) -> None:
        """Four bases share one (24, 24), so a sort on position alone is not a
        total order. The identity key includes the edge target and is."""
        detections = extract_detections(
            graph_for("two_bases_one_junction"), 0,
            TrackConfig(label_profile=LabelProfile.BINARY, detection_order="row_major_v1"))
        bases = of_kind(detections, "basis")
        self.assertEqual(len(bases), 4)
        self.assertEqual(len({(b.row, b.column) for b in bases}), 1)
        self.assertEqual(len({b.identity for b in bases}), 4)

    def test_row_major_order_is_stable_under_input_permutation(self) -> None:
        """Rebuilding the same graph from a relabelled node order must not move
        the detections, or the canonical order would not be canonical."""
        import networkx as nx
        graph = graph_for("two_bases_one_junction")
        shuffled = nx.Graph()
        for u, v, data in reversed(list(graph.edges(data=True))):
            shuffled.add_edge(u, v, **data)
        config = TrackConfig(label_profile=LabelProfile.BINARY,
                             detection_order="row_major_v1")
        first = [d.identity for d in extract_detections(graph, 0, config)]
        second = [d.identity for d in extract_detections(shuffled, 0, config)]
        self.assertEqual(first, second)

    def test_the_reference_order_is_the_default_and_differs(self) -> None:
        """If the two orders were the same there would be nothing to measure."""
        graph = graph_for("contact_closed_loop")
        reference = extract_detections(graph, 0)
        sorted_order = extract_detections(
            graph, 0, TrackConfig(label_profile=LabelProfile.SOMA_MARKED,
                                  detection_order="row_major_v1"))
        self.assertEqual([d.identity for d in reference],
                         [d.identity for d in extract_detections(graph, 0)])
        self.assertNotEqual([d.identity for d in reference],
                            [d.identity for d in sorted_order])

    def test_indices_are_contiguous_within_each_kind(self) -> None:
        detections = extract_detections(graph_for("contact_closed_loop"), 0)
        for kind in ("tip", "junction", "basis"):
            with self.subTest(kind=kind):
                indices = [d.index for d in of_kind(detections, kind)]
                self.assertEqual(indices, list(range(len(indices))))


class ViewTests(unittest.TestCase):
    def test_basis_positions_carry_row_column_angle(self) -> None:
        detections = extract_detections(graph_for("two_bases_one_junction"), 0)
        positions = basis_positions(detections)
        self.assertEqual(positions.shape, (4, 3))
        np.testing.assert_array_equal(positions[:, :2], np.full((4, 2), 24.0))

    def test_views_agree_on_ordering(self) -> None:
        detections = extract_detections(graph_for("binary_y"), 0)
        self.assertEqual(tip_nodes(detections),
                         [d.node for d in of_kind(detections, "tip")])
        self.assertEqual(basis_edges(detections),
                         [(d.node, d.edge_target) for d in of_kind(detections, "basis")])

    def test_empty_graph_yields_no_detections(self) -> None:
        import networkx as nx
        detections = extract_detections(nx.Graph(), 0)
        self.assertEqual(detections, [])
        self.assertEqual(basis_positions(detections).shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
