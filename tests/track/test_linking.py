"""Cost assembly, the movie-wide rescale, and agreement with the M2 goldens."""

import json
import unittest
from pathlib import Path

import numpy as np

from branch.track.config import TrackConfig
from branch.track.contracts import LabelProfile
from branch.track.matching.costs import basis_cost_matrix
from branch.track.graph.detection import basis_positions, extract_detections
from branch.track.graph.construction import build_graph_legacy
from branch.track.labels import adapt_frame
from branch.track.matching.linking import LinkingError, link_stage, rescale_costs

from tests.track.fixtures import build
from tests.track.test_graphs import PROFILES

DATA = Path(__file__).resolve().parent / "data"


def positions_for(name):
    profile, has_contact, has_root = PROFILES[name]
    stack = build(name)
    out = []
    for t in range(stack.shape[0]):
        graph = build_graph_legacy(adapt_frame(stack[t], profile),
                                   has_contact=has_contact, has_root=has_root)
        out.append(basis_positions(extract_detections(graph, t)))
    return out


class GoldenCostMatrixTests(unittest.TestCase):
    """The goldens hold the first three basis cost matrices per fixture,
    pre-rescale, stored sparsely because most entries are infinite."""

    def test_cost_matrices_match_the_reference(self) -> None:
        config = TrackConfig()
        for name in PROFILES:
            golden = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            if "basis_cost_matrices" not in golden:
                continue
            positions = positions_for(name)
            for t, expected in enumerate(golden["basis_cost_matrices"]):
                with self.subTest(fixture=name, pair=t):
                    matrix = basis_cost_matrix(
                        positions[t], positions[t + 1],
                        distance_thresh=config.junction_distance_thresh,
                        max_angle=config.junction_max_angle,
                        angle_weight=config.junction_angle_weight)
                    self.assertEqual(list(matrix.shape), expected["shape"])
                    rows, columns = np.nonzero(np.isfinite(matrix))
                    self.assertEqual(rows.tolist(), expected["rows"])
                    self.assertEqual(columns.tolist(), expected["cols"])
                    for value, want in zip(matrix[rows, columns], expected["values"]):
                        self.assertAlmostEqual(float(value), want, places=12)


class GatingTests(unittest.TestCase):
    def test_distance_and_angle_gates_are_both_applied(self) -> None:
        a = np.array([[0.0, 0.0, 0.0]])
        b = np.array([[0.0, 0.0, 0.0],      # identical -> cost 0
                      [100.0, 0.0, 0.0],    # too far
                      [0.0, 0.0, np.pi]])   # angle too different
        matrix = basis_cost_matrix(a, b, distance_thresh=30.0,
                                   max_angle=2 * np.pi / 3, angle_weight=10.0)
        self.assertEqual(matrix[0, 0], 0.0)
        self.assertTrue(np.isinf(matrix[0, 1]))
        self.assertTrue(np.isinf(matrix[0, 2]))

    def test_the_angle_term_is_weighted(self) -> None:
        """The manuscript prints d + 10; its own commented equation and the code
        both say d + 10*d_angle, and the code wins."""
        a = np.array([[0.0, 0.0, 0.0]])
        b = np.array([[3.0, 4.0, 0.5]])
        matrix = basis_cost_matrix(a, b, distance_thresh=30.0,
                                   max_angle=2 * np.pi / 3, angle_weight=10.0)
        self.assertAlmostEqual(float(matrix[0, 0]), 5.0 + 10.0 * 0.5)

    def test_an_empty_side_gives_an_empty_matrix(self) -> None:
        a = np.zeros((0, 3))
        b = np.array([[1.0, 1.0, 0.0]])
        self.assertEqual(basis_cost_matrix(a, b, distance_thresh=30.0,
                                           max_angle=1.0, angle_weight=10.0).shape, (0, 1))


class RescaleTests(unittest.TestCase):
    def test_the_range_is_taken_over_every_frame_pair(self) -> None:
        """The rescale is movie-wide, so frame t depends on every other frame."""
        matrices = [np.array([[0.0]]), np.array([[100.0]])]
        rescaled, report = rescale_costs(matrices, birth_cost=0.3, death_cost=0.3)
        self.assertEqual((report.minimum, report.maximum), (0.0, 100.0))
        self.assertAlmostEqual(float(rescaled[0][0, 0]), 0.0)
        self.assertAlmostEqual(float(rescaled[1][0, 0]), 1000.0)

    def test_birth_and_death_are_fractions_of_the_range(self) -> None:
        _, report = rescale_costs([np.array([[0.0]]), np.array([[10.0]])],
                                  birth_cost=0.3, death_cost=0.7)
        self.assertEqual((report.birth, report.death), (300, 700))

    def test_infinities_survive_the_rescale(self) -> None:
        rescaled, _ = rescale_costs([np.array([[0.0, np.inf], [np.inf, 10.0]])],
                                    birth_cost=0.3, death_cost=0.3)
        self.assertTrue(np.isinf(rescaled[0][0, 1]))

    def test_a_movie_with_no_admissible_link_is_refused(self) -> None:
        with self.assertRaisesRegex(LinkingError, "no admissible link"):
            rescale_costs([np.full((2, 2), np.inf)], birth_cost=0.3, death_cost=0.3)

    def test_a_degenerate_range_is_refused_rather_than_reproduced(self) -> None:
        """max == min does not raise in the reference -- it divides by zero,
        turns the costs into NaN, and links nothing, so two identical detections
        land in different tracks. Refusing is the whole point."""
        with self.assertRaisesRegex(LinkingError, "no range to normalise"):
            rescale_costs([np.array([[5.0]]), np.array([[5.0]])],
                          birth_cost=0.3, death_cost=0.3)

    def test_the_degenerate_message_says_what_to_do(self) -> None:
        with self.assertRaises(LinkingError) as caught:
            rescale_costs([np.array([[5.0]])], birth_cost=0.3, death_cost=0.3)
        message = str(caught.exception)
        self.assertIn("different tracks", message)
        self.assertIn("widen the gates", message)


class LinkStageTests(unittest.TestCase):
    def test_a_clean_two_frame_pair_links_through(self) -> None:
        matrices = [np.array([[0.0, 90.0], [90.0, 0.0]])]
        result = link_stage(matrices, birth_cost=0.9, death_cost=0.9)
        np.testing.assert_array_equal(result.forward[0], [0, 1])
        self.assertEqual(len(result.tied), 1)

    def test_the_rescale_report_travels_with_the_result(self) -> None:
        result = link_stage([np.array([[0.0, 40.0]])], birth_cost=0.3, death_cost=0.3)
        self.assertEqual(result.rescale.minimum, 0.0)
        self.assertEqual(result.rescale.maximum, 40.0)
        self.assertIn("finite_costs", result.rescale.to_dict())


class RealFixtureTests(unittest.TestCase):
    def test_a_growing_y_keeps_its_three_bases_linked(self) -> None:
        """binary_y has three bases that persist and move slightly each frame."""
        from branch.track.matching.linking import link_bases

        config = TrackConfig(label_profile=LabelProfile.BINARY)
        result = link_bases(positions_for("binary_y"), config)
        for matching in result.forward:
            self.assertTrue(all(j >= 0 for j in matching),
                            "a persistent basis was dropped")


if __name__ == "__main__":
    unittest.main()
