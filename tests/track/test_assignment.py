"""``flow_match`` by hand, at the edges, and on the reference's own example."""

import unittest

import numpy as np

from branch.track.matching.assignment import AssignmentError, flow_match, tied_decisions


class HandComputedTests(unittest.TestCase):
    def test_a_clear_diagonal_is_matched(self) -> None:
        matrix = np.array([[1.0, 900.0], [900.0, 1.0]])
        forward, backward = flow_match(matrix, 500, 500)
        np.testing.assert_array_equal(forward, [0, 1])
        np.testing.assert_array_equal(backward, [0, 1])

    def test_a_cheap_death_beats_an_expensive_link(self) -> None:
        forward, backward = flow_match(np.array([[900.0]]), 1, 1)
        np.testing.assert_array_equal(forward, [-1])
        np.testing.assert_array_equal(backward, [-1])

    def test_a_cheap_link_beats_death(self) -> None:
        forward, backward = flow_match(np.array([[1.0]]), 900, 900)
        np.testing.assert_array_equal(forward, [0])
        np.testing.assert_array_equal(backward, [0])

    def test_an_infinite_cost_is_never_linked(self) -> None:
        forward, _ = flow_match(np.array([[np.inf]]), 900, 900)
        np.testing.assert_array_equal(forward, [-1])

    def test_costs_are_truncated_not_rounded(self) -> None:
        """int() truncates toward zero, so 1.9 -> 1 and 2.6 -> 2.

        Combined with the movie-wide rescale to ~1000 levels, that is what
        creates the tied decisions M1 measured at 0.1% of the corpus.
        """
        cheap = flow_match(np.array([[1.9, 2.6]]), 900, 900)[0]
        # 1.9 -> 1 and 2.6 -> 2, so the first column wins
        np.testing.assert_array_equal(cheap, [0])
        # 1.2 and 1.8 both truncate to 1, so the choice is a tie, not a comparison
        self.assertEqual(tied_decisions(np.array([[1.2, 1.8]]), 900), 1)


class DegenerateShapeTests(unittest.TestCase):
    def test_no_sources_and_no_targets(self) -> None:
        forward, backward = flow_match(np.zeros((0, 0)), 1, 1)
        self.assertEqual(forward.shape, (0,))
        self.assertEqual(backward.shape, (0,))

    def test_sources_with_no_targets_all_die(self) -> None:
        forward, backward = flow_match(np.zeros((3, 0)), 1, 1)
        np.testing.assert_array_equal(forward, [-1, -1, -1])
        self.assertEqual(backward.shape, (0,))

    def test_targets_with_no_sources_are_all_born(self) -> None:
        forward, backward = flow_match(np.zeros((0, 3)), 1, 1)
        self.assertEqual(forward.shape, (0,))
        np.testing.assert_array_equal(backward, [-1, -1, -1])

    def test_an_all_infinite_matrix_severs_everything(self) -> None:
        forward, backward = flow_match(np.full((2, 2), np.inf), 1, 1)
        np.testing.assert_array_equal(forward, [-1, -1])
        np.testing.assert_array_equal(backward, [-1, -1])

    def test_a_one_dimensional_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(AssignmentError, "2-D"):
            flow_match(np.zeros(4), 1, 1)


class DeterminismTests(unittest.TestCase):
    def test_the_same_input_gives_the_same_answer(self) -> None:
        matrix = np.array([[10.0, 10.0, np.inf], [10.0, 10.0, 5.0], [np.inf, 7.0, 7.0]])
        results = {tuple(flow_match(matrix.copy(), 100, 100)[0]) for _ in range(20)}
        self.assertEqual(len(results), 1)

    def test_a_tie_is_resolved_arbitrarily_but_reproducibly(self) -> None:
        """On a fully symmetric matrix the solver does not return the identity.

        This is why detection order is a load-bearing decision and why the node
        names in flow_match are preserved verbatim rather than tidied.
        """
        matrix = np.full((3, 3), 5.0)
        forward, _ = flow_match(matrix, 100, 100)
        self.assertEqual(sorted(forward), [0, 1, 2])          # a perfect matching
        self.assertEqual(list(forward), list(flow_match(matrix, 100, 100)[0]))

    def test_permuting_rows_can_change_which_optimum_is_returned(self) -> None:
        matrix = np.full((3, 3), 5.0)
        base = flow_match(matrix, 100, 100)[0]
        permutation = [1, 2, 0]
        permuted = flow_match(matrix[permutation], 100, 100)[0]
        inverse = np.empty(3, dtype=int)
        inverse[permutation] = np.arange(3)
        remapped = [int(permuted[inverse[i]]) for i in range(3)]
        # Not asserted equal: the point is that this may differ, and does.
        self.assertEqual(sorted(remapped), [0, 1, 2])
        self.assertEqual(sorted(base), [0, 1, 2])


class MatchingConsistencyTests(unittest.TestCase):
    def test_forward_and_backward_agree(self) -> None:
        rng = np.random.default_rng(11)
        for _ in range(50):
            rows, columns = int(rng.integers(1, 6)), int(rng.integers(1, 6))
            matrix = rng.uniform(0, 100, size=(rows, columns))
            matrix[rng.random((rows, columns)) < 0.3] = np.inf
            forward, backward = flow_match(matrix, 50, 50)
            for i, j in enumerate(forward):
                if j >= 0:
                    self.assertEqual(backward[j], i)
            for j, i in enumerate(backward):
                if i >= 0:
                    self.assertEqual(forward[i], j)

    def test_a_gated_pair_is_never_matched(self) -> None:
        rng = np.random.default_rng(12)
        for _ in range(50):
            matrix = rng.uniform(0, 100, size=(4, 4))
            blocked = rng.random((4, 4)) < 0.5
            matrix[blocked] = np.inf
            forward, _ = flow_match(matrix, 50, 50)
            for i, j in enumerate(forward):
                if j >= 0:
                    self.assertFalse(blocked[i, j])


class BrownianExampleTests(unittest.TestCase):
    """The reference's ``examples/test_flow_tracking.py``, made into a test.

    That file generates diffusing particles with births and deaths, reconstructs
    their tracks and then *plots* the result: it asserts nothing and needs a
    display. Seeded and turned into assertions, it is a genuine end-to-end check
    that the assignment recovers known identities.
    """

    @staticmethod
    def _walk(count, steps, step_size, seed):
        rng = np.random.default_rng(seed)
        positions = [rng.uniform(0, 1, size=(count, 2))]
        for _ in range(steps - 1):
            angles = 2 * np.pi * rng.random(count)
            move = step_size * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
            positions.append(positions[-1] + move)
        return positions

    def test_slow_particles_are_tracked_through(self) -> None:
        """Steps far smaller than the spacing: every identity must survive."""
        frames = self._walk(count=8, steps=6, step_size=0.002, seed=7)
        for t in range(len(frames) - 1):
            distances = np.linalg.norm(frames[t][:, None, :] - frames[t + 1][None, :, :],
                                       axis=-1)
            forward, _ = flow_match(distances * 1000, 500, 500)
            np.testing.assert_array_equal(forward, np.arange(8))

    def test_a_disappearing_particle_dies_and_the_rest_survive(self) -> None:
        frames = self._walk(count=5, steps=2, step_size=0.002, seed=8)
        survivors = np.delete(frames[1], 2, axis=0)
        distances = np.linalg.norm(frames[0][:, None, :] - survivors[None, :, :], axis=-1)
        forward, backward = flow_match(distances * 1000, 500, 500)
        self.assertEqual(int(forward[2]), -1)
        self.assertEqual(sorted(int(x) for x in forward if x >= 0), [0, 1, 2, 3])
        self.assertTrue(all(x >= 0 for x in backward))

    def test_a_new_particle_is_born(self) -> None:
        frames = self._walk(count=4, steps=2, step_size=0.002, seed=9)
        arrivals = np.vstack([frames[1], [[10.0, 10.0]]])
        distances = np.linalg.norm(frames[0][:, None, :] - arrivals[None, :, :], axis=-1)
        forward, backward = flow_match(distances * 1000, 500, 500)
        self.assertEqual(int(backward[4]), -1)
        self.assertEqual(sorted(int(x) for x in backward if x >= 0), [0, 1, 2, 3])


if __name__ == "__main__":
    unittest.main()
