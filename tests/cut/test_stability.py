"""Hand-computed tests of stability: the minimum, and the 63-frame alignment."""

import unittest

import numpy as np

from branch.cut.contracts import CutError
from branch.cut.stability import LegacyStability, legacy_stability


def delivered_formula(forward: np.ndarray, backward: np.ndarray, age_max: int) -> np.ndarray:
    """``neuron_structure_run_script.py:77-85``, transcribed with its own names."""
    forward_stability = np.zeros((age_max - 1 + forward.shape[0],) + forward.shape[1:])
    forward_stability[age_max - 1:] = forward
    backward_stability = np.zeros((age_max - 1 + backward.shape[0],) + backward.shape[1:])
    backward_stability[: - age_max + 1] = backward

    forward_stability[forward_stability == 0] = np.inf
    backward_stability[backward_stability == 0] = np.inf

    return np.minimum(forward_stability, backward_stability)


class StabilityValueTests(unittest.TestCase):
    def setUp(self) -> None:
        # One pixel, window 3, so the maps have 2 planes for a 4-frame movie.
        self.forward = np.array([4.0, 6.0], dtype=np.float32).reshape(2, 1, 1)
        self.backward = np.array([5.0, 1.0], dtype=np.float32).reshape(2, 1, 1)
        self.stability = LegacyStability(self.forward, self.backward, age_window=3)

    def test_frame_count_adds_the_window(self) -> None:
        self.assertEqual(self.stability.frame_count, 4)
        self.assertEqual(self.stability.frame_shape, (1, 1))

    def test_alignment_by_hand(self) -> None:
        """Forward plane i is frame i + 2; persistence plane i is frame i.

        frame        0     1     2     3
        forward      -     -     4     6
        persistence  5     1     -     -
        stability    5     1     4     6
        """
        values = [float(self.stability.frame(index)[0, 0]) for index in range(4)]
        self.assertEqual(values, [5.0, 1.0, 4.0, 6.0])

    def test_it_is_the_minimum_not_the_mean(self) -> None:
        forward = np.array([2.0, 8.0], dtype=np.float32).reshape(2, 1, 1)
        backward = np.array([6.0, 4.0], dtype=np.float32).reshape(2, 1, 1)
        stability = LegacyStability(forward, backward, age_window=2)
        # frame 1 has forward plane 0 (2.0) and persistence plane 1 (4.0)
        self.assertEqual(float(stability.frame(1)[0, 0]), 2.0)

    def test_zero_means_no_value(self) -> None:
        forward = np.array([0.0, 3.0], dtype=np.float32).reshape(2, 1, 1)
        backward = np.array([9.0, 7.0], dtype=np.float32).reshape(2, 1, 1)
        stability = LegacyStability(forward, backward, age_window=2)
        # frame 1: forward plane 0 is 0 -> +inf, persistence plane 1 is 7
        self.assertEqual(float(stability.frame(1)[0, 0]), 7.0)

    def test_two_zeros_give_infinity(self) -> None:
        zeros = np.zeros((2, 1, 1), dtype=np.float32)
        stability = LegacyStability(zeros, zeros, age_window=2)
        for index in range(3):
            self.assertEqual(float(stability.frame(index)[0, 0]), np.inf)

    def test_a_negative_value_is_a_low_stability_not_a_missing_one(self) -> None:
        forward = np.array([-0.25, 3.0], dtype=np.float32).reshape(2, 1, 1)
        backward = np.array([9.0, 7.0], dtype=np.float32).reshape(2, 1, 1)
        stability = LegacyStability(forward, backward, age_window=2)
        self.assertEqual(float(stability.frame(1)[0, 0]), -0.25)

    def test_the_result_is_float64_and_exact(self) -> None:
        value = np.float32(0.1)
        maps = np.full((1, 1, 1), value, dtype=np.float32)
        frame = LegacyStability(maps, maps, age_window=2).frame(0)
        self.assertEqual(frame.dtype, np.float64)
        self.assertEqual(float(frame[0, 0]), float(value))

    def test_the_inputs_are_not_modified(self) -> None:
        forward = np.zeros((2, 2, 2), dtype=np.float32)
        backward = np.zeros((2, 2, 2), dtype=np.float32)
        LegacyStability(forward, backward, age_window=2).frame(1)
        self.assertEqual(float(forward.sum() + backward.sum()), 0.0)


class LegacyWindowTests(unittest.TestCase):
    """The real window, 64: the first and the last 63 frames have one map only."""

    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.forward = rng.uniform(0.1, 1.0, size=(3, 2, 2)).astype(np.float32)
        self.backward = rng.uniform(0.1, 1.0, size=(3, 2, 2)).astype(np.float32)
        self.stability = LegacyStability(self.forward, self.backward)

    def test_window_default_is_64(self) -> None:
        self.assertEqual(self.stability.age_window, 64)
        self.assertEqual(self.stability.frame_count, 66)

    def test_first_frames_have_persistence_only(self) -> None:
        for frame in (0, 1, 2):
            np.testing.assert_array_equal(self.stability.frame(frame),
                                          self.backward[frame].astype(np.float64))

    def test_frames_no_map_covers_have_no_value(self) -> None:
        for frame in (3, 30, 62):
            self.assertTrue(np.all(np.isinf(self.stability.frame(frame))))

    def test_last_frames_have_forward_only(self) -> None:
        for plane, frame in enumerate((63, 64, 65)):
            np.testing.assert_array_equal(self.stability.frame(frame),
                                          self.forward[plane].astype(np.float64))

    def test_where_both_maps_exist_the_lower_wins(self) -> None:
        forward = np.full((64, 1, 1), 0.75, dtype=np.float32)
        backward = np.full((64, 1, 1), 0.5, dtype=np.float32)
        stability = LegacyStability(forward, backward)
        self.assertEqual(stability.frame_count, 127)
        self.assertEqual(float(stability.frame(62)[0, 0]), 0.5)    # persistence only
        self.assertEqual(float(stability.frame(63)[0, 0]), 0.5)    # both: the minimum
        self.assertEqual(float(stability.frame(64)[0, 0]), 0.75)   # forward only

    def test_the_stack_equals_the_delivered_formula(self) -> None:
        np.testing.assert_array_equal(legacy_stability(self.forward, self.backward),
                                      delivered_formula(self.forward, self.backward, 64))

    def test_the_stack_equals_the_delivered_formula_with_zeros_and_negatives(self) -> None:
        rng = np.random.default_rng(11)
        levels = np.array([-0.25, 0.0, 0.5], dtype=np.float32)
        forward = levels[rng.integers(0, 3, size=(5, 3, 4))]
        backward = levels[rng.integers(0, 3, size=(5, 3, 4))]
        for window in (2, 3, 6, 64):
            with self.subTest(window=window):
                np.testing.assert_array_equal(legacy_stability(forward, backward, window),
                                              delivered_formula(forward, backward, window))


class StabilityErrorTests(unittest.TestCase):
    def test_shapes_must_agree(self) -> None:
        with self.assertRaises(CutError):
            LegacyStability(np.zeros((2, 3, 3)), np.zeros((3, 3, 3)))
        with self.assertRaises(CutError):
            LegacyStability(np.zeros((2, 3, 3)), np.zeros((2, 3, 4)))

    def test_maps_must_be_stacks(self) -> None:
        with self.assertRaises(CutError):
            LegacyStability(np.zeros((3, 3)), np.zeros((3, 3)))
        with self.assertRaises(CutError):
            LegacyStability(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))

    def test_window_must_be_an_integer_of_at_least_two(self) -> None:
        maps = np.zeros((2, 3, 3))
        for bad in (1, 0, 64.0, True):
            with self.subTest(bad=bad):
                with self.assertRaises(CutError):
                    LegacyStability(maps, maps, age_window=bad)

    def test_frame_must_be_covered(self) -> None:
        maps = np.zeros((2, 3, 3))
        stability = LegacyStability(maps, maps, age_window=2)
        for bad in (-1, 3, 1.0):
            with self.subTest(bad=bad):
                with self.assertRaises(CutError):
                    stability.frame(bad)


if __name__ == "__main__":
    unittest.main()
