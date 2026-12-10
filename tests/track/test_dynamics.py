"""The length series, hand-computed.

Every expectation here is arithmetic a reader can check: a six-pixel path is
five pixels long, five pixels at 16 px/um is 0.3125 um, and a basis change of
three pixels moves the length by 3/16. That matters more than usual, because the
corpus comparison can only say the port agrees with an artifact -- it cannot say
either of them is right.

The world is built by hand: a coordinate index and a raw label stack, no graph.
"""

import unittest

import numpy as np

from branch.track.config import PROVENANCE_UNKNOWN, TrackConfig, TrackConfigError
from branch.track.contracts import TrackedBranch
from branch.track.analysis.dynamics import DynamicsError, attach_length_series, branch_length_series

SIZE = 48

# A -- B -- T on one row: A to B is three pixels, B to T is seven.
A, B, T = (10, 10), (10, 13), (10, 20)
AB = np.array([[10, column] for column in range(10, 14)])
BT = np.array([[10, column] for column in range(13, 21)])


def index(frames=3):
    return [{A: {B: AB}, B: {A: AB, T: BT}, T: {B: BT}} for _ in range(frames)]


def blank(frames=3):
    return np.zeros((frames, SIZE, SIZE), dtype=np.uint8)


def config(**overrides):
    """dx = 16 px/um and dt = 30 s, the real interval of half the corpus."""
    settings = {"pixels_per_um": 16, "frame_interval_s": 30, "min_time_points": 3}
    settings.update(overrides)
    return TrackConfig(**settings)


def straight(frames=3, first=0):
    """The B--T branch, unchanged in every frame: seven pixels, no basis change."""
    count = frames - first
    return TrackedBranch(tip_track_id=0, frames=list(range(first, frames)),
                         path_nodes=[[B, T]] * count,
                         link_path_nodes=[[]] * count,
                         branch_index=0, emitted_count=count)


class LengthTests(unittest.TestCase):
    def test_length_is_the_pixel_path_divided_by_dx(self) -> None:
        """B to T spans columns 13..20: seven steps, 7/16 um."""
        series = branch_length_series(straight(), index(), blank(), config())
        np.testing.assert_allclose(series.length_um, [7 / 16] * 3, atol=1e-12)

    def test_the_time_axis_is_minutes_from_the_branch_first_frame(self) -> None:
        """dt/60 * (arange + min_t). A 30 s interval is half a minute a frame."""
        series = branch_length_series(straight(frames=3, first=1), index(), blank(),
                                      config())
        np.testing.assert_allclose(series.time_min, [0.5, 1.0], atol=1e-12)

    def test_legacy_replay_reproduces_the_packaged_one_second_axis(self) -> None:
        """The packaged CSVs encode dt = 1 s for movies acquired at 30 s and
        60 s. Reproducible on purpose, and only on purpose."""
        series = branch_length_series(
            straight(), index(), blank(),
            config(frame_interval_s=PROVENANCE_UNKNOWN, legacy_replay=True))
        np.testing.assert_allclose(series.time_min, [0.0, 1 / 60, 2 / 60], atol=1e-15)

    def test_a_growing_branch_lengthens_by_one_pixel_a_frame(self) -> None:
        edges, indices = [], []
        for t in range(3):
            tip = (10, 20 + t)
            coordinates = np.array([[10, c] for c in range(13, 21 + t)])
            edges.append(tip)
            indices.append({B: {tip: coordinates}, tip: {B: coordinates}})
        branch = TrackedBranch(tip_track_id=0, frames=[0, 1, 2],
                               path_nodes=[[B, tip] for tip in edges],
                               link_path_nodes=[[]] * 3, branch_index=0)
        series = branch_length_series(branch, indices, blank(), config())
        np.testing.assert_allclose(series.length_um, [7 / 16, 8 / 16, 9 / 16],
                                   atol=1e-12)
        np.testing.assert_allclose(series.displacement_px, [np.nan, 1.0, 1.0])
        # One pixel per frame, 1/16 um, over half a minute.
        np.testing.assert_allclose(series.velocity_um_per_min,
                                   [np.nan, 0.125, 0.125], atol=1e-12)


class CorrectionTests(unittest.TestCase):
    """A basis change must not read as growth. Both directions, by hand."""

    def _series(self, paths, links):
        branch = TrackedBranch(tip_track_id=0, frames=[0, 1], path_nodes=paths,
                               link_path_nodes=links, branch_index=0)
        return branch_length_series(branch, index(2), blank(2), config())

    def test_moving_the_basis_outward_adds_the_link_length(self) -> None:
        """The branch was measured from A, then from B. The raw path shortened
        by the three pixels A--B, and the correction adds them back, so the
        length a reader sees does not move."""
        series = self._series([[A, B, T], [B, T]], [[], [A, B]])
        np.testing.assert_allclose(series.correction_um, [0.0, 3 / 16], atol=1e-12)
        np.testing.assert_allclose(series.length_um, [10 / 16, 10 / 16], atol=1e-12)

    def test_moving_the_basis_inward_subtracts_it_and_shifts_the_offset(self) -> None:
        """The mirror image: the raw path lengthened by A--B, so the correction
        is negative -- and because the series is offset to make its minimum
        zero, the shift lands on the *earlier* row instead."""
        series = self._series([[B, T], [A, B, T]], [[], [B, A]])
        np.testing.assert_allclose(series.correction_um, [3 / 16, 0.0], atol=1e-12)
        np.testing.assert_allclose(series.length_um, [10 / 16, 10 / 16], atol=1e-12)

    def test_the_sign_turns_on_whether_the_old_basis_is_on_the_new_path(self) -> None:
        outward = self._series([[A, B, T], [B, T]], [[], [A, B]])
        inward = self._series([[B, T], [A, B, T]], [[], [B, A]])
        self.assertGreater(outward.correction_um[1], outward.correction_um[0])
        self.assertLess(inward.correction_um[1], inward.correction_um[0])

    def test_the_correction_starts_at_zero_after_the_offset(self) -> None:
        for paths, links in ([[A, B, T], [B, T]], [[], [A, B]]), \
                            ([[B, T], [A, B, T]], [[], [B, A]]):
            with self.subTest(paths=paths):
                series = self._series(paths, links)
                self.assertAlmostEqual(float(np.min(series.correction_um)), 0.0)


class AngleTests(unittest.TestCase):
    def test_the_angle_is_the_chord_over_the_last_measured_pixels(self) -> None:
        """B to T runs east, and east is +pi/2 because the angle is measured in
        (row, column) space rather than screen space."""
        series = branch_length_series(straight(), index(), blank(), config())
        np.testing.assert_allclose(series.angle_rad, [np.pi / 2] * 3, atol=1e-12)

    def test_only_the_last_pixels_of_the_path_set_the_angle(self) -> None:
        """A path bending in its first half keeps the angle of its last eight
        pixels, which is the parameter's whole point."""
        elbow = np.array([[row, 10] for row in range(4, 11)]
                         + [[10, column] for column in range(11, 21)])
        indices = [{B: {T: elbow}, T: {B: elbow}}]
        branch = TrackedBranch(tip_track_id=0, frames=[0], path_nodes=[[B, T]],
                               link_path_nodes=[[]], branch_index=0)
        series = branch_length_series(branch, indices, blank(1), config())
        self.assertAlmostEqual(float(series.angle_rad[0]), np.pi / 2, places=12)


class SurroundingTests(unittest.TestCase):
    def test_nothing_ahead_of_the_tip_reads_as_infinite(self) -> None:
        series = branch_length_series(straight(), index(), blank(), config())
        self.assertTrue(np.all(np.isinf(series.surrounding_um)))

    def test_an_obstacle_ahead_is_reported_at_its_distance_in_microns(self) -> None:
        stack = blank()
        stack[:, 10, 30] = 1                       # ten pixels beyond the tip
        series = branch_length_series(straight(), index(), stack, config())
        np.testing.assert_allclose(series.surrounding_um, [10 / 16] * 3, atol=1e-12)

    def test_the_ray_starts_one_pixel_out_so_the_tip_is_not_its_own_obstacle(self) -> None:
        stack = blank()
        stack[:, 10, 20] = 1                       # the tip pixel itself
        series = branch_length_series(straight(), index(), stack, config())
        self.assertTrue(np.all(np.isinf(series.surrounding_um)))

    def test_a_ray_leaving_the_frame_finds_nothing(self) -> None:
        """The scan is clipped to the movie, not wrapped or extrapolated."""
        stack = blank()
        stack[:, 10, 5] = 1                        # behind the tip, not ahead
        series = branch_length_series(straight(), index(), stack, config())
        self.assertTrue(np.all(np.isinf(series.surrounding_um)))


class ContactTests(unittest.TestCase):
    """Ported verbatim, against the *unadapted* stack. Under soma_marked_v1 a
    True marks the soma rather than a contact, which is why the meaning is
    recorded in run.json instead of the column being changed."""

    def test_a_label_two_within_two_pixels_of_the_tip_sets_the_flag(self) -> None:
        stack = blank()
        stack[1, 10, 21] = 2
        series = branch_length_series(straight(), index(), stack, config())
        self.assertEqual(list(series.is_contact), [False, True, False])

    def test_a_label_two_further_away_does_not(self) -> None:
        stack = blank()
        stack[1, 10, 25] = 2
        series = branch_length_series(straight(), index(), stack, config())
        self.assertEqual(list(series.is_contact), [False, False, False])

    def test_only_label_two_counts_not_any_skeleton(self) -> None:
        stack = blank()
        stack[:, 10, 21] = 1
        series = branch_length_series(straight(), index(), stack, config())
        self.assertFalse(np.any(series.is_contact))

    def test_the_flag_is_read_from_the_raw_stack_not_the_adapted_one(self) -> None:
        """Adaptation erases label 2, so measuring against an adapted stack
        would report False everywhere and no test of the tracking would notice."""
        from branch.track.contracts import LabelProfile
        from branch.track.labels import adapt_frame

        stack = blank()
        stack[:, 10, 21] = 2
        adapted = np.stack([adapt_frame(frame, LabelProfile.SOMA_MARKED)
                            for frame in stack])
        raw = branch_length_series(straight(), index(), stack, config())
        cooked = branch_length_series(straight(), index(), adapted, config())
        self.assertTrue(np.all(raw.is_contact))
        self.assertFalse(np.any(cooked.is_contact))


class RefusalTests(unittest.TestCase):
    def test_a_gapped_branch_is_refused_rather_than_mis_corrected(self) -> None:
        """Plan section D.6 #5, decided.

        The reference fills `correction` by rank and adds it to rows indexed by
        frame, so every row after a hole is corrected with its neighbour's
        value -- silently, in microns. There is no artifact to reproduce: the
        corpus has no branch-path gap and reconstruction cannot produce one.
        """
        branch = TrackedBranch(tip_track_id=0, frames=[0, 2],
                               path_nodes=[[B, T], [B, T]],
                               link_path_nodes=[[], []], branch_index=0)
        with self.assertRaises(DynamicsError) as caught:
            branch_length_series(branch, index(), blank(), config())
        message = str(caught.exception)
        self.assertIn("hole", message)
        self.assertIn("corrected with the wrong value", message)

    def test_an_unresolved_scale_is_refused_by_name(self) -> None:
        for missing, needle in (("pixels_per_um", "pixels_per_um"),
                                ("frame_interval_s", "frame_interval_s")):
            with self.subTest(parameter=missing):
                with self.assertRaises(TrackConfigError) as caught:
                    branch_length_series(straight(), index(), blank(),
                                         config(**{missing: PROVENANCE_UNKNOWN}))
                self.assertIn(needle, str(caught.exception))

    def test_a_branch_reaching_past_the_stack_is_refused(self) -> None:
        """Branch frames are local to the tracked range, so the caller must pass
        the same slice the graphs came from."""
        with self.assertRaises(DynamicsError) as caught:
            branch_length_series(straight(), index(), blank(2), config())
        self.assertIn("local to the tracked range", str(caught.exception))

    def test_subpixel_coordinates_are_refused_rather_than_rounded(self) -> None:
        float_edge = BT.astype(float) + 0.5
        indices = [{B: {T: float_edge}, T: {B: float_edge}}]
        branch = TrackedBranch(tip_track_id=0, frames=[0], path_nodes=[[B, T]],
                               link_path_nodes=[[]], branch_index=0)
        with self.assertRaises(DynamicsError) as caught:
            branch_length_series(branch, indices, blank(1), config())
        self.assertIn("subpixel", str(caught.exception))


class AttachTests(unittest.TestCase):
    def test_the_series_are_written_back_onto_the_branch_as_lists(self) -> None:
        """They have to survive the JSON round trip, so plain lists, not arrays."""
        branch = straight()
        attach_length_series([branch], index(), blank(), config())
        for name in ("length_um", "angle_rad", "surrounding_um", "is_contact",
                     "displacement_px", "velocity_um_per_min"):
            with self.subTest(field=name):
                value = getattr(branch, name)
                self.assertIsInstance(value, list)
                self.assertEqual(len(value), 3)
        self.assertIsInstance(branch.is_contact[0], bool)

    def test_the_legacy_npz_carries_the_four_historical_arrays(self) -> None:
        series = branch_length_series(straight(), index(), blank(), config())
        arrays = series.to_arrays()
        self.assertEqual(sorted(arrays), ["angle", "is_contact", "length", "surrounding"])
        self.assertEqual(arrays["length"].shape, (3, 2))
        self.assertEqual(arrays["is_contact"].dtype, np.dtype(bool))

    def test_derived_columns_stay_out_of_the_legacy_arrays(self) -> None:
        """`length_over_time.csv` is declared column-compatible, so displacement
        and velocity live in result.json only."""
        arrays = branch_length_series(straight(), index(), blank(), config()).to_arrays()
        self.assertNotIn("displacement", arrays)
        self.assertNotIn("velocity", arrays)


if __name__ == "__main__":
    unittest.main()
