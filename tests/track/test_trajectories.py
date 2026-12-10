"""Chaining matchings into trajectories, and the id order the artifacts encode."""

import unittest

import numpy as np

from branch.track.contracts import Detection
from branch.track.analysis.trajectories import (
    build_trajectories,
    chain_matchings,
    identity_partition,
    track_table,
)


def _detections(frame, count, start_row=0):
    return [Detection(frame=frame, index=i, kind="tip", node=(start_row + i, frame))
            for i in range(count)]


class ChainTests(unittest.TestCase):
    def test_frame_zero_takes_the_first_ids_in_detection_order(self) -> None:
        ids = chain_matchings([np.array([0, 1])], counts=[2, 2])
        self.assertEqual(ids[0], [0, 1])

    def test_a_matched_detection_inherits_its_predecessor_id(self) -> None:
        ids = chain_matchings([np.array([1, 0])], counts=[2, 2])
        self.assertEqual(ids[1], [1, 0])

    def test_a_birth_takes_the_next_free_id(self) -> None:
        ids = chain_matchings([np.array([0, -1])], counts=[1, 2])
        self.assertEqual(ids[0], [0])
        self.assertEqual(ids[1], [0, 1])

    def test_a_death_simply_ends_a_track(self) -> None:
        """No gap closing: nothing reclaims the id later."""
        ids = chain_matchings([np.array([-1])], counts=[2, 1])
        self.assertEqual(ids[0], [0, 1])
        self.assertEqual(ids[1], [2])

    def test_ids_increase_monotonically_across_frames(self) -> None:
        """The packaged artifacts encode this order, so it cannot be renumbered."""
        ids = chain_matchings([np.array([-1, -1]), np.array([0, -1])],
                              counts=[1, 2, 2])
        flat = [i for frame in ids for i in frame]
        self.assertEqual(sorted(set(flat)), list(range(len(set(flat)))))
        self.assertEqual(ids[0], [0])

    def test_a_frame_with_no_detections_is_kept_in_place(self) -> None:
        """An empty frame produces no matching row; passing counts explicitly is
        what stops that frame vanishing and shifting every later index."""
        ids = chain_matchings([np.zeros(0, dtype=int), np.array([-1])],
                              counts=[1, 0, 1])
        self.assertEqual(ids, [[0], [], [1]])

    def test_no_frames_gives_no_ids(self) -> None:
        self.assertEqual(chain_matchings([], counts=[]), [])


class BuildTrajectoryTests(unittest.TestCase):
    def test_a_persistent_detection_becomes_one_trajectory(self) -> None:
        ids = [[0], [0], [0]]
        frames = [_detections(t, 1) for t in range(3)]
        trajectories = build_trajectories(ids, frames, "tip")
        self.assertEqual(len(trajectories), 1)
        self.assertEqual(trajectories[0].lifetime, 3)

    def test_a_gap_would_be_two_trajectories_not_one(self) -> None:
        """There is no gap closing, so a returning tip gets a new id -- which is
        also what keeps Trajectory's contiguity assertion satisfiable."""
        ids = [[0], [], [1]]
        frames = [_detections(0, 1), [], _detections(2, 1)]
        trajectories = build_trajectories(ids, frames, "tip")
        self.assertEqual(len(trajectories), 2)
        self.assertEqual([t.lifetime for t in trajectories], [1, 1])

    def test_trajectories_come_out_in_track_id_order(self) -> None:
        ids = [[2, 0, 1]]
        trajectories = build_trajectories(ids, [_detections(0, 3)], "tip")
        self.assertEqual([t.track_id for t in trajectories], [0, 1, 2])

    def test_the_kind_is_carried_through(self) -> None:
        trajectories = build_trajectories([[0]], [_detections(0, 1)], "junction")
        self.assertEqual(trajectories[0].kind, "junction")


class TrackTableTests(unittest.TestCase):
    def test_the_layout_is_track_frame_row_column(self) -> None:
        ids = [[0, 1], [0, 1]]
        frames = [_detections(t, 2) for t in range(2)]
        table = track_table(build_trajectories(ids, frames, "tip"))
        self.assertEqual(table.shape, (4, 4))
        self.assertEqual(table.dtype, np.float64)

    def test_rows_are_emitted_frame_by_frame_in_detection_order(self) -> None:
        """This is the order the packaged .npz files hold."""
        ids = [[1, 0], [1, 0]]
        frames = [_detections(t, 2) for t in range(2)]
        table = track_table(build_trajectories(ids, frames, "tip"))
        np.testing.assert_array_equal(table[:, 1], [0, 0, 1, 1])
        np.testing.assert_array_equal(table[:, 0], [1, 0, 1, 0])

    def test_an_empty_input_still_has_four_columns(self) -> None:
        self.assertEqual(track_table([]).shape, (0, 4))


class IdentityPartitionTests(unittest.TestCase):
    def test_relabelling_does_not_change_the_partition(self) -> None:
        """Two runs can disagree on every id and still have found the same
        trajectories. Byte comparison cannot tell that from a real difference,
        which is why M6's hard gate is structural."""
        a = np.array([[0, 0, 1, 1], [0, 1, 1, 2], [1, 0, 5, 5]], dtype=float)
        b = np.array([[7, 0, 1, 1], [7, 1, 1, 2], [3, 0, 5, 5]], dtype=float)
        self.assertFalse(np.array_equal(a, b))
        self.assertEqual(identity_partition(a), identity_partition(b))

    def test_a_real_difference_does_change_the_partition(self) -> None:
        a = np.array([[0, 0, 1, 1], [0, 1, 1, 2]], dtype=float)
        b = np.array([[0, 0, 1, 1], [1, 1, 1, 2]], dtype=float)   # split into two
        self.assertNotEqual(identity_partition(a), identity_partition(b))

    def test_an_empty_table_has_an_empty_partition(self) -> None:
        self.assertEqual(identity_partition(np.zeros((0, 4))), set())


if __name__ == "__main__":
    unittest.main()
