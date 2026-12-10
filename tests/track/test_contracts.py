"""Schema round-trips and the invariants the contracts are there to enforce."""

import unittest

import numpy as np

from branch.track.contracts import (
    DETECTION_ORDERS,
    Detection,
    LabelProfile,
    Link,
    Observation,
    SequenceMetadata,
    TrackResult,
    TrackedBranch,
    Trajectory,
)


def _metadata(frames=4):
    return SequenceMetadata(sequence_id="fixture", frame_indices=list(range(frames)))


def _trajectory(track_id, kind, first, count, row=1.0, column=2.0):
    return Trajectory(
        track_id=track_id, kind=kind,
        observations=[Observation(frame=first + i, detection_index=i, row=row, column=column)
                      for i in range(count)],
    )


class SequenceMetadataTests(unittest.TestCase):
    def test_round_trip(self) -> None:
        original = SequenceMetadata(
            sequence_id="movie", frame_indices=[0, 1, 2], frame_interval_s=30.0,
            pixel_size_um=[0.0625, 0.0625], specimen_id="s1")
        restored = SequenceMetadata.from_dict(original.to_dict())
        self.assertEqual(restored.to_dict(), original.to_dict())

    def test_only_tyx_is_accepted(self) -> None:
        with self.assertRaisesRegex(ValueError, "TYX"):
            SequenceMetadata(sequence_id="m", frame_indices=[0, 1], axes="ZYX")

    def test_frame_indices_must_increase_strictly(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            SequenceMetadata(sequence_id="m", frame_indices=[0, 2, 2])

    def test_frame_interval_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            SequenceMetadata(sequence_id="m", frame_indices=[0, 1], frame_interval_s=0.0)


class LabelProfileTests(unittest.TestCase):
    def test_binary_profile_disables_root_handling(self) -> None:
        """binary_v1 is the only profile with has_root False.

        Under to_graph that skips the radius-3 root disk and the root node
        attribute, so it is a structural graph difference rather than
        bookkeeping -- and it is the profile the simulated benchmark uses.
        """
        self.assertEqual(LabelProfile.BINARY.builder_flags, (False, False))

    def test_the_other_two_profiles_enable_root_handling(self) -> None:
        self.assertEqual(LabelProfile.SOMA_MARKED.builder_flags, (False, True))
        self.assertEqual(LabelProfile.CONTACT_MARKED.builder_flags, (True, True))

    def test_contact_semantics_names_what_label_two_meant(self) -> None:
        self.assertEqual(LabelProfile.SOMA_MARKED.contact_semantics, "soma")
        self.assertEqual(LabelProfile.CONTACT_MARKED.contact_semantics, "contact")
        self.assertEqual(LabelProfile.BINARY.contact_semantics, "none")


class DetectionTests(unittest.TestCase):
    def test_basis_identity_is_the_node_edge_pair(self) -> None:
        """Position alone does not order bases; the pair does.

        Measured on the real corpus: 219 bases occupy 84 distinct positions on
        one frame, so a sort on (row, column) leaves most of them undefined.
        """
        shared = (24, 24)
        north = Detection(frame=0, index=0, kind="basis", node=shared, edge_target=(8, 24))
        east = Detection(frame=0, index=1, kind="basis", node=shared, edge_target=(24, 40))
        self.assertEqual((north.row, north.column), (east.row, east.column))
        self.assertNotEqual(north.identity, east.identity)
        self.assertEqual(len({north.identity, east.identity}), 2)

    def test_tip_identity_is_the_position(self) -> None:
        tip = Detection(frame=1, index=0, kind="tip", node=(5, 7))
        self.assertEqual(tip.identity, (5, 7))

    def test_a_basis_without_an_edge_target_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "edge_target"):
            Detection(frame=0, index=0, kind="basis", node=(1, 1))

    def test_unknown_kind_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "kind must be one of"):
            Detection(frame=0, index=0, kind="soma", node=(1, 1))

    def test_round_trip(self) -> None:
        original = Detection(frame=2, index=3, kind="basis", node=(4, 5),
                             edge_target=(6, 7), angle=1.25)
        self.assertEqual(Detection.from_dict(original.to_dict()), original)


class LinkTests(unittest.TestCase):
    def test_local_margin_is_the_gap_to_the_runner_up(self) -> None:
        link = Link(frame=0, source_index=1, target_index=2, kind="tip",
                    cost=0.25, second_best_local_cost=0.75)
        self.assertAlmostEqual(link.local_margin, 0.5)

    def test_a_sole_candidate_serialises_margin_as_null_not_infinity(self) -> None:
        """JSON has no infinity; None means 'there was no runner-up'."""
        link = Link(frame=0, source_index=0, target_index=0, kind="basis", cost=1.0)
        payload = link.to_dict()
        self.assertIsNone(payload["second_best_local_cost"])
        self.assertIsNone(payload["local_margin"])
        self.assertEqual(Link.from_dict(payload), link)


class TrajectoryTests(unittest.TestCase):
    def test_frames_must_be_contiguous(self) -> None:
        """v1 has no gap closing, and branches.py indexes by t - t_min.

        Asserting it here makes a future gap-closing change fail loudly at the
        contract instead of silently mis-indexing downstream.
        """
        observations = [Observation(frame=f, detection_index=0, row=0.0, column=0.0)
                        for f in (0, 1, 3)]
        with self.assertRaisesRegex(ValueError, "contiguous"):
            Trajectory(track_id=0, kind="tip", observations=observations)

    def test_unordered_observations_are_rejected(self) -> None:
        observations = [Observation(frame=f, detection_index=0, row=0.0, column=0.0)
                        for f in (1, 0)]
        with self.assertRaisesRegex(ValueError, "ordered by frame"):
            Trajectory(track_id=0, kind="tip", observations=observations)

    def test_lifetime_and_bounds(self) -> None:
        trajectory = _trajectory(7, "tip", first=2, count=3)
        self.assertEqual((trajectory.first_frame, trajectory.last_frame), (2, 4))
        self.assertEqual(trajectory.lifetime, 3)

    def test_round_trip(self) -> None:
        original = _trajectory(1, "junction", first=0, count=2)
        self.assertEqual(Trajectory.from_dict(original.to_dict()).to_dict(),
                         original.to_dict())


class TrackedBranchTests(unittest.TestCase):
    def test_branch_frames_may_have_holes_unlike_trajectories(self) -> None:
        """The two contiguity properties are different and were once conflated.

        get_branches emits an empty path when the tip is unreachable, and the
        length series then drops that frame -- so a branch can have a hole even
        though no trajectory can.
        """
        branch = TrackedBranch(tip_track_id=0, frames=[0, 2, 3])
        self.assertTrue(branch.has_gap)
        self.assertFalse(TrackedBranch(tip_track_id=1, frames=[0, 1, 2]).has_gap)

    def test_frames_must_still_increase(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            TrackedBranch(tip_track_id=0, frames=[2, 1])

    def test_round_trip_preserves_optional_series(self) -> None:
        original = TrackedBranch(
            tip_track_id=3, frames=[0, 1],
            path_nodes=[[(0, 0), (1, 1)], [(0, 0), (2, 2)]],
            link_path_nodes=[[], [(0, 0)]],
            length_um=[1.5, 2.5], is_contact=[False, True])
        restored = TrackedBranch.from_dict(original.to_dict())
        self.assertEqual(restored.to_dict(), original.to_dict())
        self.assertIsNone(restored.velocity_um_per_min)


class TrackTableTests(unittest.TestCase):
    def test_layout_is_the_legacy_and_napari_one(self) -> None:
        """[track_id, frame, row, column], float64 -- a compatibility invariant."""
        result = TrackResult(metadata=_metadata(),
                             trajectories=[_trajectory(0, "tip", 0, 2, row=3.0, column=4.0)])
        table = result.track_table("tip")
        self.assertEqual(table.shape, (2, 4))
        self.assertEqual(table.dtype, np.float64)
        np.testing.assert_array_equal(table[0], [0.0, 0.0, 3.0, 4.0])

    def test_rows_are_ordered_by_frame_then_detection_index(self) -> None:
        """Not by track id. The reference concatenated frame by frame in
        detection order, so that is what the packaged .npz files hold; sorting
        on track id gives the same rows in an order the artifacts do not use."""
        first = Trajectory(track_id=1, kind="tip", observations=[
            Observation(frame=f, detection_index=0, row=1.0, column=2.0) for f in range(2)])
        second = Trajectory(track_id=0, kind="tip", observations=[
            Observation(frame=f, detection_index=1, row=1.0, column=2.0) for f in range(2)])
        table = TrackResult(metadata=_metadata(),
                            trajectories=[first, second]).track_table("tip")
        np.testing.assert_array_equal(table[:, 1], [0.0, 0.0, 1.0, 1.0])
        # detection index 0 belongs to track 1, so track 1 comes first
        np.testing.assert_array_equal(table[:, 0], [1.0, 0.0, 1.0, 0.0])

    def test_kinds_do_not_leak_into_each_other(self) -> None:
        result = TrackResult(
            metadata=_metadata(),
            trajectories=[_trajectory(0, "tip", 0, 2), _trajectory(1, "junction", 0, 2)])
        self.assertEqual(result.track_table("tip").shape, (2, 4))
        self.assertEqual(result.track_table("junction").shape, (2, 4))

    def test_empty_result_still_has_four_columns(self) -> None:
        table = TrackResult(metadata=_metadata()).track_table("tip")
        self.assertEqual(table.shape, (0, 4))

    def test_unknown_kind_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "kind must be one of"):
            TrackResult(metadata=_metadata()).track_table("branch")


class DetectionOrderTests(unittest.TestCase):
    def test_the_reference_order_is_the_default_one(self) -> None:
        self.assertEqual(DETECTION_ORDERS[0], "reference_insertion_v0")


if __name__ == "__main__":
    unittest.main()
