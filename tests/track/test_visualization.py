"""The four rasters, and the two ways they differ from one another.

Two distinctions decide whether a rendered file matches the packaged one, and
both are easy to lose:

* ``tips.tif``/``roots.tif`` are **int32** and ``tracked_trajectories.tif`` and
  ``skel_mask.tif`` are **uint16**, because the reference wrote the first pair
  with ``dtype=int`` on Windows and the second pair as ``uint16`` outright;
* the artifact trajectory mask is **gated** on ``min_time_points`` and
  ``draw_tracks`` is not, so using the latter for the artifact would silently
  include branches the packaged run excluded.
"""

import unittest

import numpy as np

from branch.track.config import TrackConfig
from branch.track.contracts import TrackedBranch
from branch.track.reporting.visualization import (
    MASK_PATH,
    MASK_ROOT,
    MASK_TIP,
    VisualizationError,
    branch_mask,
    crop_box,
    draw_roots,
    draw_tracks,
    trajectory_mask,
    with_first_neighbour,
)

SHAPE = (3, 48, 48)

# A -- B -- T on row 10: A to B spans four pixels, B to T spans eight.
A, B, T = (10, 10), (10, 13), (10, 20)
AB = np.array([[10, column] for column in range(10, 14)])
BT = np.array([[10, column] for column in range(13, 21)])


def index(frames=3):
    return [{A: {B: AB}, B: {A: AB, T: BT}, T: {B: BT}} for _ in range(frames)]


def branch(track_id=0, label=0, frames=(0, 1, 2)):
    return TrackedBranch(tip_track_id=track_id, frames=list(frames),
                         path_nodes=[[B, T]] * len(frames),
                         link_path_nodes=[[]] * len(frames),
                         branch_index=label, emitted_count=len(frames))


class DrawRootsTests(unittest.TestCase):
    def test_the_stub_carries_the_track_id_plus_one(self) -> None:
        """Plus one so track 0 is distinguishable from background."""
        stack = draw_roots([[(7, A, B)]] + [[]] * 2, index(), SHAPE)
        self.assertEqual(int(stack[0, 10, 10]), 8)

    def test_the_stack_is_int32(self) -> None:
        """`np.zeros(shape, dtype=int)` on the machine that made the artifacts.
        A platform-dependent dtype cannot back a bit-exactness claim."""
        self.assertEqual(draw_roots([[]] * 3, index(), SHAPE).dtype, np.int32)

    def test_the_stub_is_half_the_edge_at_most(self) -> None:
        """`min(draw_length, len(edge) // 2)`, so two bases on one edge cannot
        paint over each other entirely. A--B is four pixels, so two."""
        stack = draw_roots([[(0, A, B)]] + [[]] * 2, index(), SHAPE)
        self.assertEqual(list(np.nonzero(stack[0, 10])[0]), [10, 11])

    def test_the_stub_runs_away_from_the_tracked_node(self) -> None:
        """The same edge from the other end paints the other half."""
        stack = draw_roots([[(0, B, A)]] + [[]] * 2, index(), SHAPE)
        self.assertEqual(list(np.nonzero(stack[0, 10])[0]), [12, 13])

    def test_draw_length_truncates_a_long_edge(self) -> None:
        stack = draw_roots([[(0, B, T)]] + [[]] * 2, index(), SHAPE, draw_length=2)
        self.assertEqual(list(np.nonzero(stack[0, 10])[0]), [13, 14])

    def test_a_later_detection_paints_over_an_earlier_one(self) -> None:
        """Detection order decides the overlap, which is the reference's order
        and therefore the artifact's."""
        stack = draw_roots([[(0, A, B), (5, A, B)]] + [[]] * 2, index(), SHAPE)
        self.assertEqual(int(stack[0, 10, 10]), 6)

    def test_an_unknown_edge_is_named(self) -> None:
        with self.assertRaises(VisualizationError) as caught:
            draw_roots([[(0, A, T)]] + [[]] * 2, index(), SHAPE)
        self.assertIn("no edge between", str(caught.exception))


class FirstNeighbourTests(unittest.TestCase):
    def test_a_tip_is_given_its_only_neighbour(self) -> None:
        rows = with_first_neighbour([[(3, T)]] + [[]] * 2, index())
        self.assertEqual(rows[0], [(3, T, B)])

    def test_a_node_with_no_edge_is_refused(self) -> None:
        indices = [{T: {}} for _ in range(3)]
        with self.assertRaises(VisualizationError) as caught:
            with_first_neighbour([[(0, T)]] + [[]] * 2, indices)
        self.assertIn("no incident edge", str(caught.exception))


class TrajectoryMaskTests(unittest.TestCase):
    def test_the_mask_carries_the_branch_index_plus_one(self) -> None:
        stack = trajectory_mask([branch(label=4)], index(), SHAPE, 3)
        self.assertEqual(int(stack[0, 10, 15]), 5)

    def test_the_stack_is_uint16(self) -> None:
        """`extract_branches` says so outright, unlike the int32 pair."""
        self.assertEqual(trajectory_mask([branch()], index(), SHAPE, 3).dtype,
                         np.uint16)

    def test_a_short_branch_keeps_its_label_but_contributes_nothing(self) -> None:
        """The gate applies to the mask, not to the numbering: the branch still
        has its index and its `branches/<i>/` directory."""
        short = branch(track_id=1, label=1, frames=(0, 1))
        stack = trajectory_mask([branch(label=0), short], index(), SHAPE, 3)
        self.assertEqual(sorted(set(stack.ravel().tolist())), [0, 1])

    def test_draw_tracks_applies_no_gate_at_all(self) -> None:
        """The one difference between `drawtracks.draw_tracks` and the artifact
        path -- and the reason draw_tracks backs `render` only.

        Both branches paint here. They overlap on frames 0 and 1, where the
        higher label wins, and only the long one reaches frame 2 -- so label 1
        appears exactly where the gated mask would have shown it and label 2
        appears where the gate would have shown nothing.
        """
        short = branch(track_id=1, label=1, frames=(0, 1))
        drawn = draw_tracks([branch(label=0), short], index(), SHAPE)
        gated = trajectory_mask([branch(label=0), short], index(), SHAPE, 3)
        self.assertEqual(sorted(set(drawn.ravel().tolist())), [0, 1, 2])
        self.assertEqual(sorted(set(gated.ravel().tolist())), [0, 1])
        self.assertEqual(int(drawn[0, 10, 15]), 2)
        self.assertEqual(int(gated[0, 10, 15]), 1)

    def test_the_higher_label_wins_where_two_branches_overlap(self) -> None:
        """Painted in ascending label order, so the later paint stands."""
        stack = trajectory_mask([branch(label=0), branch(track_id=1, label=6)],
                                index(), SHAPE, 3)
        self.assertEqual(int(stack[0, 10, 15]), 7)

    def test_a_branch_without_a_label_is_refused(self) -> None:
        unlabelled = TrackedBranch(tip_track_id=0, frames=[0, 1, 2],
                                   path_nodes=[[B, T]] * 3,
                                   link_path_nodes=[[]] * 3)
        with self.assertRaises(VisualizationError) as caught:
            trajectory_mask([unlabelled], index(), SHAPE, 3)
        self.assertIn("no branch_index", str(caught.exception))


class CropTests(unittest.TestCase):
    def test_the_box_is_half_open_with_the_margin_applied(self) -> None:
        box = crop_box(branch(), index(), SHAPE, margin=20)
        # rows 10..10 and columns 13..20, grown by 20 and clipped to 48.
        self.assertEqual(box, (0, 3, 0, 31, 0, 41))

    def test_the_box_is_clipped_to_the_movie(self) -> None:
        box = crop_box(branch(), index(), (3, 15, 25), margin=20)
        self.assertEqual(box, (0, 3, 0, 15, 0, 25))

    def test_a_zero_margin_is_the_bounding_box_itself(self) -> None:
        box = crop_box(branch(), index(), SHAPE, margin=0)
        self.assertEqual(box, (0, 3, 10, 11, 13, 21))


class BranchMaskTests(unittest.TestCase):
    def test_path_root_and_tip_are_labelled_one_two_and_three(self) -> None:
        box = crop_box(branch(), index(), SHAPE, margin=0)
        mask = branch_mask(branch(), index(), box)
        self.assertEqual(mask.shape, (3, 1, 8))
        self.assertEqual(list(mask[0, 0]),
                         [MASK_ROOT] + [MASK_PATH] * 6 + [MASK_TIP])

    def test_the_mask_is_uint16(self) -> None:
        box = crop_box(branch(), index(), SHAPE, margin=0)
        self.assertEqual(branch_mask(branch(), index(), box).dtype, np.uint16)

    def test_a_single_pixel_branch_reads_as_a_tip(self) -> None:
        """Root and tip are painted after the path and the tip last, so the
        ordering decides the label where all three coincide."""
        point = np.array([[10, 13]])
        indices = [{B: {T: point}, T: {B: point}}]
        one = TrackedBranch(tip_track_id=0, frames=[0], path_nodes=[[B, T]],
                            link_path_nodes=[[]], branch_index=0)
        mask = branch_mask(one, indices, (0, 1, 10, 11, 13, 14))
        self.assertEqual(int(mask[0, 0, 0]), MASK_TIP)


class RenderArtifactsTests(unittest.TestCase):
    def test_a_full_run_renders_three_stacks_with_the_right_dtypes(self) -> None:
        from branch.track.pipeline import track_sequence
        from branch.track.graph.paths import coordinate_index
        from branch.track.graph.construction import build_graphs
        from branch.track.reporting.visualization import render_artifacts

        from tests.track.fixtures import build
        from tests.track.test_graphs import PROFILES

        stack = build("soma_marked_y")
        config = TrackConfig(label_profile=PROFILES["soma_marked_y"][0],
                             pixels_per_um=16, frame_interval_s=30, min_time_points=3)
        result = track_sequence(stack, config)
        indices = [coordinate_index(g) for g in build_graphs(stack, config)]
        renders = render_artifacts(result, indices, stack.shape, config)

        self.assertEqual(renders.tips.dtype, np.int32)
        self.assertEqual(renders.roots.dtype, np.int32)
        self.assertEqual(renders.tracked_trajectories.dtype, np.uint16)
        self.assertTrue(renders.tips.any())
        self.assertTrue(renders.roots.any())
        self.assertEqual(sorted(renders.branch_masks), sorted(renders.crop_boxes))

    def test_a_mismatched_frame_count_is_refused(self) -> None:
        from branch.track.pipeline import track_sequence
        from branch.track.reporting.visualization import render_artifacts

        from tests.track.fixtures import build
        from tests.track.test_graphs import PROFILES

        stack = build("soma_marked_y")
        config = TrackConfig(label_profile=PROFILES["soma_marked_y"][0],
                             pixels_per_um=16, frame_interval_s=30, min_time_points=3)
        result = track_sequence(stack, config)
        with self.assertRaises(VisualizationError) as caught:
            render_artifacts(result, index(2), stack.shape, config)
        self.assertIn("same tracked range", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
