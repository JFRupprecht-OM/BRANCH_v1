"""The sparse-age exporter: hand cases, and the reference's own function.

"Age" here is narrower than the word suggests, and the hand cases are what say
so: it counts **frames since a piece of skeleton first appeared**, so material
already present in a branch's first frame is unknown forever, not zero.
"""

import unittest

import numpy as np

from branch.track.artifacts.export import (
    UNKNOWN_AGE,
    ExportError,
    branch_path_coordinates,
    sparse_age_stack,
)

SHAPE = (4, 20, 30)


def horizontal(row, first, last):
    """Pixel coordinates of a horizontal run, inclusive."""
    return np.array([[row, column] for column in range(first, last + 1)])


def growing():
    """A branch on row 10 that grows two pixels a frame from column 15."""
    return {0: {
        0: (horizontal(10, 10, 15), np.zeros((0, 2))),
        1: (horizontal(10, 10, 17), np.zeros((0, 2))),
        2: (horizontal(10, 10, 19), np.zeros((0, 2))),
    }}


class GrowthTests(unittest.TestCase):
    def test_the_first_frame_is_unknown_everywhere(self) -> None:
        """The movie never saw this material grow, so its age is not zero --
        it is unavailable. In a uint8 raster the two look the same, which is a
        property of the artifact rather than of this port."""
        stack = sparse_age_stack(growing(), SHAPE)
        self.assertTrue(np.all(stack[0] == UNKNOWN_AGE))

    def test_new_material_starts_at_age_one(self) -> None:
        """Pixels beyond where the branch previously reached fall off the right
        of the interpolation, which is what makes them new."""
        stack = sparse_age_stack(growing(), SHAPE)
        self.assertEqual(list(stack[1, 10, 10:20]), [0, 0, 0, 0, 0, 0, 1, 1, 0, 0])

    def test_age_increments_by_one_a_frame(self) -> None:
        """Frame 2 re-samples frame 1's ages at the same arc length and adds
        one, so last frame's new growth is this frame's age two."""
        stack = sparse_age_stack(growing(), SHAPE)
        self.assertEqual(list(stack[2, 10, 10:20]), [0, 0, 0, 0, 0, 0, 2, 2, 1, 1])

    def test_material_present_from_the_start_stays_unknown(self) -> None:
        """The NaN is carried forward by the interpolation rather than decaying
        into a number, which is the honest answer for the whole movie."""
        stack = sparse_age_stack(growing(), SHAPE)
        for frame in range(3):
            with self.subTest(frame=frame):
                self.assertTrue(np.all(stack[frame, 10, 10:16] == UNKNOWN_AGE))


class BasisChangeTests(unittest.TestCase):
    """A basis change moves where arc length is measured from, so the previous
    frame's ages must be re-sampled at a corrected distance."""

    #: Frames 0 and 1 measure the branch from column 13; frame 2 measures it
    #: from column 10, three pixels further in. Frame 1 grew columns 21 and 22,
    #: so those are the only pixels with a known age going into frame 2.
    def _paths(self, link):
        return {0: {
            0: (horizontal(10, 13, 20), np.zeros((0, 2))),
            1: (horizontal(10, 13, 22), np.zeros((0, 2))),
            2: (horizontal(10, 10, 22), link),
        }}

    #: The link path runs between the old base (column 13) and the new one
    #: (column 10). Which end it *starts* at is what sets the sign, so the two
    #: orientations are the two cases.
    FROM_NEW_BASE = horizontal(10, 10, 13)          # starts where frame 2 starts
    FROM_OLD_BASE = horizontal(10, 10, 13)[::-1]    # starts at the old base

    def test_a_link_from_the_old_base_shifts_the_ages_outward(self) -> None:
        """``modifier = -3``: frame 1's ages are re-sampled three pixels early,
        so the two pixels it grew stay the two outermost pixels."""
        stack = sparse_age_stack(self._paths(self.FROM_OLD_BASE), SHAPE)
        self.assertEqual(list(stack[2, 10, 19:23]), [0, 0, 2, 2])

    def test_a_link_from_the_new_base_shifts_them_inward(self) -> None:
        """``modifier = +3``, the other sign: the same two ages land three
        pixels further in, and everything past them reads as new."""
        stack = sparse_age_stack(self._paths(self.FROM_NEW_BASE), SHAPE)
        self.assertEqual(list(stack[2, 10, 15:23]), [2, 2, 1, 1, 1, 1, 1, 1])

    def test_the_two_orientations_disagree(self) -> None:
        """Which is the whole point of the sign test: if the exporter ignored
        the orientation both would come out the same."""
        outward = sparse_age_stack(self._paths(self.FROM_OLD_BASE), SHAPE)
        inward = sparse_age_stack(self._paths(self.FROM_NEW_BASE), SHAPE)
        self.assertFalse(np.array_equal(outward[2], inward[2]))

    def test_ignoring_the_basis_change_gives_a_third_answer(self) -> None:
        """With no link path at all the ages sit between the two corrected
        placements, which is what makes the correction load-bearing."""
        plain = sparse_age_stack(self._paths(np.zeros((0, 2))), SHAPE)
        self.assertEqual(list(plain[2, 10, 19:23]), [2, 1, 1, 1])


class RefusalTests(unittest.TestCase):
    def test_an_empty_path_is_refused(self) -> None:
        paths = {0: {0: (np.zeros((0, 2)), np.zeros((0, 2)))}}
        with self.assertRaisesRegex(ExportError, "no pixels at frame 0"):
            sparse_age_stack(paths, SHAPE)

    def test_an_age_that_would_not_fit_the_dtype_is_refused(self) -> None:
        """Ages count frames, so a long enough movie overflows. Wrapping to zero
        would read as background, which is worse than failing."""
        frames = 400
        paths = {0: {t: (horizontal(10, 10, 10 + t), np.zeros((0, 2)))
                     for t in range(frames)}}
        with self.assertRaisesRegex(ExportError, "does not fit in uint8"):
            sparse_age_stack(paths, (frames, 20, 500))

    def test_a_wider_dtype_accepts_the_same_movie(self) -> None:
        frames = 400
        paths = {0: {t: (horizontal(10, 10, 10 + t), np.zeros((0, 2)))
                     for t in range(frames)}}
        stack = sparse_age_stack(paths, (frames, 20, 500), dtype=np.uint16)
        self.assertGreater(int(stack.max()), 255)

    def test_a_branch_without_a_label_is_refused(self) -> None:
        from branch.track.contracts import TrackedBranch

        branch = TrackedBranch(tip_track_id=0, frames=[0], path_nodes=[[(0, 0)]],
                               link_path_nodes=[[]])
        with self.assertRaisesRegex(ExportError, "no branch_index"):
            branch_path_coordinates([branch], [{}])


class OverlapTests(unittest.TestCase):
    def test_the_higher_branch_index_wins_where_two_overlap(self) -> None:
        """Same convention as the trajectory mask, so the two rasters agree
        about which branch owns a shared pixel."""
        paths = {
            0: {0: (horizontal(10, 10, 15), np.zeros((0, 2))),
                1: (horizontal(10, 10, 19), np.zeros((0, 2)))},
            5: {0: (horizontal(10, 10, 17), np.zeros((0, 2))),
                1: (horizontal(10, 10, 19), np.zeros((0, 2)))},
        }
        stack = sparse_age_stack(paths, SHAPE)
        # Branch 5 reached column 17 first, so it calls 18-19 new; branch 0
        # reached only 15, so it would have called 16-19 new. The higher index
        # is painted last and stands.
        self.assertEqual(list(stack[1, 10, 16:20]), [0, 0, 1, 1])


class PipelineTests(unittest.TestCase):
    def test_a_tracked_movie_exports_without_a_graph_round_trip(self) -> None:
        from branch.track.config import TrackConfig
        from branch.track.artifacts.export import sparse_age_from_branches
        from branch.track.graph.paths import coordinate_index
        from branch.track.graph.construction import build_graphs
        from branch.track.pipeline import track_sequence

        from tests.track.fixtures import build
        from tests.track.test_graphs import PROFILES

        stack = build("binary_y")
        config = TrackConfig(label_profile=PROFILES["binary_y"][0])
        result = track_sequence(stack, config)
        indices = [coordinate_index(g) for g in build_graphs(stack, config)]
        ages = sparse_age_from_branches(result.branches, indices, stack.shape)
        self.assertEqual(ages.shape, stack.shape)
        self.assertEqual(ages.dtype, np.uint8)
        self.assertTrue(np.all(ages[0] == UNKNOWN_AGE), "frame 0 cannot have an age")
        self.assertGreater(int(ages.max()), 0, "nothing grew")


class ReferenceAgreementTests(unittest.TestCase):
    """The reference exporter's own function body, on the same coordinates.

    It reaches ``useful`` only from its ``__main__`` block, so the harness stubs
    that and executes the real file.
    """

    @classmethod
    def setUpClass(cls) -> None:
        from tests.track._reference_harness import reference_available

        if not reference_available():
            raise unittest.SkipTest("reference/ is not present")
        from tests.track._reference_harness import load_sparse_age_export

        cls.reference = load_sparse_age_export()

    def _cases(self):
        """Coordinate dictionaries in the shape the packaged pickle holds."""
        rng = np.random.default_rng(20260728)
        for _ in range(12):
            branches = {}
            for index in range(int(rng.integers(1, 4))):
                row = int(rng.integers(3, 17))
                start = int(rng.integers(2, 8))
                reach = int(rng.integers(6, 14))
                frames = {}
                for t in range(int(rng.integers(2, 5))):
                    reach += int(rng.integers(0, 3))
                    link = np.zeros((0, 2))
                    if t and rng.random() < 0.4 and start > 2:
                        moved = start - int(rng.integers(1, 3))
                        link = horizontal(row, start, moved)
                        start = moved
                    frames[t] = (horizontal(row, start, start + reach), link)
                branches[index] = frames
            yield branches

    def test_the_export_matches_the_reference_pixel_for_pixel(self) -> None:
        for i, branches in enumerate(self._cases()):
            with self.subTest(case=i):
                shape = (5, 20, 40)
                ours = sparse_age_stack(branches, shape)
                theirs = self.reference.generate_sparse_age_from_tracking(
                    shape, {k: {t: (c, l, None, None) for t, (c, l) in v.items()}
                            for k, v in branches.items()})
                np.testing.assert_array_equal(ours, np.asarray(theirs))

    def test_the_unknown_value_is_what_the_reference_cast_produces(self) -> None:
        """The reference lets numpy cast NaN into a uint8 array, which is
        undefined behaviour. This pins the value it produces here, so the
        constant is a decision rather than an inherited accident."""
        self.assertEqual(int(np.array([np.nan]).astype(np.uint8)[0]), UNKNOWN_AGE)


if __name__ == "__main__":
    unittest.main()
