"""Frame and movie drivers on synthetic frames whose cuts can be read off the picture."""

import unittest

import networkx as nx
import numpy as np

from branch.cut.config import CutConfig
from branch.cut.contracts import (
    OUTPUT_CUT,
    OUTPUT_LABELS,
    OUTPUT_SKELETON,
    OUTPUT_SOMA_NODE,
    CutError,
)
from branch.cut.graph import to_graph
from branch.cut.pipeline import cut_frame, cut_movie, prepare_frame
from tests.cut import fixtures as fx


def cycles_left(labels: np.ndarray) -> int:
    """Cycles of the structure once its cut pixels are removed (no soma in the frame)."""
    kept = np.isin(labels, [OUTPUT_SKELETON, OUTPUT_SOMA_NODE]).astype(float)
    return len(nx.cycle_basis(to_graph(kept)))


class PrepareFrameTests(unittest.TestCase):
    def test_outputs(self) -> None:
        skeleton, soma = prepare_frame(fx.loop_frame())
        self.assertEqual(skeleton.shape, fx.SHAPE)
        self.assertTrue(np.issubdtype(skeleton.dtype, np.integer))
        self.assertEqual(sorted(np.unique(skeleton).tolist()), [0, 1])
        self.assertEqual(soma.dtype, bool)

    def test_the_soma_is_dilated_by_a_disk_of_five(self) -> None:
        """Rows 90-109, columns 8-27: the dilation reaches 5 pixels further, no more."""
        _, soma = prepare_frame(fx.loop_frame())
        self.assertTrue(soma[85, 17] and soma[114, 17] and soma[99, 3] and soma[99, 32])
        self.assertFalse(soma[84, 17] or soma[115, 17] or soma[99, 2] or soma[99, 33])
        # The corner of a disk is round: (85, 3) is 5 rows and 5 columns away.
        self.assertFalse(soma[85, 3])

    def test_the_skeleton_is_cleared_inside_the_soma(self) -> None:
        skeleton, _ = prepare_frame(fx.loop_frame())
        self.assertEqual(int(skeleton[90:110, 8:28].sum()), 0)
        self.assertEqual(int(skeleton[100, 28]), 1)       # first pixel outside it

    def test_small_objects_are_removed(self) -> None:
        """A 30-pixel line, a 15-pixel line and two single pixels go; the loop stays."""
        plain, _ = prepare_frame(fx.loop_frame())
        with_islands, _ = prepare_frame(fx.islands_frame())
        np.testing.assert_array_equal(with_islands, plain)

    def test_a_structure_under_200_pixels_is_removed_entirely(self) -> None:
        frame = np.zeros((100, 100), dtype=np.uint8)
        frame[50, 10:90] = 1
        skeleton, _ = prepare_frame(frame)
        self.assertEqual(int(skeleton.sum()), 0)
        kept, _ = prepare_frame(frame, CutConfig(min_object_size=50))
        self.assertEqual(int(kept.sum()), 80)

    def test_a_frame_must_be_two_dimensional(self) -> None:
        with self.assertRaises(CutError):
            prepare_frame(np.zeros((2, 10, 10), dtype=np.uint8))


class CutFrameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.skeleton, self.soma = prepare_frame(fx.loop_frame())

    def flat(self, value=10.0) -> np.ndarray:
        return np.full(fx.SHAPE, value)

    def test_the_planted_minimum_is_cut_in_the_first_pass(self) -> None:
        stability = self.flat()
        stability[50, 90] = 1.0                       # on the top side of the loop
        result = cut_frame(self.skeleton, self.soma, stability, frame=7)
        self.assertEqual([cut.to_dict() for cut in result.cuts],
                         [{"frame": 7, "order": 0, "pass_index": 0,
                           "pass_kind": "stability", "row": 50, "column": 90,
                           "value": 1.0}])
        self.assertEqual(int(result.labels[50, 90]), OUTPUT_CUT)
        self.assertEqual(int(np.count_nonzero(result.labels == OUTPUT_CUT)), 1)
        self.assertFalse(result.empty)
        self.assertFalse(result.iteration_cap_reached)

    def test_the_output_contract(self) -> None:
        stability = self.flat()
        stability[50, 90] = 1.0
        labels = cut_frame(self.skeleton, self.soma, stability).labels
        self.assertEqual(labels.dtype, np.uint8)
        self.assertEqual(labels.shape, fx.SHAPE)
        self.assertTrue(set(np.unique(labels).tolist()) <= set(OUTPUT_LABELS))
        # Everything but the soma-node pixels lies on the prepared skeleton.
        on_skeleton = self.skeleton > 0
        self.assertTrue(np.all(on_skeleton[np.isin(labels, [OUTPUT_SKELETON, OUTPUT_CUT])]))

    def test_soma_nodes_are_written_as_label_three(self) -> None:
        """The trunk leaves the soma at (100, 28); the soma centroid is (99.5, 17.5).

        int() truncates the centroid to (99, 17), a pixel that is not on the
        skeleton: the delivered code writes it all the same.
        """
        result = cut_frame(self.skeleton, self.soma, self.flat())
        self.assertEqual(result.soma_node_pixels, ((100, 28), (99, 17)))
        self.assertEqual(np.argwhere(result.labels == OUTPUT_SOMA_NODE).tolist(),
                         [[99, 17], [100, 28]])
        self.assertEqual(int(self.skeleton[99, 17]), 0)

    def test_a_flat_cycle_is_left_to_the_tip_pass(self) -> None:
        result = cut_frame(self.skeleton, self.soma, self.flat())
        self.assertEqual(len(result.cuts), 1)
        (cut,) = result.cuts
        self.assertEqual((cut.pass_kind, cut.pass_index), ("tip2tip", 3))
        # No tip-to-tip path goes around the loop the long way: the cut pixel
        # carries the lowest path count of the cycle.
        self.assertEqual(int(result.labels[cut.row, cut.column]), OUTPUT_CUT)

    def test_without_the_tip_pass_a_flat_cycle_stays_closed(self) -> None:
        result = cut_frame(self.skeleton, self.soma, self.flat(),
                           CutConfig(tip_pass=False))
        self.assertEqual(result.cuts, ())
        self.assertEqual(int(np.count_nonzero(result.labels == OUTPUT_CUT)), 0)

    def test_a_frame_without_any_stability_value_is_cut_by_the_tip_pass(self) -> None:
        result = cut_frame(self.skeleton, self.soma, self.flat(np.inf))
        self.assertEqual([cut.pass_kind for cut in result.cuts], ["tip2tip"])

    def test_no_stability_pass_means_only_the_tip_pass(self) -> None:
        stability = self.flat()
        stability[50, 90] = 1.0
        result = cut_frame(self.skeleton, self.soma, stability,
                           CutConfig(stability_passes=0))
        self.assertEqual([(cut.pass_kind, cut.pass_index) for cut in result.cuts],
                         [("tip2tip", 0)])

    def test_an_empty_frame(self) -> None:
        empty = np.zeros(fx.SHAPE, dtype=int)
        result = cut_frame(empty, np.zeros(fx.SHAPE, dtype=bool), self.flat())
        self.assertTrue(result.empty)
        self.assertEqual(result.labels.dtype, np.uint8)
        self.assertEqual(int(result.labels.sum()), 0)
        self.assertEqual(result.cuts, ())

    def test_shapes_must_agree(self) -> None:
        with self.assertRaises(CutError):
            cut_frame(self.skeleton, self.soma, np.zeros((10, 10)))


class TreeTests(unittest.TestCase):
    """After the two kinds of pass, no cycle is left."""

    def check(self, name: str, stability: np.ndarray, expected_cuts: int) -> None:
        frame = fx.SYNTHETIC_FRAMES[name]()
        frame[frame == 2] = 0                          # no soma: every cycle counts
        skeleton, soma = prepare_frame(frame)
        self.assertEqual(len(nx.cycle_basis(to_graph(skeleton.astype(float)))),
                         expected_cuts)
        result = cut_frame(skeleton, soma, stability)
        self.assertEqual(len(result.cuts), expected_cuts)
        self.assertEqual(cycles_left(result.labels), 0)

    def test_ladder_two_cycles(self) -> None:
        self.check("ladder", fx.random_map(fx.SHAPE, 1)[0].astype(float), 2)

    def test_lattice_nine_cycles(self) -> None:
        self.check("lattice", fx.random_map(fx.SHAPE, 2)[0].astype(float), 9)

    def test_nested_three_cycles(self) -> None:
        self.check("nested", fx.random_map(fx.SHAPE, 3)[0].astype(float), 3)

    def test_lattice_with_a_flat_map_is_opened_by_the_tip_pass(self) -> None:
        self.check("lattice", np.full(fx.SHAPE, 0.5), 9)

    def test_lattice_with_a_tied_map(self) -> None:
        self.check("lattice", fx.tied_map(fx.SHAPE, 4)[0].astype(float), 9)


class CutMovieTests(unittest.TestCase):
    def test_each_frame_uses_its_own_stability(self) -> None:
        """Window 2, three frames, so each map has two planes.

        frame        0          1                  2
        forward      -          plane 0            plane 1
        persistence  plane 0    plane 1            -
        """
        frame = fx.loop_frame()
        labels = np.stack([frame, frame, frame])
        forward = np.full((2,) + fx.SHAPE, 10.0, dtype=np.float32)
        persistence = np.full((2,) + fx.SHAPE, 10.0, dtype=np.float32)
        persistence[0, 50, 90] = 1.0     # frame 0
        forward[0, 150, 90] = 2.0        # frame 1
        persistence[1, 50, 90] = 3.0     # frame 1, higher than the forward minimum
        forward[1, 50, 120] = 4.0        # frame 2
        result = cut_movie(labels, forward, persistence, CutConfig(age_window=2))
        self.assertEqual([(cut.frame, cut.row, cut.column, cut.value, cut.pass_kind)
                          for cut in result.cuts],
                         [(0, 50, 90, 1.0, "stability"),
                          (1, 150, 90, 2.0, "stability"),
                          (2, 50, 120, 4.0, "stability")])
        self.assertEqual(result.labels.shape, (3,) + fx.SHAPE)
        self.assertEqual(result.labels.dtype, np.uint8)
        self.assertEqual(result.config["age_window"], 2)

    def test_empty_frames_stay_empty(self) -> None:
        frame = fx.loop_frame()
        labels = np.stack([np.zeros_like(frame), frame])
        maps = np.full((1,) + fx.SHAPE, 10.0, dtype=np.float32)
        result = cut_movie(labels, maps, maps, CutConfig(age_window=2))
        self.assertEqual([item.empty for item in result.frames], [True, False])
        self.assertEqual(int(result.labels[0].sum()), 0)
        self.assertEqual(result.cuts_payload()["empty_frames"], [0])

    def test_progress_is_reported_per_frame(self) -> None:
        frame = np.zeros(fx.SHAPE, dtype=np.uint8)
        labels = np.stack([frame, frame, frame])
        maps = np.zeros((2,) + fx.SHAPE, dtype=np.float32)
        seen = []
        cut_movie(labels, maps, maps, CutConfig(age_window=2),
                  progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])

    def test_cuts_payload(self) -> None:
        frame = fx.loop_frame()
        labels = np.stack([frame, frame])
        maps = np.full((1,) + fx.SHAPE, 10.0, dtype=np.float32)
        maps[0, 50, 90] = 1.0
        payload = cut_movie(labels, maps, maps, CutConfig(age_window=2)).cuts_payload()
        self.assertEqual(payload["schema_version"], "branch.cut.cuts/v1")
        self.assertEqual(payload["frame_count"], 2)
        self.assertEqual(payload["cut_count"], 2)
        self.assertEqual(payload["labels"], {"background": 0, "skeleton": 1, "cut": 2,
                                             "soma_node": 3})
        self.assertEqual(payload["soma_node_pixels"]["0"], [[100, 28], [99, 17]])
        self.assertEqual([cut["frame"] for cut in payload["cuts"]], [0, 1])

    def test_input_errors(self) -> None:
        frame = fx.loop_frame()
        maps = np.zeros((1,) + fx.SHAPE, dtype=np.float32)
        with self.assertRaises(CutError):              # not a stack
            cut_movie(frame, maps, maps, CutConfig(age_window=2))
        with self.assertRaises(CutError):              # more frames than the maps cover
            cut_movie(np.stack([frame] * 3), maps, maps, CutConfig(age_window=2))
        with self.assertRaises(CutError):              # frame size
            cut_movie(np.zeros((2, 10, 10), np.uint8), maps, maps, CutConfig(age_window=2))
        with self.assertRaises(CutError):              # the two maps differ
            cut_movie(np.stack([frame] * 2), maps, np.zeros((2,) + fx.SHAPE, np.float32),
                      CutConfig(age_window=2))

    def test_the_inputs_are_not_modified(self) -> None:
        frame = fx.loop_frame()
        labels = np.stack([frame, frame])
        maps = fx.random_map(fx.SHAPE, 5)
        copies = labels.copy(), maps.copy()
        cut_movie(labels, maps, maps, CutConfig(age_window=2))
        np.testing.assert_array_equal(labels, copies[0])
        np.testing.assert_array_equal(maps, copies[1])


if __name__ == "__main__":
    unittest.main()
