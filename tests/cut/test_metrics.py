"""Hand-computed tests of the loop-opening WMAE.

Two kinds of test. The weighting is checked on a handful of numbers written
out in the docstrings. The image path (probes, projection, opened loops) is
checked on a diamond: a ring of 40 pixels joined corner to corner, which
thinning leaves unchanged and on which every step measures sqrt(2), so every
path length can be counted on the picture.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csgraph
from skimage import morphology

from branch.cut.cli import main
from branch.cut.contracts import CutError
from branch.cut.evaluation import evaluate_open_cycles, jsonable
from branch.cut.metrics import (
    CutMetricError,
    WmaeOptions,
    delivered_metrics,
    distances_between,
    get_pairwise_distance,
    ground_truth_skeleton,
    legacy_soma_mask,
    locate_probes,
    pixel_graph,
    prepare_prediction,
    probe_ground_truth,
    project_on_cs_graph,
    sample_probes,
    score_method,
    weighted_mean_absolute_error,
)
from branch.shared.tiff import write_tiff

ROOT2 = 2.0 ** 0.5
INF, NAN = np.inf, np.nan


# --------------------------------------------------------------------------
# The weighting, on numbers
# --------------------------------------------------------------------------


class DeliveredMetricsTests(unittest.TestCase):
    def test_equal_weight_per_bin_and_the_last_bin_edge(self) -> None:
        """Four pairs, two bins.

        ground truth   1    2    3    4
        prediction     1    3    3    6
        error          0    1    0    2

        Edges 1, 2.5, 4. Bin 0 holds distances 1 and 2 (mean 0.5). Bin 1 holds
        3 and 4, but the test is ``d < 4``: the pair at 4 gets weight 0, and
        the mean of the bin is that of the pair at 3 alone, 0. Each bin counts
        equally in principle; here bin 0 weighs 2 x 1/2 and bin 1 weighs
        1 x 1/2, so the total is (0 + 1 + 0) / 3 = 1/3.
        """
        gt = np.array([1.0, 2.0, 3.0, 4.0])
        pred = np.array([1.0, 3.0, 3.0, 6.0])
        result = delivered_metrics(gt, pred, np.zeros(4, dtype=bool), nbins=2)
        self.assertEqual(result["bin_edges"].tolist(), [1.0, 2.5, 4.0])
        self.assertEqual(result["mean_error"].tolist(), [0.5, 0.0])
        self.assertAlmostEqual(result["total_weighted_mean_error"], 1.0 / 3.0)
        self.assertEqual(sorted(result), sorted([
            "prop_rejected", "prop_disconnected", "prop_disconnected_total",
            "total_weighted_mean_error", "total_weighted_std",
            "rel_total_weighted_mean_error", "rel_total_weighted_std", "bin_edges",
            "mean_error", "std_error", "rel_mean_error", "rel_std_error"]))

    def test_relative_error(self) -> None:
        """Same pairs: relative errors 0, 1/2, 0, 1/2; the pair at 4 weighs 0."""
        gt = np.array([1.0, 2.0, 3.0, 4.0])
        pred = np.array([1.0, 3.0, 3.0, 6.0])
        result = delivered_metrics(gt, pred, np.zeros(4, dtype=bool), nbins=2)
        self.assertEqual(result["rel_mean_error"].tolist(), [0.25, 0.0])
        self.assertAlmostEqual(result["rel_total_weighted_mean_error"], 0.5 / 3.0)

    def test_rejected_and_disconnected_pairs(self) -> None:
        """Four probes, six pairs; probe 3 is rejected, pair (0, 1) has no path.

        pair          (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
        ground truth    1     2     3     4     5     6
        prediction     inf    4    nan    5    nan   nan

        prop_rejected = 1 probe of 4. prop_disconnected = 1 pair without a
        path over (6 pairs - 1 rejected probe) = 1/5, the delivered
        denominator. prop_disconnected_total = 4 pairs of 6. Two pairs are
        kept, at distances 2 and 4; with one bin the pair at 4 sits on the
        right edge and weighs 0, so the total is the error at 2, which is 2.
        """
        gt = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        pred = np.array([INF, 4.0, NAN, 5.0, NAN, NAN])
        rejected = np.array([False, False, False, True])
        result = delivered_metrics(gt, pred, rejected, nbins=1)
        self.assertEqual(result["prop_rejected"], 0.25)
        self.assertEqual(result["prop_disconnected"], 0.2)
        self.assertAlmostEqual(result["prop_disconnected_total"], 4.0 / 6.0)
        self.assertEqual(result["total_weighted_mean_error"], 2.0)
        self.assertEqual(result["mean_error"].tolist(), [2.0])

    def test_no_pair_left(self) -> None:
        with self.assertRaises(CutMetricError):
            delivered_metrics(np.array([1.0]), np.array([INF]), np.array([False, False]))


class WeightingTests(unittest.TestCase):
    GT = np.array([1.0, 2.0, 3.0, 4.0, 60.0])
    PRED = np.array([1.0, 3.0, 3.0, 6.0, 100.0])

    def test_default_cutoff_leaves_out_the_far_pair(self) -> None:
        """Up to 50 px the pairs are those of the two-bin example: 1/3."""
        result = weighted_mean_absolute_error(self.GT, self.PRED, WmaeOptions(bins=2))
        self.assertAlmostEqual(result["wmae"], 1.0 / 3.0)
        self.assertEqual((result["kept_pairs"], result["scored_pairs"]), (5, 4))
        self.assertEqual(result["pairs_with_zero_weight"], 1)

    def test_whole_range(self) -> None:
        """Edges 1, 30.5, 60: bin 0 holds the four near pairs (mean 0.75); the
        far pair is on the right edge and weighs 0. Total 0.75."""
        result = weighted_mean_absolute_error(self.GT, self.PRED,
                                              WmaeOptions(bins=2, max_distance=None))
        self.assertAlmostEqual(result["wmae"], 0.75)
        self.assertEqual(result["scored_pairs"], 5)
        self.assertEqual(result["pairs_with_zero_weight"], 1)
        self.assertEqual([entry["pairs"] for entry in result["bins"]], [4, 1])
        self.assertEqual(result["bins"][0]["mean_error"], 0.75)
        self.assertIsNone(result["bins"][1]["mean_error"])

    def test_the_default_equals_the_delivered_weighting_on_the_kept_pairs(self) -> None:
        rng = np.random.default_rng(0)
        gt = rng.uniform(1, 200, size=4000)
        pred = gt + rng.normal(0, 5, size=4000)
        local = gt <= 50
        expected = delivered_metrics(gt[local], pred[local], np.zeros(2, dtype=bool))
        result = weighted_mean_absolute_error(gt, pred)
        self.assertEqual(result["wmae"], float(expected["total_weighted_mean_error"]))
        self.assertEqual(result["weighted_std"], float(expected["total_weighted_std"]))

    def test_integer_bins_equal_weight_and_inverse_frequency(self) -> None:
        """Distances 1, 1, 1, 2 with errors 0, 1, 2, 2.

        e_1 = 1 over three pairs, e_2 = 2 over one pair.
        Equal weight per distance: (1 + 2) / 2 = 1.5.
        SI formula: w_1 = (1/3) / (1/3 + 1) = 1/4 and w_2 = 3/4, so
        1/4 x 1 + 3/4 x 2 = 1.75.
        """
        gt = np.array([1.0, 1.0, 1.0, 2.0])
        pred = np.array([1.0, 2.0, 3.0, 4.0])
        equal = weighted_mean_absolute_error(
            gt, pred, WmaeOptions(binning="integer", max_distance=None))
        inverse = weighted_mean_absolute_error(
            gt, pred, WmaeOptions(binning="integer", weighting="inverse_frequency",
                                  max_distance=None))
        self.assertAlmostEqual(equal["wmae"], 1.5)
        self.assertAlmostEqual(inverse["wmae"], 1.75)
        self.assertEqual([(entry["distance"], entry["pairs"], entry["mean_error"])
                          for entry in equal["bins"]], [(1, 3, 1.0), (2, 1, 2.0)])

    def test_inverse_frequency_weighs_each_pair_by_one_over_n_squared(self) -> None:
        """The same 1.75, written pair by pair: weights 1/9, 1/9, 1/9 and 1."""
        errors = np.array([0.0, 1.0, 2.0, 2.0])
        weights = np.array([1 / 9, 1 / 9, 1 / 9, 1.0])
        by_pair = float(np.sum(weights * errors) / np.sum(weights))
        self.assertAlmostEqual(by_pair, 1.75)
        gt = np.array([1.0, 1.0, 1.0, 2.0])
        result = weighted_mean_absolute_error(
            gt, gt + errors, WmaeOptions(binning="integer", weighting="inverse_frequency",
                                         max_distance=None))
        self.assertAlmostEqual(result["wmae"], by_pair)

    def test_integer_cutoff_applies_to_the_rounded_distance(self) -> None:
        """50.4 rounds to 50 and stays; 50.6 rounds to 51 and goes."""
        gt = np.array([1.4, 1.6, 50.4, 50.6])
        result = weighted_mean_absolute_error(gt, gt + 1.0, WmaeOptions(binning="integer"))
        self.assertEqual(result["scored_pairs"], 3)
        self.assertEqual([entry["distance"] for entry in result["bins"]], [1, 2, 50])

    def test_pairs_without_a_finite_length_are_left_out(self) -> None:
        gt = np.array([1.0, 2.0, 3.0, 4.0])
        pred = np.array([1.0, INF, NAN, 4.0])
        result = weighted_mean_absolute_error(gt, pred, WmaeOptions(bins=1))
        self.assertEqual(result["kept_pairs"], 2)

    def test_options_are_validated(self) -> None:
        for bad in ({"weighting": "mean"}, {"binning": "log"},
                    {"weighting": "inverse_frequency"},             # needs integer bins
                    {"max_distance": 0}, {"max_distance": -5.0}, {"max_distance": "50"},
                    {"bins": 0}, {"bins": 2.5}, {"n_probe_points": 1}, {"seed": -1},
                    {"match_distance": -1.0}):
            with self.subTest(bad=bad):
                with self.assertRaises(CutMetricError):
                    WmaeOptions(**bad)
        self.assertTrue(issubclass(CutMetricError, CutError))

    def test_defaults(self) -> None:
        self.assertEqual(WmaeOptions().to_dict(), {
            "weighting": "equal_per_distance", "max_distance": 50.0, "binning": "histogram",
            "bins": 50, "match_distance": 5.0, "n_probe_points": 1000, "seed": 12345})
        self.assertFalse(WmaeOptions().is_delivered_scheme)
        self.assertTrue(WmaeOptions(max_distance=None).is_delivered_scheme)


# --------------------------------------------------------------------------
# The image path, on a diamond
# --------------------------------------------------------------------------

SHAPE = (41, 41)
TOP, LEFT, BOTTOM, RIGHT = (10, 20), (20, 10), (30, 20), (20, 30)


def diamond() -> np.ndarray:
    """The 40 pixels at city-block distance 10 from (20, 20), as a boolean image."""
    rows, columns = np.indices(SHAPE)
    return (np.abs(rows - 20) + np.abs(columns - 20)) == 10


def step(index: int):
    """Pixel number ``index`` of the diamond, counted from the top, leftwards.

    0 is the top corner, 10 the left one, 20 the bottom one, 30 the right one.
    Neighboring numbers are sqrt(2) apart.
    """
    index %= 40
    if index <= 10:
        return (10 + index, 20 - index)
    if index <= 20:
        return (10 + index, index)
    if index <= 30:
        return (50 - index, index)
    return (50 - index, 60 - index)


def ground_truth() -> np.ndarray:
    """The diamond with its contact point on the top corner: the loop opens there."""
    mask = diamond().astype(np.uint8)
    mask[TOP] = 3
    return mask


def structure(cut) -> np.ndarray:
    """A Branch.Cut output: the diamond, a cut pixel, the root on the bottom corner."""
    image = diamond().astype(np.uint8)
    image[cut] = 2
    image[BOTTOM] = 3
    return image


#: Probes A, B, C, D: one step each side of the top corner, one step each side
#: of the left corner.
PROBES = np.array([step(1), step(39), step(9), step(11)])


class DiamondGeometryTests(unittest.TestCase):
    def test_the_diamond_is_a_ring_of_forty_pixels_thinning_keeps(self) -> None:
        ring = diamond()
        self.assertEqual(int(ring.sum()), 40)
        np.testing.assert_array_equal(morphology.skeletonize(ring), ring)
        self.assertEqual([step(0), step(10), step(20), step(30)], [TOP, LEFT, BOTTOM, RIGHT])
        self.assertTrue(all(ring[step(index)] for index in range(40)))

    def test_ground_truth_skeleton_drops_the_contact_point(self) -> None:
        skeleton = ground_truth_skeleton(ground_truth())
        self.assertEqual(int(skeleton.sum()), 39)
        self.assertFalse(skeleton[TOP])

    def test_ground_truth_skeleton_keeps_the_root_region(self) -> None:
        mask = np.zeros((9, 30), dtype=np.uint8)
        mask[4, 2:15] = 1
        mask[4, 15:28] = 2
        self.assertEqual(int(ground_truth_skeleton(mask).sum()), 26)

    def test_pixel_graph_steps_measure_root_two(self) -> None:
        graph, coordinates = pixel_graph(ground_truth_skeleton(ground_truth()))
        self.assertEqual(coordinates.shape, (39, 2))
        indices = locate_probes(np.array([step(1), step(2), step(39)]), coordinates)
        distances = distances_between(graph, indices)
        self.assertAlmostEqual(distances[0, 1], ROOT2)
        self.assertAlmostEqual(distances[0, 2], 38 * ROOT2)     # the long way: open at the top
        self.assertEqual(distances[0, 0], 0.0)

    def test_a_junction_offers_no_diagonal_shortcut(self) -> None:
        """skan keeps a minimum spanning tree among the pixels with three neighbors or more.

        A horizontal line of five pixels with one pixel above its middle::

            . . S . .          S = (0, 2)
            a b c d e          a..e = (1, 0)..(1, 4)

        S, b, c and d each have three neighbors. Among them the links of
        length 1 (S-c, b-c, c-d) form the tree; the two diagonals S-b and S-d
        are dropped. From S to a the path is therefore S-c-b-a, 3 pixels, and
        not S-b-a, 1 + sqrt(2).
        """
        image = np.zeros((2, 5), dtype=bool)
        image[1, :] = True
        image[0, 2] = True
        graph, coordinates = pixel_graph(image)
        indices = locate_probes(np.array([[0, 2], [1, 0], [1, 4], [1, 1]]), coordinates)
        distances = distances_between(graph, indices)
        self.assertAlmostEqual(distances[0, 1], 3.0)            # S to a
        self.assertAlmostEqual(distances[0, 2], 3.0)            # S to e
        self.assertAlmostEqual(distances[0, 3], 2.0)            # S to b: through c
        self.assertAlmostEqual(distances[1, 2], 4.0)            # along the line, unchanged
        self.assertLess(1 + ROOT2, distances[0, 1])             # the shortcut a plain graph has

    def test_distances_between_equals_the_all_pairs_matrix(self) -> None:
        """The delivered code selects from the full matrix; the values are the same."""
        graph, coordinates = pixel_graph(diamond())
        full = csgraph.shortest_path(graph, return_predecessors=True)[0]
        indices = np.array([3, 17, 3, 39, 0])                   # with a repeat
        np.testing.assert_array_equal(distances_between(graph, indices),
                                      full[np.ix_(indices, indices)])

    def test_an_empty_image_cannot_be_scored(self) -> None:
        with self.assertRaises(CutMetricError):
            pixel_graph(np.zeros((5, 5), dtype=bool))

    def test_locate_probes_refuses_a_point_off_the_skeleton(self) -> None:
        _, coordinates = pixel_graph(diamond())
        with self.assertRaises(CutMetricError):
            locate_probes(np.array([[0, 0]]), coordinates)


class PredictionTests(unittest.TestCase):
    def test_the_legacy_soma_mask_is_always_empty(self) -> None:
        """Quirk 1: a boolean image never equals 2."""
        self.assertEqual(int(legacy_soma_mask(diamond()).sum()), 0)
        self.assertEqual(int(legacy_soma_mask(np.ones((5, 5), dtype=bool)).sum()), 0)

    def test_a_structure_is_opened_at_its_cut(self) -> None:
        prepared = prepare_prediction(structure(LEFT), "structure", diamond())
        self.assertEqual(prepared.dtype, bool)
        self.assertEqual(int(prepared.sum()), 39)
        self.assertFalse(prepared[LEFT])
        self.assertTrue(prepared[BOTTOM])                      # the root pixel is kept

    def test_root_pixels_are_joined_to_their_centroid(self) -> None:
        """Roots at (5, 5) and (5, 15): centroid (5, 10); the line between them is added."""
        image = np.zeros((11, 21), dtype=np.uint8)
        image[5, 0:6] = 1
        image[5, 15:21] = 1
        image[5, 5] = 3
        image[5, 15] = 3
        prepared = prepare_prediction(image, "structure", np.zeros((11, 21), dtype=bool))
        self.assertTrue(prepared[5].all())
        self.assertEqual(int(prepared.sum()), 21)
        self.assertEqual(int(image[5, 10]), 0)                 # the input is not modified

    def test_a_structure_needs_a_root_pixel(self) -> None:
        image = diamond().astype(np.uint8)
        with self.assertRaises(CutMetricError):
            prepare_prediction(image, "structure", diamond())

    def test_a_skeleton_prediction_keeps_labels_one_and_three_only(self) -> None:
        image = diamond().astype(np.uint8)
        image[LEFT] = 7                                         # an unknown label: dropped
        image[BOTTOM] = 3
        prepared = prepare_prediction(image, "skeleton", diamond())
        self.assertEqual(int(prepared.sum()), 39)
        self.assertFalse(prepared[LEFT])

    def test_kind_and_shape_are_checked(self) -> None:
        with self.assertRaises(CutMetricError):
            prepare_prediction(structure(LEFT), "trees", diamond())
        with self.assertRaises(CutMetricError):
            prepare_prediction(structure(LEFT), "structure", np.zeros((5, 5), dtype=bool))


class ProjectionTests(unittest.TestCase):
    def test_nearest_pixel_and_first_index_on_a_tie(self) -> None:
        coordinates = np.array([[0, 0], [0, 2], [0, 10]])
        index, distance = project_on_cs_graph(np.array([[0, 1], [3, 10]]), coordinates)
        self.assertEqual(index.tolist(), [0, 2])               # (0, 1) ties between 0 and 1
        self.assertEqual(distance.tolist(), [1.0, 3.0])

    def test_a_shifted_line_gives_the_same_lengths(self) -> None:
        """Ground truth on row 5, prediction on row 7: 2 px away, accepted."""
        prediction = np.zeros((12, 25), dtype=bool)
        prediction[7, 0:21] = True
        graph, coordinates = pixel_graph(prediction)
        probes = np.array([[5, 2], [5, 6], [5, 12]])
        distances, rejected = get_pairwise_distance(probes, graph, coordinates, 5)
        self.assertEqual(rejected.tolist(), [False, False, False])
        self.assertEqual(distances.tolist(), [4.0, 10.0, 6.0])

    def test_a_gap_disconnects_and_a_far_probe_is_rejected(self) -> None:
        prediction = np.zeros((30, 25), dtype=bool)
        prediction[7, 0:8] = True
        prediction[7, 10:21] = True                             # a gap at columns 8-9
        graph, coordinates = pixel_graph(prediction)
        probes = np.array([[5, 2], [5, 6], [5, 12], [20, 12]])  # the last one is 13 px away
        distances, rejected = get_pairwise_distance(probes, graph, coordinates, 5)
        self.assertEqual(rejected.tolist(), [False, False, False, True])
        # pairs (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
        self.assertEqual(distances[0], 4.0)
        self.assertTrue(np.isinf(distances[1]) and np.isinf(distances[3]))
        self.assertTrue(np.isnan(distances[2]) and np.isnan(distances[4])
                        and np.isnan(distances[5]))


class SamplingTests(unittest.TestCase):
    def test_probes_are_label_one_pixels_of_the_skeleton(self) -> None:
        mask = ground_truth()
        mask[step(20)] = 2                                      # a root pixel: never a probe
        _, coordinates = pixel_graph(ground_truth_skeleton(mask))
        indices = sample_probes(mask, coordinates, np.random.RandomState(1), 38)
        self.assertEqual(len(set(indices.tolist())), 38)
        self.assertTrue(all(mask[tuple(coordinates[index])] == 1 for index in indices))

    def test_the_stream_is_numpy_s_seeded_global_one(self) -> None:
        """The delivered code calls np.random.seed once, then np.random.choice."""
        mask = ground_truth()
        _, coordinates = pixel_graph(ground_truth_skeleton(mask))
        state = np.random.get_state()
        try:
            np.random.seed(12345)
            candidates = np.nonzero(mask[coordinates[:, 0], coordinates[:, 1]] == 1)[0]
            first = np.random.choice(candidates, replace=False, size=10)
            second = np.random.choice(candidates, replace=False, size=10)
        finally:
            np.random.set_state(state)
        rng = np.random.RandomState(12345)
        np.testing.assert_array_equal(sample_probes(mask, coordinates, rng, 10), first)
        np.testing.assert_array_equal(sample_probes(mask, coordinates, rng, 10), second)

    def test_too_few_pixels_is_an_error(self) -> None:
        mask = ground_truth()
        _, coordinates = pixel_graph(ground_truth_skeleton(mask))
        with self.assertRaises(CutMetricError):
            sample_probes(mask, coordinates, np.random.RandomState(0), 40)

    def test_frames_share_one_stream_in_order(self) -> None:
        masks = [ground_truth(), ground_truth()]
        options = WmaeOptions(n_probe_points=5)
        first, second = probe_ground_truth(["a", "b"], masks, options)
        self.assertFalse(np.array_equal(first.coordinates, second.coordinates))
        again = probe_ground_truth(["a", "b"], masks, options)
        np.testing.assert_array_equal(first.coordinates, again[0].coordinates)
        np.testing.assert_array_equal(second.coordinates, again[1].coordinates)


class MisplacedCutTests(unittest.TestCase):
    """The ground truth opens the diamond at the top; one prediction cuts it on the left.

    Pixels are numbered 0 to 39 from the top corner, leftwards; a step is
    sqrt(2). Probes A = 1, B = 39, C = 9, D = 11. With the loop open at 0 the
    length between i and j is |i - j| steps. With the loop open at 10 instead,
    positions become A 41, B 39, C 49, D 11.

    pair                 A-B  A-C  A-D  B-C  B-D  C-D
    ground truth (steps)  38    8   10   30   28    2
    cut on the left       2    8   30   10   28   38
    error (steps)         36    0   20   20    0   36
    """

    GT_STEPS = [38, 8, 10, 30, 28, 2]
    ERROR_STEPS = [36, 0, 20, 20, 0, 36]

    def frames(self):
        return probe_ground_truth(["diamond.tif"], [ground_truth()], WmaeOptions(),
                                  probe_points={"diamond.tif": PROBES})

    def score(self, cut, **options):
        return score_method(self.frames(), [structure(cut)], "structure",
                            WmaeOptions(**options))

    def test_ground_truth_lengths(self) -> None:
        (frame,) = self.frames()
        np.testing.assert_allclose(frame.distances, np.array(self.GT_STEPS) * ROOT2)

    def test_the_right_cut_has_no_error(self) -> None:
        for options in ({}, {"max_distance": None}, {"binning": "integer"}):
            with self.subTest(options=options):
                self.assertAlmostEqual(self.score(TOP, **options)["wmae"], 0.0)

    def test_integer_distances_whole_range(self) -> None:
        """Six pairs at six different rounded distances: the plain mean,
        112 / 6 steps. Both weightings agree when every distance has one pair."""
        expected = 112.0 / 6.0 * ROOT2
        for weighting in ("equal_per_distance", "inverse_frequency"):
            with self.subTest(weighting=weighting):
                result = self.score(LEFT, binning="integer", max_distance=None,
                                    weighting=weighting)
                self.assertAlmostEqual(result["wmae"], expected)
                self.assertEqual(result["scored_pairs"], 6)

    def test_integer_distances_up_to_fifty_pixels(self) -> None:
        """A-B is 38 steps = 53.7 px and is left out: (0 + 20 + 20 + 0 + 36) / 5 steps."""
        result = self.score(LEFT, binning="integer")
        self.assertAlmostEqual(result["wmae"], 76.0 / 5.0 * ROOT2)
        self.assertEqual(result["scored_pairs"], 5)

    def test_two_histogram_bins_whole_range(self) -> None:
        """Edges at 2, 20 and 38 steps, three pairs in each bin.

        Bin 0 holds 8, 10 and 2 steps (errors 0, 20, 36), each pair weighing
        1/3. Bin 1 holds 30, 28 and 38 (errors 20, 0, 36), but the pair at 38
        is on the right edge and weighs 0, so the bin weighs 2/3 in all.
        Total (56/3 + 20/3) / (1 + 2/3) = 76/5 steps."""
        result = self.score(LEFT, bins=2, max_distance=None)
        self.assertAlmostEqual(result["wmae"], 76.0 / 5.0 * ROOT2)
        self.assertEqual(result["pairs_with_zero_weight"], 1)
        self.assertEqual([entry["pairs"] for entry in result["bins"]], [3, 3])
        # The mean of bin 1 is that of the two pairs inside it: (20 + 0) / 2.
        self.assertAlmostEqual(result["bins"][1]["mean_error"], 10.0 * ROOT2)

    def test_two_histogram_bins_up_to_fifty_pixels(self) -> None:
        """Without A-B the edges are 2, 16 and 30 steps.

        Bin 0 is unchanged: three pairs weighing 1/3 each, errors 0, 20, 36.
        Bin 1 holds 28 (error 0) and 30; the pair at 30 is on the right edge
        and weighs 0, so the bin weighs 1/2.
        Total (56/3 + 0) / (1 + 1/2) = 112/9 steps."""
        result = self.score(LEFT, bins=2)
        self.assertAlmostEqual(result["wmae"], 112.0 / 9.0 * ROOT2)
        self.assertEqual((result["kept_pairs"], result["scored_pairs"]), (6, 5))

    def test_counts_and_delivered_fields(self) -> None:
        result = self.score(LEFT, bins=2)
        self.assertEqual((result["probes"], result["rejected_probes"], result["pairs"]),
                         (4, 0, 6))
        self.assertEqual(result["prop_rejected"], 0.0)
        self.assertEqual(result["kind"], "structure")
        # The delivered fields are always the whole-range ones, whatever the cutoff.
        self.assertAlmostEqual(float(result["delivered_metrics"]["total_weighted_mean_error"]),
                               76.0 / 5.0 * ROOT2)

    def test_the_number_of_predictions_must_match(self) -> None:
        with self.assertRaises(CutMetricError):
            score_method(self.frames(), [], "structure")


class FolderEvaluationTests(unittest.TestCase):
    """``evaluate_open_cycles`` and ``python -m branch.cut evaluate`` on folders."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        for name in ("a.tif", "b.tif"):
            write_tiff(cls.root / "mask" / name, ground_truth())
            write_tiff(cls.root / "good" / name, structure(TOP))
            write_tiff(cls.root / "bad" / name, structure(LEFT))
            other = diamond().astype(np.uint8)
            other[RIGHT] = 0                                   # another method: open on the right
            write_tiff(cls.root / "other" / name, other)
        write_tiff(cls.root / "mask" / "_ignored.tif", ground_truth())
        cls.probes = {"a.tif": PROBES, "b.tif": PROBES}
        cls.probe_file = cls.root / "probes.json"
        cls.probe_file.write_text(json.dumps({name: points.tolist()
                                              for name, points in cls.probes.items()}),
                                  encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_report(self) -> None:
        report = evaluate_open_cycles(
            self.root / "mask",
            {"good": (self.root / "good", "structure"), "bad": (self.root / "bad", "structure"),
             "other": (self.root / "other", "skeleton")},
            WmaeOptions(binning="integer"), self.probes)
        self.assertEqual(report["ground_truth"]["frames"], ["a.tif", "b.tif"])
        self.assertEqual(report["schema_version"], "branch.cut.metrics/v1")
        self.assertAlmostEqual(report["methods"]["good"]["wmae"], 0.0)
        # Two identical frames: every distance has two pairs, the mean is unchanged.
        self.assertAlmostEqual(report["methods"]["bad"]["wmae"], 76.0 / 5.0 * ROOT2)
        self.assertEqual(report["methods"]["bad"]["pairs"], 12)
        self.assertEqual(report["methods"]["other"]["kind"], "skeleton")
        self.assertGreater(report["methods"]["other"]["wmae"], 0.0)
        json.dumps(jsonable(report), allow_nan=False)           # strict JSON

    def test_drawn_probes_are_reported(self) -> None:
        report = evaluate_open_cycles(self.root / "mask",
                                      {"good": (self.root / "good", "structure")},
                                      WmaeOptions(n_probe_points=12))
        self.assertEqual(report["probe_points"]["a.tif"].shape, (12, 2))
        self.assertFalse(report["ground_truth"]["probes_given"])
        self.assertAlmostEqual(report["methods"]["good"]["wmae"], 0.0)

    def test_errors(self) -> None:
        with self.assertRaises(CutError):
            evaluate_open_cycles(self.root / "absent", {"x": (self.root / "good", "structure")})
        with self.assertRaises(CutError):
            evaluate_open_cycles(self.root / "mask", {})
        with self.assertRaises(CutError):                       # a folder without the frames
            evaluate_open_cycles(self.root / "mask", {"x": (self.root, "structure")},
                                 probe_points=self.probes)
        with self.assertRaises(CutError):                       # probes for one frame only
            evaluate_open_cycles(self.root / "mask", {"x": (self.root / "good", "structure")},
                                 probe_points={"a.tif": PROBES})

    def call(self, arguments):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            status = main(arguments)
        return status, json.loads(stream.getvalue())

    def test_command_line(self) -> None:
        output = self.root / "out" / "report.json"
        probes_out = self.root / "out" / "probes.json"
        status, summary = self.call([
            "evaluate", "--ground-truth", str(self.root / "mask"),
            "--structure", f"good={self.root / 'good'}",
            "--structure", f"bad={self.root / 'bad'}",
            "--skeleton", f"other={self.root / 'other'}",
            "--binning", "integer", "--probes", str(self.probe_file),
            "--output", str(output), "--write-probes", str(probes_out)])
        self.assertEqual(status, 0)
        self.assertAlmostEqual(summary["methods"]["bad"]["wmae"], 76.0 / 5.0 * ROOT2)
        self.assertAlmostEqual(summary["methods"]["good"]["wmae"], 0.0)
        self.assertEqual(summary["options"]["max_distance"], 50.0)
        self.assertEqual(summary["ground_truth"]["frames"], 2)
        self.assertNotIn("bins", summary["methods"]["bad"])
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertIn("bins", report["methods"]["bad"])
        self.assertIn("delivered_metrics", report["methods"]["bad"])
        self.assertEqual(json.loads(probes_out.read_text(encoding="utf-8"))["a.tif"],
                         PROBES.tolist())

    def test_command_line_whole_range_and_errors(self) -> None:
        status, summary = self.call([
            "evaluate", "--ground-truth", str(self.root / "mask"),
            "--structure", f"bad={self.root / 'bad'}", "--max-distance", "none",
            "--bins", "2", "--probes", str(self.probe_file)])
        self.assertEqual(status, 0)
        self.assertIsNone(summary["options"]["max_distance"])
        # Two identical frames double every count: the same 76/5 steps.
        self.assertAlmostEqual(summary["methods"]["bad"]["wmae"], 76.0 / 5.0 * ROOT2)
        for arguments, message in (
                (["--structure", "nodir"], "LABEL=DIR"),
                (["--structure", f"x={self.root / 'good'}", "--max-distance", "far"],
                 "--max-distance"),
                (["--structure", f"x={self.root / 'good'}", "--weighting",
                  "inverse_frequency"], "integer"),
                (["--structure", f"x={self.root / 'good'}", "--skeleton",
                  f"x={self.root / 'other'}"], "are given as"),
                ([], "at least one")):
            with self.subTest(arguments=arguments):
                with self.assertRaises(SystemExit) as raised:
                    main(["evaluate", "--ground-truth", str(self.root / "mask")] + arguments)
                self.assertIn(message, str(raised.exception))


if __name__ == "__main__":
    unittest.main()
