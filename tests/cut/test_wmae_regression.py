"""The WMAE port against the packaged artifacts of the ``skeleton_loop`` dataset.

The regression oracle is the packaged
``topology_metrics_open_cycles/metrics.json`` with its ``probe_points.json``,
written by the delivered evaluation code in 2024. With the delivered scheme
(no cutoff) the port must reproduce every field of it exactly. With the
defaults (pairs up to 50 px) it must give the published values, 4 for
Branch.Cut and 11 for TREES.

The other expected values below are those of the reproduction run of
2026-12-10, in which the delivered code itself, unmodified, was run on the
same folders and its pair distances were re-weighted.

Needs the dataset (about 30 s); skips when it is not provisioned.
"""

import json
import unittest

import numpy as np

from branch.cut.metrics import (
    WmaeOptions,
    delivered_metrics,
    pooled_prediction_distances,
    probe_ground_truth,
    weighted_mean_absolute_error,
)
from branch.shared.paths import DataPathError, resolve_dataset
from branch.shared.tiff import read_tiff

METHODS = {"neuron_structure_age": "structure", "trees": "skeleton"}

#: Probes rejected, of 19,000, and pairs kept, of 9,490,500.
REJECTED = {"neuron_structure_age": 216, "trees": 986}
KEPT_PAIRS = {"neuron_structure_age": 8846453, "trees": 8133023}

#: (cutoff in px) -> (Branch.Cut, TREES), delivered weighting, 3 decimals.
DELIVERED_WEIGHTING = {25: (2.951, 6.553), 50: (3.981, 11.438), 100: (5.225, 17.550),
                       200: (6.492, 23.446)}
PAIRS_UP_TO_50 = {"neuron_structure_age": 341028, "trees": 314474}
INTEGER_EQUAL_AT_50 = (3.974, 11.445)
INTEGER_INVERSE_AT_50 = (3.736, 10.485)


class PackagedWmaeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            root = resolve_dataset("skeleton_loop", required=(
                "mask", "neuron_structure_age", "trees",
                "topology_metrics_open_cycles/metrics.json",
                "topology_metrics_open_cycles/probe_points.json"))
        except DataPathError as exc:
            raise unittest.SkipTest(f"skeleton_loop is not provisioned: {exc}")
        from branch.cut.evaluation import frame_names

        folder = root / "topology_metrics_open_cycles"
        cls.packaged = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        cls.packaged_probes = json.loads((folder / "probe_points.json").read_text(
            encoding="utf-8"))
        cls.names = frame_names(root / "mask")
        masks = [read_tiff(root / "mask" / name) for name in cls.names]
        cls.options = WmaeOptions(max_distance=None)
        cls.frames = probe_ground_truth(cls.names, masks, cls.options)
        cls.gt = np.concatenate([frame.distances for frame in cls.frames])
        cls.pred, cls.rejected = {}, {}
        for method, kind in METHODS.items():
            stacks = [read_tiff(root / method / name) for name in cls.names]
            cls.pred[method], cls.rejected[method] = pooled_prediction_distances(
                cls.frames, stacks, kind, cls.options)

    def test_nineteen_frames_and_a_thousand_probes_each(self) -> None:
        self.assertEqual(len(self.names), 19)
        self.assertEqual(self.gt.shape[0], 19 * 499500)

    def test_probe_points_are_the_packaged_ones(self) -> None:
        self.assertEqual(sorted(self.packaged_probes), self.names)
        for frame in self.frames:
            with self.subTest(frame=frame.name):
                np.testing.assert_array_equal(frame.coordinates,
                                              np.array(self.packaged_probes[frame.name]))

    def test_every_packaged_field_is_reproduced_exactly(self) -> None:
        self.assertEqual(sorted(self.packaged), sorted(METHODS))
        for method in METHODS:
            ours = delivered_metrics(self.gt, self.pred[method], self.rejected[method])
            theirs = self.packaged[method]
            self.assertEqual(sorted(ours), sorted(theirs))
            for key, value in theirs.items():
                with self.subTest(method=method, field=key):
                    a = np.asarray(ours[key], dtype=float)
                    b = np.asarray(value, dtype=float)
                    self.assertEqual(a.shape, b.shape)
                    self.assertTrue(np.array_equal(a, b, equal_nan=True),
                                    f"largest difference {np.nanmax(np.abs(a - b))}")

    def test_rejected_probes_and_kept_pairs(self) -> None:
        for method in METHODS:
            with self.subTest(method=method):
                self.assertEqual(int(self.rejected[method].sum()), REJECTED[method])
                result = weighted_mean_absolute_error(self.gt, self.pred[method], self.options)
                self.assertEqual(result["kept_pairs"], KEPT_PAIRS[method])

    def test_whole_range_values(self) -> None:
        """50.70 and 72.00: the packaged totals, which the manuscript does not cite."""
        cut = weighted_mean_absolute_error(self.gt, self.pred["neuron_structure_age"],
                                           self.options)
        trees = weighted_mean_absolute_error(self.gt, self.pred["trees"], self.options)
        self.assertEqual(cut["wmae"],
                         self.packaged["neuron_structure_age"]["total_weighted_mean_error"])
        self.assertEqual(trees["wmae"], self.packaged["trees"]["total_weighted_mean_error"])
        self.assertEqual((round(cut["wmae"], 2), round(trees["wmae"], 2)), (50.70, 72.00))

    def test_defaults_give_the_published_four_and_eleven(self) -> None:
        cut = weighted_mean_absolute_error(self.gt, self.pred["neuron_structure_age"])
        trees = weighted_mean_absolute_error(self.gt, self.pred["trees"])
        self.assertEqual((round(cut["wmae"], 2), round(trees["wmae"], 2)), (3.98, 11.44))
        self.assertEqual((round(cut["wmae"]), round(trees["wmae"])), (4, 11))
        self.assertEqual(cut["scored_pairs"], PAIRS_UP_TO_50["neuron_structure_age"])
        self.assertEqual(trees["scored_pairs"], PAIRS_UP_TO_50["trees"])

    def test_other_cutoffs(self) -> None:
        for cutoff, expected in DELIVERED_WEIGHTING.items():
            with self.subTest(cutoff=cutoff):
                options = WmaeOptions(max_distance=float(cutoff))
                values = tuple(round(weighted_mean_absolute_error(
                    self.gt, self.pred[method], options)["wmae"], 3) for method in METHODS)
                self.assertEqual(values, expected)

    def test_integer_distances_at_fifty_pixels(self) -> None:
        equal = WmaeOptions(binning="integer")
        inverse = WmaeOptions(binning="integer", weighting="inverse_frequency")
        for options, expected in ((equal, INTEGER_EQUAL_AT_50), (inverse, INTEGER_INVERSE_AT_50)):
            with self.subTest(weighting=options.weighting):
                values = tuple(round(weighted_mean_absolute_error(
                    self.gt, self.pred[method], options)["wmae"], 3) for method in METHODS)
                self.assertEqual(values, expected)

    def test_packaged_probe_points_can_be_given_back(self) -> None:
        """Probes read from the packaged file give the same ground-truth distances."""
        from branch.cut.evaluation import read_probe_points
        from branch.shared.paths import resolve_dataset as resolve

        root = resolve("skeleton_loop")
        probes = read_probe_points(root / "topology_metrics_open_cycles" / "probe_points.json")
        masks = [read_tiff(root / "mask" / name) for name in self.names[:2]]
        frames = probe_ground_truth(self.names[:2], masks, self.options, probe_points=probes)
        for given, drawn in zip(frames, self.frames[:2]):
            np.testing.assert_array_equal(given.distances, drawn.distances)


if __name__ == "__main__":
    unittest.main()
