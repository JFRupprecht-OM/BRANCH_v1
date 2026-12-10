from __future__ import annotations

import unittest

import numpy as np
import torch

from branch.seg.inference import _tile_weights
from branch.seg.portable import historical_sigmoid_weights
from branch.seg.release import (
    SEG_FUNCTIONAL_MAXIMUM_DIFFERENCE_FRACTION,
    SEG_PRODUCTION_THRESHOLD,
    historical_asymmetric_tolerant_jaccard,
    seg_release_functional_metrics,
)


class SegHistoricalReleaseTests(unittest.TestCase):
    def test_metric_preserves_collapsed_soma_defect(self) -> None:
        probability = np.zeros((25, 25), dtype=np.float32)
        probability[12, 12] = 1.0
        skeleton_truth = np.zeros_like(probability, dtype=np.uint8)
        skeleton_truth[12, 12] = 1
        soma_truth = np.zeros_like(probability, dtype=np.uint8)
        soma_truth[12, 12] = 2
        self.assertEqual(
            historical_asymmetric_tolerant_jaccard(skeleton_truth, probability),
            1.0,
        )
        self.assertEqual(
            historical_asymmetric_tolerant_jaccard(soma_truth, probability),
            1.0,
        )

    def test_arange_stitcher_and_legacy_coefficient_bug_are_explicit(self) -> None:
        weights = historical_sigmoid_weights(
            (40, 40),
            (40, 40),
            (5.0, 7.0),
            left=False,
            right=True,
            up=True,
            down=True,
        )
        grid = torch.arange(-1, 1 + 2 / 39, 2 / 39)
        if grid[-2] == 1:
            grid = grid[:-1]
        expected = torch.sigmoid(grid * 5.0)
        torch.testing.assert_close(weights[0, 0, 0], expected, rtol=0, atol=0)
        generic = _tile_weights(
            (40, 40),
            (40, 40),
            (5.0, 7.0),
            left=False,
            right=True,
            up=True,
            down=True,
        )
        self.assertFalse(torch.equal(weights, generic))

    def test_pixel_tolerant_gate_locks_threshold_and_inclusive_ten_percent_bound(self) -> None:
        reference = np.zeros((2, 5), dtype=np.float32)
        reference.flat[:] = 1.0
        candidate = reference.copy()
        candidate.flat[0] = 0.0
        result = seg_release_functional_metrics(reference, candidate)
        self.assertEqual(result["threshold"], 0.3)
        self.assertEqual(result["maximum_difference_fraction"], 0.1)
        self.assertEqual(result["xor_pixels"], 1)
        self.assertEqual(result["union_pixels"], 10)
        self.assertEqual(result["difference_fraction"], 0.1)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["dice"], 18 / 19)
        self.assertEqual(result["iou"], 0.9)

        candidate.flat[1] = 0.0
        self.assertFalse(seg_release_functional_metrics(reference, candidate)["passed"])
        self.assertEqual(SEG_PRODUCTION_THRESHOLD, 0.3)
        self.assertEqual(SEG_FUNCTIONAL_MAXIMUM_DIFFERENCE_FRACTION, 0.1)

    def test_pixel_tolerant_gate_uses_strictly_greater_than_threshold(self) -> None:
        reference = np.array([[0.3, np.nextafter(np.float32(0.3), np.float32(1.0))]])
        result = seg_release_functional_metrics(reference, reference.copy())
        self.assertEqual(result["reference_pixels"], 1)
        self.assertEqual(result["difference_fraction"], 0.0)
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
