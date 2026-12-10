from __future__ import annotations

import unittest

import numpy as np

from branch.age.release import legacy_masked_mse


class AgeHistoricalReleaseTests(unittest.TestCase):
    def test_metric_masks_each_case_where_truth_is_positive(self) -> None:
        truth = np.array([[[0.0, 1.0], [2.0, 0.0]]], dtype=np.float64)
        prediction = np.array([[99.0, 2.0], [0.0, 99.0]], dtype=np.float32)
        self.assertEqual(legacy_masked_mse(truth, prediction), 2.5)

    def test_metric_rejects_an_unscorable_case(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one"):
            legacy_masked_mse(
                np.zeros((2, 2), dtype=np.float32),
                np.zeros((2, 2), dtype=np.float32),
            )


if __name__ == "__main__":
    unittest.main()
