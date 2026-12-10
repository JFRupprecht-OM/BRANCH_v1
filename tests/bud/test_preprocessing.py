import unittest

import numpy as np

from branch.bud.config import PreprocessingConfig
from branch.bud.preprocessing import normalize_pair, preprocess_sequence


class PreprocessingTests(unittest.TestCase):
    def test_pooled_normalization_shares_scale_across_frames(self):
        pair = np.zeros((2, 10, 10), dtype=np.float32)
        pair[1] = 10
        normalized, record = normalize_pair(pair, PreprocessingConfig(percentile_low=0, percentile_high=100))
        self.assertEqual(float(normalized[0].max()), 0.0)
        self.assertEqual(float(normalized[1].min()), 1.0)
        self.assertFalse(record["constant"])

    def test_constant_pair_is_zero_not_nan(self):
        normalized, record = normalize_pair(np.ones((2, 4, 4)), PreprocessingConfig())
        self.assertFalse(np.isnan(normalized).any())
        self.assertFalse(normalized.any())
        self.assertTrue(record["constant"])

    def test_sequence_pair_order_is_forward_and_overlapping(self):
        frames = np.stack([np.full((4, 4), value, dtype=np.uint8) for value in (0, 10, 20)])
        prepared = preprocess_sequence(frames, PreprocessingConfig(normalization="none"))
        np.testing.assert_array_equal(prepared.pairs[0, 0], frames[0])
        np.testing.assert_array_equal(prepared.pairs[0, 1], frames[1])
        np.testing.assert_array_equal(prepared.pairs[1, 0], frames[1])
        np.testing.assert_array_equal(prepared.pairs[1, 1], frames[2])


if __name__ == "__main__":
    unittest.main()
