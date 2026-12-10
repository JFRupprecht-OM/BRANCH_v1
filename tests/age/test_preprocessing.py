import unittest

import numpy as np

from branch.age.preprocessing import legacy_window_max


class PreprocessingTests(unittest.TestCase):
    def test_exact_two_step_float32_order(self):
        raw = np.arange(64 * 4 * 4, dtype=np.float64).reshape(64, 4, 4)
        expected = raw.astype(np.float32)
        expected = expected / 255.0
        expected = expected / (np.max(expected) + 1e-10)
        actual = legacy_window_max(raw)
        np.testing.assert_array_equal(actual, expected.astype(np.float32))

    def test_zero_window_stays_zero(self):
        actual = legacy_window_max(np.zeros((64, 3, 3), np.uint8))
        self.assertTrue(np.all(actual == 0))

    def test_nonfinite_rejected(self):
        values = np.zeros((64, 2, 2), np.float32)
        values[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            legacy_window_max(values)


if __name__ == "__main__":
    unittest.main()
