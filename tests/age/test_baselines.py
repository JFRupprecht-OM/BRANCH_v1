import unittest

import numpy as np

from branch.age.baselines import (
    evaluate_training_marginal_baseline,
    fixed_pixel_propagation,
    translation_assisted_propagation,
    unavailable_baseline,
)


class BaselineTests(unittest.TestCase):
    def test_fixed_pixel_birth_disappearance_and_reappearance(self):
        masks = np.zeros((5, 2, 3), dtype=bool)
        masks[0:3, 0, 0] = True
        masks[2, 1, 1] = True
        masks[4, 0, 0] = True
        result = fixed_pixel_propagation(masks)
        self.assertEqual(result.age_frames[:, 0, 0].tolist(), [0, 1, 2, 0, 0])
        self.assertTrue(result.left_censored_mask[0:3, 0, 0].all())
        self.assertFalse(result.left_censored_mask[4, 0, 0])
        self.assertEqual(result.age_frames[2, 1, 1], 0)
        self.assertFalse(result.left_censored_mask[2, 1, 1])

    def test_first_frame_censoring_is_not_terminal_capping(self):
        masks = np.ones((65, 1, 1), dtype=bool)
        result = fixed_pixel_propagation(masks)
        self.assertTrue(result.left_censored_mask[:, 0, 0].all())
        self.assertFalse(result.capped_mask[0, 0, 0])
        self.assertTrue(result.capped_mask[-1, 0, 0])
        self.assertEqual(result.age_frames[-1, 0, 0], 63)

    def test_translation_assisted_continuity(self):
        masks = np.zeros((3, 3, 4), dtype=bool)
        masks[0, 1, 0] = True
        masks[1, 1, 1] = True
        masks[2, 1, 2] = True
        result = translation_assisted_propagation(
            masks, np.asarray([[0, 1], [0, 1]], dtype=float)
        )
        self.assertEqual(result.age_frames[2, 1, 2], 2)
        self.assertTrue(result.left_censored_mask[2, 1, 2])

    def test_training_marginal_uses_supplied_counts(self):
        report = evaluate_training_marginal_baseline(
            [1, 1, 8],
            np.asarray([0.0, 2.0, 3.0]),
            np.ones(3, dtype=bool),
        )
        self.assertEqual(report["constant_age"], 2.0)
        self.assertTrue(report["training_only"])
        self.assertAlmostEqual(report["metrics"]["mae"], 1.0)

    def test_unavailable_is_structured(self):
        report = unavailable_baseline("missing masks", ["aligned mask"])
        self.assertEqual(report["status"], "unavailable")
        self.assertIsNone(report["metrics"])


if __name__ == "__main__":
    unittest.main()
