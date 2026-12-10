import unittest

import numpy as np

from branch.age.targets import (
    AMBIGUITY_RING_R2_FOOTPRINT,
    ambiguity_ring_r2,
    confirmed_legacy_target,
    legacy_index_from_target,
    provisional_legacy_target,
    sparse_one_based_to_canonical,
    target_from_birth_map,
)


class TargetTests(unittest.TestCase):
    def test_exact_footprint_and_partition(self):
        expected = np.array(
            [[0,0,1,0,0],[0,1,1,1,0],[1,1,1,1,1],[0,1,1,1,0],[0,0,1,0,0]],
            dtype=bool,
        )
        np.testing.assert_array_equal(AMBIGUITY_RING_R2_FOOTPRINT, expected)
        index = np.zeros((9, 9), np.int16)
        index[4, 4] = 1
        masks = ambiguity_ring_r2(index)
        self.assertEqual(int(masks["unknown_ring"].sum()), int(expected.sum() - 1))
        total = masks["observed_support"].astype(int) + masks["unknown_ring"] + masks["known_background"]
        np.testing.assert_array_equal(total, np.ones_like(index))

    def test_provisional_ring_does_not_create_newborn_positive(self):
        target = np.zeros((1, 9, 9), np.float32)
        target[0, 4, 4] = 1 / 64
        adapted = provisional_legacy_target(target)
        self.assertEqual(int(adapted.support_target.sum()), 1)
        self.assertGreater(int(adapted.unknown_mask.sum()), 0)
        self.assertFalse(np.any(adapted.support_target & adapted.unknown_mask))

    def test_zero_based_requires_independent_support(self):
        with self.assertRaisesRegex(ValueError, "independent support"):
            confirmed_legacy_target(np.zeros((1, 4, 4)), target_base="zero_based")
        support = np.zeros((4, 4), bool)
        support[1, 1] = True
        adapted = confirmed_legacy_target(
            np.zeros((1, 4, 4)), target_base="zero_based", independent_support=support
        )
        self.assertTrue(adapted.support_target[1, 1])
        self.assertEqual(adapted.age_class[1, 1], 0)

    def test_sparse_zero_is_unknown(self):
        converted = sparse_one_based_to_canonical(np.array([[0, 1, 64, 90]], np.uint8))
        np.testing.assert_array_equal(converted["validity_mask"], [[False, True, True, True]])
        np.testing.assert_array_equal(converted["age_frames"], [[0, 0, 63, 63]])

    def test_birth_map_handles_newborn_and_censoring(self):
        support = np.ones((2, 2), bool)
        births = np.array([[10, 0], [np.nan, 9]], float)
        target = target_from_birth_map(support, births, 70)
        self.assertEqual(target.age_class[0, 0], 60)
        self.assertTrue(target.censored_mask[0, 1])
        self.assertFalse(target.age_validity[1, 0])
        self.assertEqual(target.age_class[1, 1], 61)

    def test_off_grid_rejected(self):
        with self.assertRaisesRegex(ValueError, "1/64"):
            legacy_index_from_target(np.full((1, 2, 2), 0.1))


if __name__ == "__main__":
    unittest.main()
