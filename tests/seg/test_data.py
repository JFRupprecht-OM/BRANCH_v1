import tempfile
import unittest
from pathlib import Path

import numpy as np

from branch.seg.data import (
    PairedSegmentationDataset,
    ReferenceBatchSampler,
    discover_pairs,
    inspect_paired_dataset,
    preprocess_pair,
)
from branch.shared.paths import DataPathError, resolve_dataset
from branch.shared.tiff import write_tiff


class DataTests(unittest.TestCase):
    def test_preprocess_preserves_reference_normalization_and_labels(self):
        image = np.array([[0, 128], [255, 64]], dtype=np.uint8)
        mask = np.array([[0, 2], [1, 3]], dtype=np.uint8)
        treated, target = preprocess_pair(image, mask, interest_values=(2, 3))
        self.assertEqual(treated.shape, (1, 2, 2))
        self.assertAlmostEqual(float(treated.max()), 1.0)
        np.testing.assert_array_equal(target[0], np.array([[0, 1], [0, 1]], dtype=np.float32))

    def test_inventory_reports_unmatched_and_shape_mismatched_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'image').mkdir()
            (root / 'mask').mkdir()
            write_tiff(root / 'image' / 'valid.tif', np.zeros((4, 4), dtype=np.uint8))
            write_tiff(root / 'mask' / 'valid.tif', np.zeros((4, 4), dtype=np.uint8))
            write_tiff(root / 'image' / 'image_only.tif', np.zeros((4, 4), dtype=np.uint8))
            write_tiff(root / 'image' / 'mismatch.tif', np.zeros((4, 4), dtype=np.uint8))
            write_tiff(root / 'mask' / 'mismatch.tif', np.zeros((3, 4), dtype=np.uint8))
            inventory = inspect_paired_dataset(root)
            self.assertEqual(len(inventory.pairs), 1)
            self.assertEqual(inventory.image_only, ('image_only.tif',))
            self.assertEqual(len(inventory.shape_mismatches), 1)
            with self.assertRaises(ValueError):
                discover_pairs(root, strict=True)

    def test_reference_sampling_is_seeded_with_replacement_and_fresh_aligned_crops(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "image").mkdir()
            (root / "mask").mkdir()
            pattern = np.zeros((12, 12), dtype=np.uint8)
            pattern[::2, 1::2] = 255
            pattern[1::2, ::2] = 255
            write_tiff(root / "image" / "only.tif", pattern)
            write_tiff(root / "mask" / "only.tif", pattern)
            dataset = PairedSegmentationDataset(discover_pairs(root), crop_size=(6, 6))
            first = ReferenceBatchSampler(dataset, 5, np.random.RandomState(12))
            second = ReferenceBatchSampler(dataset, 5, np.random.RandomState(12))
            x1, y1, indices1 = first.next_batch(return_indices=True)
            x2, y2, indices2 = second.next_batch(return_indices=True)
            np.testing.assert_array_equal(indices1, np.zeros(5, dtype=np.int64))
            np.testing.assert_array_equal(indices1, indices2)
            np.testing.assert_array_equal(x1.numpy(), x2.numpy())
            np.testing.assert_array_equal(y1.numpy(), y2.numpy())
            np.testing.assert_array_equal(x1.numpy() > 0, y1.numpy() > 0)
            self.assertGreater(len({sample.numpy().tobytes() for sample in x1}), 1)

    def test_reference_crop_retains_bottom_right_padding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "image").mkdir()
            (root / "mask").mkdir()
            write_tiff(root / "image" / "small.tif", np.ones((3, 4), dtype=np.uint8) * 255)
            write_tiff(root / "mask" / "small.tif", np.ones((3, 4), dtype=np.uint8))
            dataset = PairedSegmentationDataset(discover_pairs(root), crop_size=(5, 6))
            image, mask = dataset.sample(0, np.random.RandomState(1))
            self.assertTrue(np.all(image.numpy()[0, :3, :4] == 1))
            self.assertTrue(np.all(mask.numpy()[0, :3, :4] == 1))
            self.assertTrue(np.all(image.numpy()[0, 3:, :] == 0))
            self.assertTrue(np.all(mask.numpy()[0, :, 4:] == 0))

    def test_packaged_membrane_dataset_has_147_valid_pairs(self):
        try:
            root = resolve_dataset('membrane_training')
        except DataPathError as exc:
            self.skipTest(str(exc))
        inventory = inspect_paired_dataset(root)
        self.assertEqual(len(inventory.pairs), 147)
        self.assertTrue(inventory.is_consistent)

    def test_packaged_skeletonization_defects_are_quarantined(self):
        try:
            root = resolve_dataset('skeletonization_training')
        except DataPathError as exc:
            self.skipTest(str(exc))
        inventory = inspect_paired_dataset(root)
        self.assertEqual(len(inventory.pairs), 105)
        self.assertEqual(len(inventory.image_only), 1)
        self.assertEqual(len(inventory.shape_mismatches), 25)
        self.assertFalse(inventory.is_consistent)


if __name__ == '__main__':
    unittest.main()
