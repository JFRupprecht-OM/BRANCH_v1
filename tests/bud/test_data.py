import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from branch.bud.annotations import annotation_set_from_binary_mask, write_annotations
from branch.bud.data import (
    BudDataset,
    BudSequenceRecord,
    augment_crop,
    inspect_manifest,
    infer_legacy_acquisition_group,
    legacy_training_records,
    load_manifest,
    load_splits,
    validate_splits,
    write_manifest,
)
from branch.bud.campaign import campaign_inventory, provisional_splits, validate_expected_inventory
from branch.shared.paths import DataPathError, resolve_dataset
from branch.bud.io import sha256_file
from branch.bud.config import AugmentationConfig
from bud.fixtures import metadata, synthetic_frames, tiny_config


class DataTests(unittest.TestCase):
    def _record(self, root, name="sequence", group="group-a", inverted=False):
        image = root / f"{name}.tif"
        tifffile.imwrite(str(image), synthetic_frames(), metadata={"axes": "TYX"})
        annotation_root = root / f"{name}-annotations"
        write_annotations(annotation_root, annotation_set_from_binary_mask(
            synthetic_frames()[1] > 0, metadata(name)
        ))
        return BudSequenceRecord(
            sequence_id=name, image_path=image.name, annotation_path=annotation_root.name,
            specimen_id=f"specimen-{group}", acquisition_id=f"acquisition-{group}",
            split_group=group, frame_indices=(0, 1), input_sha256=sha256_file(image),
            flags=("time_reversed",) if inverted else (),
        )

    def test_manifest_round_trip_dataset_crop_and_quarantine(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._record(root, "first")
            reversed_record = self._record(root, "inverted_second", "group-b", True)
            path = write_manifest(root / "manifest.jsonl", [first, reversed_record])
            manifest_root, records = load_manifest(path)
            inventory = inspect_manifest(manifest_root, records, verify_hashes=True)
            self.assertEqual(inventory.quarantined, ["inverted_second"])
            dataset = BudDataset(root, records, tiny_config(), training=False)
            inputs, target, valid = dataset[0]
            self.assertEqual(tuple(inputs.shape), (2, 16, 16))
            self.assertEqual(tuple(target.shape), (1, 16, 16))
            self.assertTrue(valid.any())

    def test_split_overlap_and_hash_leakage_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self._record(root, "first", "group-a")
            second = self._record(root, "second", "group-b")
            second.input_sha256 = first.input_sha256
            split_path = root / "splits.json"
            split_path.write_text(json.dumps({
                "schema_version": "branch.bud.splits/v1",
                "train": ["group-a"], "validation": ["group-b"], "test": [],
            }), encoding="utf-8")
            splits = load_splits(split_path)
            with self.assertRaises(ValueError):
                validate_splits([first, second], splits)
            split_path.write_text(json.dumps({
                "schema_version": "branch.bud.splits/v1",
                "train": ["group-a"], "validation": ["group-a"], "test": ["group-b"],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_splits(split_path)


    def test_seeded_augmentation_is_aligned_and_reproducible(self):
        config = tiny_config()
        config.augmentation = AugmentationConfig(
            flip_probability=1.0,
            rotate90_probability=0.0,
            common_gain_fraction=0.0,
            independent_gain_fraction=0.0,
            gaussian_noise_std=0.0,
            hot_pixel_probability=0.0,
            blur_sigma_max=0.0,
            motion_hard_negative_probability=0.0,
        )
        target = np.zeros((1, 16, 16), dtype=np.float32)
        target[0, 3:6, 4:8] = 1
        pair = np.concatenate((target, target), axis=0)
        valid = np.ones_like(target)
        first = augment_crop(pair, target, valid, np.random.RandomState(4), "positive", config)
        second = augment_crop(pair, target, valid, np.random.RandomState(4), "positive", config)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(first[0][1] > 0, first[1][0] > 0)

    def test_filename_grouping_co_groups_forward_and_reversed_pairs(self):
        expected = "23.11.24 221NG overnight 30s Roper_movie-2"
        self.assertEqual(
            infer_legacy_acquisition_group(expected + "_1073.tif"), expected
        )
        self.assertEqual(
            infer_legacy_acquisition_group("inverted_" + expected + "_1073.tif"), expected
        )
        with self.assertRaises(ValueError):
            infer_legacy_acquisition_group("missing-frame-suffix.tif")

    def test_packaged_provisional_inventory_and_split_match_reviewed_campaign(self):
        try:
            root = resolve_dataset("new_branch_training")
        except DataPathError as exc:
            self.skipTest(str(exc))
        records, inventory = legacy_training_records(root)
        splits = provisional_splits(records)
        report = campaign_inventory(records, splits)
        validate_expected_inventory(report)
        self.assertEqual(len(inventory.quarantined), 13)
        self.assertEqual(report["split_record_counts"], {"train": 147, "validation": 38, "test": 0})
        validation = [
            record for record in records
            if "time_reversed" not in record.flags and record.split_group in set(splits["validation"])
        ]
        positives = sum(bool(np.any(tifffile.imread(str(root / record.annotation_path)))) for record in validation)
        self.assertEqual((positives, len(validation) - positives), (34, 4))
        forward = next(record for record in records if record.sequence_id == "221_movie-1_0")
        reversed_record = next(record for record in records if record.sequence_id == "inverted_221_movie-1_0")
        self.assertEqual(forward.split_group, reversed_record.split_group)
        self.assertIn("metadata_inferred", reversed_record.flags)
        self.assertIn("time_reversed", reversed_record.flags)


if __name__ == "__main__":
    unittest.main()
