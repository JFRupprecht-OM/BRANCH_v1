import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

from branch.age.data import (
    AgeCropDataset,
    infer_source_group,
    load_dataset_manifest,
    preflight_age_dataset,
    validate_splits,
    write_dataset_manifest,
)
from tests.age.fixtures import tiny_config, write_tiny_dataset


class DataTests(unittest.TestCase):
    def test_preflight_grouped_splits_and_manifest_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            records, splits, summary = preflight_age_dataset(
                root, hash_files=True, content_hashes=True
            )
            self.assertEqual(len(records), 7)
            self.assertEqual(
                {name: len(groups) for name, groups in splits.items()},
                {"train": 4, "validation": 1, "test": 2},
            )
            self.assertTrue(summary["is_valid_for_provisional_training"])
            self.assertFalse(summary["is_valid_for_canonical_training"])
            self.assertFalse(summary["source_independence_verified"])
            self.assertTrue(summary["cross_group_target_duplicates"])
            self.assertFalse(summary["errors"])
            manifest = Path(directory) / "dataset_manifest.json"
            write_dataset_manifest(manifest, records, splits, summary)
            loaded_records, loaded_splits, payload = load_dataset_manifest(manifest)
            self.assertEqual(len(loaded_records), len(records))
            self.assertEqual(loaded_splits, {key: tuple(value) for key, value in splits.items()})
            self.assertEqual(payload["support_ring_radius_px"], 2)

    def test_split_statistics_keep_locked_test_out_of_training_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            _, _, summary = preflight_age_dataset(root)
            split = summary["split_statistics"]
            self.assertEqual(split["train"]["record_count"], 4)
            self.assertEqual(split["validation"]["record_count"], 1)
            self.assertEqual(split["test"]["record_count"], 2)
            train_pixels = split["train"]["ring"]["pixels"]
            self.assertLess(train_pixels, summary["ring"]["pixels"])
            self.assertEqual(sum(split["train"]["target_bin_counts_0_to_64"]), train_pixels)

    def test_duplicate_image_content_across_groups_blocks_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            images = sorted((root / "train" / "image").glob("*.tif"))
            shutil.copyfile(images[0], images[1])
            _, _, summary = preflight_age_dataset(root, content_hashes=True)
            self.assertFalse(summary["is_valid_for_provisional_training"])
            self.assertTrue(any("Duplicate image content" in item for item in summary["errors"]))

    def test_hash_leakage_is_rejected_by_split_validator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            records, splits, _ = preflight_age_dataset(root, hash_files=True)
            train_record = next(record for record in records if record.split_group in splits["train"])
            test_record = next(record for record in records if record.split_group in splits["test"])
            test_record.image_sha256 = train_record.image_sha256
            with self.assertRaisesRegex(ValueError, "leaks"):
                validate_splits(records, splits)

    def test_dataset_sampling_is_deterministic_and_marks_unknown_ring(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            records, splits, _ = preflight_age_dataset(root)
            dataset = AgeCropDataset(
                root, records, splits["train"], tiny_config(seed=13), training=True,
                samples_per_epoch=4,
            )
            first = dataset[2]
            repeated = dataset[2]
            np.testing.assert_array_equal(first["input"].numpy(), repeated["input"].numpy())
            np.testing.assert_array_equal(
                first["crop_origin_rc"].numpy(), repeated["crop_origin_rc"].numpy()
            )
            self.assertFalse(np.any(
                first["support_supervision"].numpy() & first["unknown_mask"].numpy()
            ))
            self.assertEqual(first["input"].shape, (64, 16, 16))

    def test_dataset_opens_all_input_tiffs_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            records, splits, _ = preflight_age_dataset(root)
            with mock.patch(
                "branch.age.data.tifffile.memmap", wraps=tifffile.memmap
            ) as memmap:
                dataset = AgeCropDataset(
                    root,
                    records,
                    splits["validation"],
                    tiny_config(),
                    training=False,
                    exhaustive_validation=True,
                )
                dataset[0]
            self.assertGreaterEqual(memmap.call_count, 3)
            self.assertTrue(
                all(call.kwargs.get("mode") == "r" for call in memmap.call_args_list)
            )

    def test_exhaustive_validation_tiles_cover_each_source_pixel_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            records, splits, _ = preflight_age_dataset(root)
            validation_group = splits["validation"][0]
            record = next(item for item in records if item.split_group == validation_group)
            image = np.full((64, 20, 18), 255, dtype=np.uint8)
            target = np.full((1, 20, 18), 1.0 / 64.0, dtype=np.float32)
            tifffile.imwrite(
                str(root / record.image_path), image, metadata={"axes": "QYX"},
                photometric="minisblack",
            )
            tifffile.imwrite(
                str(root / record.target_path), target, metadata={"axes": "QYX"},
                photometric="minisblack",
            )
            record.raw_max = 255.0
            dataset = AgeCropDataset(
                root,
                [record],
                [validation_group],
                tiny_config(),
                training=False,
                exhaustive_validation=True,
            )
            self.assertEqual(len(dataset), 4)
            origins = {
                tuple(int(value) for value in dataset[index]["crop_origin_rc"])
                for index in range(len(dataset))
            }
            self.assertEqual(origins, {(0, 0), (0, 16), (16, 0), (16, 16)})
            valid_pixels = sum(
                int(dataset[index]["age_validity"].sum())
                for index in range(len(dataset))
            )
            self.assertEqual(valid_pixels, 20 * 18)
            with self.assertRaisesRegex(ValueError, "samples_per_epoch"):
                AgeCropDataset(
                    root,
                    [record],
                    [validation_group],
                    tiny_config(),
                    training=False,
                    exhaustive_validation=True,
                    samples_per_epoch=1,
                )

    def test_off_grid_target_is_reported_not_silently_rounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            target = sorted((root / "train" / "mask").glob("*.tif"))[0]
            tifffile.imwrite(
                str(target), np.full((1, 16, 16), 0.1, dtype=np.float32),
                metadata={"axes": "QYX"},
            )
            _, _, summary = preflight_age_dataset(root)
            self.assertTrue(any("1/64" in item for item in summary["errors"]))

    def test_source_group_removes_only_branch_identity_suffix(self):
        name = "7_history_branch_id_12_64.tif"
        self.assertEqual(infer_source_group(name), "7_history")
        with self.assertRaises(ValueError):
            infer_source_group("unstructured.tif")


if __name__ == "__main__":
    unittest.main()
