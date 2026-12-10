import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import tifffile

from branch.age.inference import estimate_age_window
from branch.age.io import load_age_result, load_tiff_sequence, write_age_result
from tests.age.fixtures import constant_predictor, metadata


class IOTests(unittest.TestCase):
    def _result(self):
        return estimate_age_window(
            np.zeros((64, 6, 7), dtype=np.uint8),
            predictor=constant_predictor(age_class=4),
            metadata=metadata(),
        )

    def test_qyx_requires_explicit_temporal_assertion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "movie.tif"
            tifffile.imwrite(
                str(path), np.zeros((64, 5, 6), dtype=np.uint8), metadata={"axes": "QYX"}
            )
            with self.assertRaisesRegex(ValueError, "pass axes='TYX'"):
                load_tiff_sequence(path)
            values, sequence = load_tiff_sequence(path, axes="TYX")
            self.assertEqual(values.shape, (64, 5, 6))
            self.assertEqual(sequence.storage_axes, "QYX")
            self.assertFalse(sequence.axis_assertion_verified)
            self.assertFalse(sequence.sampling_verified)
            self.assertTrue(sequence.provenance["bare_tiff_sampling"])
            del values

    def test_explicit_verified_indices_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "movie.tif"
            tifffile.imwrite(
                str(path), np.zeros((64, 4, 4), dtype=np.uint8), metadata={"axes": "ZYX"}
            )
            values, sequence = load_tiff_sequence(
                path,
                axes="TYX",
                axis_assertion_verified=True,
                frame_indices=np.arange(10, 74),
                sampling_verified=True,
                registration_state="registered",
            )
            self.assertTrue(sequence.axis_assertion_verified)
            self.assertTrue(sequence.sampling_verified)
            self.assertFalse(sequence.provenance["bare_tiff_sampling"])
            self.assertEqual(sequence.frame_indices[[0, -1]].tolist(), [10, 73])
            del values

    def test_atomic_result_round_trip_and_overwrite_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            original = self._result()
            write_age_result(output, original)
            loaded = load_age_result(output)
            np.testing.assert_allclose(loaded.age_frames, original.age_frames)
            np.testing.assert_array_equal(loaded.validity_mask, original.validity_mask)
            self.assertEqual(loaded.warnings, original.warnings)
            with self.assertRaisesRegex(ValueError, "will not be overwritten"):
                write_age_result(output, original)
            write_age_result(output, original, overwrite=True)
            self.assertTrue((output / "run_manifest.json").is_file())

    def test_output_hash_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            write_age_result(output, self._result())
            tifffile.imwrite(
                str(output / "age_frames.tif"),
                np.zeros((1, 6, 7), dtype=np.float32),
                metadata={"axes": "TYX"},
            )
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_age_result(output)

    def test_manifest_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            write_age_result(output, self._result())
            manifest_path = output / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["outputs"]["forward.values"]["path"] = "../outside.tif"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes"):
                load_age_result(output)

    def test_failed_staging_is_removed_without_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            output = parent / "failed"
            with mock.patch("branch.age.io._write_field", side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    write_age_result(output, self._result())
            self.assertFalse(output.exists())
            self.assertEqual(list(parent.glob(".failed.staging-*")), [])


if __name__ == "__main__":
    unittest.main()
