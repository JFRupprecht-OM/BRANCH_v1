import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from branch.age.evaluation import (
    evaluate_age_result,
    evaluate_packaged_legacy_predictions,
    evaluate_sparse_result,
    write_evaluation,
)
from branch.age.inference import estimate_age_window
from tests.age.fixtures import constant_predictor, metadata


class EvaluationTests(unittest.TestCase):
    def _result(self):
        return estimate_age_window(
            np.zeros((64, 4, 4), dtype=np.uint8),
            predictor=constant_predictor(age_class=3),
            metadata=metadata(),
        )

    def test_canonical_and_probabilistic_metrics(self):
        result = self._result()
        truth = np.full(result.age_frames.shape, 3.0, dtype=np.float32)
        valid = np.ones(truth.shape, dtype=bool)
        probabilities = np.zeros((1, 64, 4, 4), dtype=np.float32)
        probabilities[:, 3] = 1.0
        support_probability = np.full(truth.shape, 0.9, dtype=np.float32)
        report = evaluate_age_result(
            result,
            truth,
            valid,
            dense_support_truth=np.ones(truth.shape, dtype=bool),
            age_probabilities=probabilities,
            support_probability=support_probability,
        )
        self.assertAlmostEqual(report["metrics"]["mae"], 0.0, places=5)
        self.assertAlmostEqual(
            report["probabilistic_metrics"]["age_negative_log_likelihood"], 0.0
        )
        self.assertAlmostEqual(report["support_metrics"]["dice"], 1.0)
        self.assertEqual(
            report["young_structure_thresholds_0_to_7"]["3"]["positive_pixels"], 16
        )
        self.assertTrue(report["checkpoint_status"]["provisional"])

    def test_sparse_one_based_alignment_and_zero_unknown(self):
        result = self._result()
        sparse = np.zeros((64, 4, 4), dtype=np.uint8)
        sparse[63, 1:3, 1:3] = 4
        report = evaluate_sparse_result(result, sparse)
        self.assertEqual(report["profile"], "real_sparse_one_based_v1")
        self.assertEqual(report["metrics"]["scorable_pixels"], 4)
        self.assertAlmostEqual(report["metrics"]["mae"], 0.0, places=5)
        self.assertIn("sparse zero is unknown", report["limitations"])

    def test_sparse_alignment_rejects_missing_source_frame(self):
        result = self._result()
        with self.assertRaisesRegex(ValueError, "lacks result source frame"):
            evaluate_sparse_result(
                result,
                np.zeros((64, 4, 4), dtype=np.uint8),
                sparse_source_frame_indices=np.arange(100, 164),
            )

    def test_checkpoint_free_packaged_legacy_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie_root = root / "acquisition"
            truth_root = movie_root / "flow_track_opened_skel"
            prediction_root = movie_root / "ij_sift"
            truth_root.mkdir(parents=True)
            prediction_root.mkdir(parents=True)
            movie = np.zeros((65, 2, 2), dtype=np.uint8)
            truth = np.zeros((65, 2, 2), dtype=np.uint8)
            truth[63, 0, 0] = 1
            truth[64, 1, 1] = 2
            prediction = np.zeros((2, 2, 2), dtype=np.float32)
            prediction[0, 0, 0] = 1 / 64
            prediction[1, 1, 1] = 2 / 64
            tifffile.imwrite(
                str(movie_root / "movie_dt60s_ij_sift.tif"), movie, metadata={"axes": "ZYX"}
            )
            tifffile.imwrite(str(truth_root / "sparse_age.tif"), truth, metadata={"axes": "ZYX"})
            tifffile.imwrite(
                str(prediction_root / "age_64_forward.tif"), prediction, metadata={"axes": "ZYX"}
            )
            with self.assertRaisesRegex(ValueError, "explicit ZYX"):
                evaluate_packaged_legacy_predictions(root, require_axes_override=False)
            report = evaluate_packaged_legacy_predictions(root)
            self.assertFalse(report["checkpoint_required"])
            self.assertEqual(report["movie_count"], 1)
            self.assertEqual(report["scorable_pixels"], 2)
            self.assertAlmostEqual(report["native_legacy"]["age_category_mae"], 0.0)
            self.assertEqual(report["per_movie"][0]["prediction_to_source_offset"], 63)
            self.assertEqual(report["propagation_baseline"]["status"], "unavailable")
            path = write_evaluation(root / "report.json", report)
            self.assertTrue(path.is_file())

    def test_result_truth_shape_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "identical"):
            evaluate_age_result(
                self._result(), np.zeros((1, 3, 3)), np.ones((1, 3, 3), dtype=bool)
            )


if __name__ == "__main__":
    unittest.main()
