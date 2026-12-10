import unittest

import numpy as np

from branch.age.metrics import (
    age_category_mae,
    age_metric_interpretations,
    compute_age_metrics,
    probabilistic_age_metrics,
    risk_coverage,
    young_structure_metrics,
    paired_group_bootstrap,
)


class MetricTests(unittest.TestCase):
    def test_executable_metric_of_record(self):
        truth = np.array([1, 1, 2], float)
        prediction = np.array([2, 1, 4], float)
        self.assertEqual(age_category_mae(truth, prediction), 1.25)
        metrics = age_metric_interpretations(truth, prediction)
        self.assertEqual(metrics["manuscript_formula_inverse_frequency_category_mae"], 1.5)
        self.assertEqual(metrics["manuscript_prose_pixel_mae"], 1.0)

    def test_no_scorable_pixels(self):
        self.assertIsNone(age_category_mae([1], [2], [False]))

    def test_exact_terminal_and_birth_metrics(self):
        truth = np.asarray([0.0, 63.0])
        prediction = np.asarray([1.0, 62.0])
        report = compute_age_metrics(
            truth,
            prediction,
            np.ones(2, dtype=bool),
            truth_capped=np.asarray([False, True]),
            prediction_capped=np.asarray([False, False]),
            truth_birth_frame=np.asarray([10.0, np.nan]),
            prediction_birth_frame=np.asarray([11.0, np.nan]),
        )
        self.assertEqual(report["exact_only"]["pixels"], 1)
        self.assertEqual(report["terminal_bin"]["recall"], 0.0)
        self.assertEqual(report["terminal_bin"]["lower_bound_violation_rate"], 1.0)
        self.assertEqual(report["birth_frame"]["mae"], 1.0)

    def test_probabilistic_calibration_and_young_detection(self):
        truth = np.asarray([[[0, 7]]], dtype=np.int64)
        valid = np.ones(truth.shape, dtype=bool)
        probability = np.zeros((1, 64, 1, 2), dtype=np.float64)
        probability[0, 0, 0, 0] = 1.0
        probability[0, 7, 0, 1] = 1.0
        support_probability = np.asarray([[[0.9, 0.8]]])
        report = probabilistic_age_metrics(
            probability,
            truth,
            valid,
            support_probability=support_probability,
            support_truth=np.ones(truth.shape, dtype=bool),
        )
        self.assertEqual(report["age_negative_log_likelihood"], 0.0)
        self.assertEqual(report["age_class_expected_calibration_error"], 0.0)
        self.assertAlmostEqual(report["support_brier_score"], 0.025)
        young = young_structure_metrics(
            probability,
            truth,
            valid,
            support_probability=support_probability,
            support_truth=np.ones(truth.shape, dtype=bool),
            evaluation_mask=np.ones(truth.shape, dtype=bool),
        )
        self.assertEqual(young["0"]["positive_pixels"], 1)
        self.assertEqual(young["7"]["positive_pixels"], 2)
        self.assertEqual(young["0"]["auprc"], 1.0)

    def test_risk_coverage_orders_high_confidence_first(self):
        curve = risk_coverage(
            np.asarray([0.1, 0.9, 0.8, 0.2]),
            np.asarray([4.0, 1.0, 2.0, 3.0]),
            np.ones(4, dtype=bool),
        )
        self.assertEqual(curve[0], {"coverage": 0.25, "mae": 1.0})
        self.assertEqual(curve[-1]["mae"], 2.5)

    def test_paired_group_bootstrap(self):
        result = paired_group_bootstrap(
            {"a": 1.0, "b": 2.0}, {"a": 2.0, "b": 3.0}, repetitions=200, seed=0
        )
        self.assertEqual(result["mean_difference"], -1.0)
        self.assertLess(result["ci95"][1], 0)


if __name__ == "__main__":
    unittest.main()
