import unittest
from types import SimpleNamespace

import numpy as np

from branch.bud.config import EvaluationConfig
from branch.bud.metrics import (
    calibration_metrics,
    component_event_metrics,
    event_metrics,
    match_events,
    pixel_metrics,
    prepare_component_truth,
)


class MetricTests(unittest.TestCase):
    def test_pixel_metrics_are_hand_computed(self):
        probability = np.array([0.9, 0.8, 0.2, 0.1]).reshape(1, 2, 2)
        target = np.array([1, 0, 1, 0], dtype=bool).reshape(1, 2, 2)
        result = pixel_metrics(probability, target, threshold=0.5)
        self.assertEqual(result["tp_pixels"], 1)
        self.assertEqual(result["fp_pixels"], 1)
        self.assertEqual(result["fn_pixels"], 1)
        self.assertAlmostEqual(result["f1"], 0.5)

    def test_hungarian_matching_is_one_to_one(self):
        prediction_labels = np.zeros((1, 8, 8), dtype=np.uint32)
        prediction_labels[0, 2:4, 2:4] = 1
        prediction_labels[0, 2:4, 5:7] = 2
        truth_labels = np.zeros_like(prediction_labels)
        truth_labels[0, 2:4, 3:6] = 1
        predictions = [
            SimpleNamespace(event_id="p1", label_id=1, transition_index=0, confidence=0.9),
            SimpleNamespace(event_id="p2", label_id=2, transition_index=0, confidence=0.8),
        ]
        truths = [SimpleNamespace(event_id="t1", label_id=1, transition_index=0)]
        matching = match_events(predictions, prediction_labels, truths, truth_labels, EvaluationConfig())
        result = event_metrics(matching)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 1)
        self.assertEqual(result["fn"], 0)

    def test_sparse_component_matching_is_one_to_one_and_reuses_prepared_truth(self):
        prediction = np.zeros((32, 32), dtype=bool)
        prediction[3:5, 3:5] = True
        prediction[3:5, 8:10] = True
        truth = np.zeros_like(prediction)
        truth[3:5, 5:7] = True
        prepared = prepare_component_truth(truth, spatial_tolerance_px=3.0)
        result = component_event_metrics(
            prediction, truth, spatial_tolerance_px=3.0, prepared_truth=prepared
        )
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))

    def test_temporal_and_spatial_tolerances_are_explicit(self):
        pred_labels = np.zeros((2, 8, 8), dtype=np.uint32)
        truth_labels = np.zeros_like(pred_labels)
        pred_labels[1, 3, 3] = 1
        truth_labels[0, 3, 5] = 1
        prediction = [SimpleNamespace(event_id="p", label_id=1, transition_index=1, confidence=1.0)]
        truth = [SimpleNamespace(event_id="t", label_id=1, transition_index=0)]
        canonical = match_events(prediction, pred_labels, truth, truth_labels, EvaluationConfig())
        exact = match_events(prediction, pred_labels, truth, truth_labels, EvaluationConfig(profile="exact", temporal_tolerance_frames=0, spatial_tolerance_px=0))
        self.assertEqual(len(canonical.matches), 1)
        self.assertEqual(len(exact.matches), 0)

    def test_calibration_is_finite(self):
        result = calibration_metrics([0.9, 0.2], [True, False], bins=2)
        self.assertAlmostEqual(result["brier"], 0.025)
        self.assertGreaterEqual(result["expected_calibration_error"], 0)


if __name__ == "__main__":
    unittest.main()
