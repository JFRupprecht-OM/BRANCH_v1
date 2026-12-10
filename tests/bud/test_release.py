from __future__ import annotations

import unittest

import numpy as np

from branch.bud.config import PostprocessingConfig
from branch.bud.contracts import SequenceMetadata
from branch.bud.legacy import legacy_component_metrics
from branch.bud.postprocessing import extract_events
from branch.bud.release import (
    _event_equivalence,
    _ground_assignment,
    _raw_probability_comparison,
)


class BudHistoricalReleaseTests(unittest.TestCase):
    def test_functional_event_matching_allows_local_boundary_shift(self) -> None:
        metadata = SequenceMetadata("case", [0, 1])
        config = PostprocessingConfig(
            probability_threshold=0.5,
            min_area_px=1,
            connectivity=2,
        )
        reference = np.zeros((1, 10, 10), dtype=np.float32)
        candidate = np.zeros_like(reference)
        reference[0, 2:5, 2:5] = 0.8
        candidate[0, 2:5, 3:6] = 0.8
        reference_labels, reference_events = extract_events(reference, metadata, config)
        candidate_labels, candidate_events = extract_events(candidate, metadata, config)
        report = _event_equivalence(
            candidate_labels=candidate_labels,
            candidate_events=candidate_events,
            reference_labels=reference_labels,
            reference_events=reference_events,
        )
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (1, 0, 0))
        self.assertEqual(report["f1"], 1.0)
        self.assertAlmostEqual(report["matched"][0]["centroid_distance_px"], 1.0)
        self.assertEqual(report["matched"][0]["minimum_mask_distance_px"], 0.0)
        self.assertGreater(report["matched"][0]["iou"], 0.0)

    def test_ground_assignment_records_true_false_and_missed_components(self) -> None:
        ground = np.zeros((12, 12), dtype=bool)
        ground[1:4, 1:4] = True
        ground[8:11, 8:11] = True
        labels = np.zeros((1, 12, 12), dtype=np.uint32)
        labels[0, 1:4, 1:4] = 1
        labels[0, 5:7, 5:7] = 2
        report = _ground_assignment(ground, labels)
        self.assertEqual(report["matched_ground_labels"], [1])
        self.assertEqual(report["matched_prediction_labels"], [1])
        self.assertEqual(report["missed_ground_labels"], [2])
        self.assertEqual(report["false_positive_prediction_labels"], [2])

    def test_raw_probability_difference_is_diagnostic_not_an_exception(self) -> None:
        reference = np.array([[[0.49, 0.51]]], dtype=np.float32)
        candidate = np.array([[[0.52, 0.48]]], dtype=np.float32)
        report = _raw_probability_comparison(
            candidate,
            reference,
            rtol=1e-5,
            atol=1e-6,
        )
        self.assertFalse(report["passed_locked_float_tolerance"])
        self.assertEqual(report["threshold_crossings_reference_only"], 1)
        self.assertEqual(report["threshold_crossings_candidate_only"], 1)

    def test_raw_probability_diagnostic_records_one_ulp_stitch_overshoot(self) -> None:
        reference = np.array([[[1.0]]], dtype=np.float32)
        candidate = np.nextafter(
            reference,
            np.full_like(reference, np.inf),
        )
        report = _raw_probability_comparison(
            candidate,
            reference,
            rtol=1e-5,
            atol=1e-6,
        )
        self.assertEqual(report["candidate_above_one_count"], 1)
        self.assertEqual(
            report["candidate_maximum_overshoot"],
            float(np.finfo(np.float32).eps),
        )

    def test_ground_connectivity_reaudit_is_behaviorally_distinct(self) -> None:
        ground = np.zeros((12, 12), dtype=np.uint8)
        ground[1:5, 1:5] = 1
        ground[5:9, 5:9] = 1
        prediction = ground.astype(np.float32)
        explicit = legacy_component_metrics(
            ground,
            prediction,
            min_size=11,
            ground_connectivity=1,
        )
        shipped_default = legacy_component_metrics(
            ground,
            prediction,
            min_size=11,
            ground_connectivity=2,
        )
        self.assertEqual((explicit["tp"], explicit["fp"], explicit["fn"]), (1, 0, 1))
        self.assertEqual(
            (shipped_default["tp"], shipped_default["fp"], shipped_default["fn"]),
            (1, 0, 0),
        )

    def test_prediction_area_cutoff_is_strictly_greater_than_eleven(self) -> None:
        ground = np.zeros((8, 8), dtype=np.uint8)
        prediction = np.zeros_like(ground, dtype=np.float32)
        prediction.flat[:11] = 1.0
        report = legacy_component_metrics(ground, prediction, min_size=11)
        self.assertEqual((report["tp"], report["fp"], report["fn"]), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
