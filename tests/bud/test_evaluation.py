import unittest

import numpy as np

from branch.bud.annotations import AnnotationSet
from branch.bud.config import EvaluationConfig, PostprocessingConfig
from branch.bud.contracts import AnnotationEvent
from branch.bud.evaluation import evaluate_supplied_probability
from bud.fixtures import metadata


class EvaluationTests(unittest.TestCase):
    def test_uncertain_prediction_is_excluded_not_false_positive(self):
        labels = np.zeros((1, 8, 8), dtype=np.uint32)
        labels[0, 2:4, 2:4] = 1
        labels[0, 5:7, 5:7] = 2
        events = [
            AnnotationEvent("confirmed", 1, 0, 0, 1, "confirmed"),
            AnnotationEvent("uncertain", 2, 0, 0, 1, "uncertain"),
        ]
        annotations = AnnotationSet(metadata(), labels, events, reviewed_transitions=(0,))
        probability = np.zeros(labels.shape, dtype=np.float32)
        probability[labels > 0] = 0.9
        result = evaluate_supplied_probability(
            probability,
            annotations,
            PostprocessingConfig(probability_threshold=0.5),
            EvaluationConfig(uncertainty_overlap_fraction=0.25),
        )
        self.assertEqual(result.metrics["event"]["tp"], 1)
        self.assertEqual(result.metrics["event"]["fp"], 0)
        self.assertEqual(result.exclusions["prediction_count"], 1)

    def test_supplied_probability_needs_no_checkpoint(self):
        labels = np.zeros((1, 8, 8), dtype=np.uint32)
        labels[0, 3:5, 3:5] = 1
        annotations = AnnotationSet(
            metadata(), labels, [AnnotationEvent("truth", 1, 0, 0, 1)], reviewed_transitions=(0,)
        )
        probability = (labels > 0).astype(np.float32)
        result = evaluate_supplied_probability(
            probability, annotations, PostprocessingConfig(probability_threshold=0.5)
        )
        self.assertEqual(result.metrics["event"]["f1"], 1.0)
        self.assertIn("t1_s5", result.metrics["tolerance_grid"])


if __name__ == "__main__":
    unittest.main()
