import unittest

import numpy as np

from branch.bud.inference import detect_buds
from bud.fixtures import metadata, predictor, synthetic_frames


class ReproducibilityTests(unittest.TestCase):
    def test_repeated_cpu_inference_is_identical(self):
        frames = synthetic_frames()
        first = detect_buds(frames, predictor=predictor(), metadata=metadata())
        second = detect_buds(frames, predictor=predictor(), metadata=metadata())
        np.testing.assert_array_equal(first.probability, second.probability)
        np.testing.assert_array_equal(first.event_labels, second.event_labels)
        self.assertEqual(first.events_payload(), second.events_payload())
        self.assertEqual(first.run_manifest["config_sha256"], second.run_manifest["config_sha256"])


if __name__ == "__main__":
    unittest.main()
