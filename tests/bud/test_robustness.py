import unittest

import numpy as np
from scipy import ndimage

from branch.bud.config import PreprocessingConfig
from branch.bud.inference import detect_buds
from branch.bud.preprocessing import preprocess_sequence
from bud.fixtures import metadata, predictor, tiny_config


class RobustnessTests(unittest.TestCase):
    def test_translation_registration_reduces_motion_difference(self):
        previous = np.zeros((32, 32), dtype=np.float32)
        previous[10:16, 12:18] = 1
        current = ndimage.shift(previous, shift=(2, -1), order=0, mode="constant")
        frames = np.stack((previous, current))
        unregistered = preprocess_sequence(frames, PreprocessingConfig(percentile_low=0, percentile_high=100))
        registered = preprocess_sequence(frames, PreprocessingConfig(
            percentile_low=0, percentile_high=100, registration="translation", registration_max_shift_px=5
        ))
        before = np.mean(np.abs(unregistered.pairs[0, 1] - unregistered.pairs[0, 0]))
        after = np.mean(np.abs(registered.pairs[0, 1] - registered.pairs[0, 0]))
        self.assertLess(after, before)

    def test_registered_motion_only_pair_emits_no_difference_model_event(self):
        previous = np.zeros((32, 32), dtype=np.uint8)
        previous[10:16, 12:18] = 255
        current = ndimage.shift(previous, shift=(1, 1), order=0, mode="constant").astype(np.uint8)
        config = tiny_config()
        config.preprocessing.registration = "translation"
        config.preprocessing.registration_max_shift_px = 5
        config.preprocessing.__post_init__()
        result = detect_buds(
            np.stack((previous, current)), predictor=predictor(config), metadata=metadata()
        )
        self.assertEqual(result.events, [])

    def test_preexisting_structure_emits_no_difference_model_event(self):
        frame = np.zeros((16, 16), dtype=np.uint8)
        frame[4:10, 7:9] = 255
        result = detect_buds(np.stack((frame, frame)), predictor=predictor(), metadata=metadata())
        self.assertEqual(result.events, [])


if __name__ == "__main__":
    unittest.main()
