import unittest

import numpy as np

from branch.bud.inference import detect_buds, predict_logits_tiled
from bud.fixtures import metadata, predictor, synthetic_frames, tiny_config


class InferenceTests(unittest.TestCase):
    def test_two_frame_detection_is_aligned_to_later_frame(self):
        result = detect_buds(synthetic_frames(), predictor=predictor(), metadata=metadata())
        self.assertEqual(result.probability.shape, (1, 16, 16))
        self.assertEqual(len(result.events), 1)
        event = result.events[0]
        self.assertEqual(event.previous_frame, 0)
        self.assertEqual(event.onset_frame, 1)
        self.assertIn("no_lookahead", event.quality_flags)
        self.assertTrue(np.all(result.event_labels[0, 6:9, 7:11] > 0))

    def test_multi_frame_sequence_produces_t_minus_one_planes(self):
        frames = synthetic_frames(frame_count=3)
        result = detect_buds(frames, predictor=predictor(), metadata=metadata(frame_count=3))
        self.assertEqual(result.probability.shape[0], 2)
        self.assertNotIn("no_lookahead", result.events[0].quality_flags)

    def test_tiled_pointwise_model_matches_direct_logits(self):
        config = tiny_config()
        model = predictor(config).model
        pair = np.random.RandomState(2).rand(1, 2, 21, 29).astype(np.float32)
        tiled = predict_logits_tiled(model, pair, config.tiling)
        direct = model(__import__("torch").from_numpy(pair)).detach().numpy()[:, 0]
        np.testing.assert_allclose(tiled, direct, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
