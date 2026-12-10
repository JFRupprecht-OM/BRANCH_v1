import unittest

from bud.fixtures import tiny_config

import torch

from branch.bud.models import build_model, model_signature


class ModelTests(unittest.TestCase):
    def test_tiny_unet_returns_logits_and_backpropagates(self):
        config = tiny_config()
        model = build_model(config.model)
        inputs = torch.randn(2, 2, 16, 20, requires_grad=True)
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (2, 1, 16, 20))
        logits.mean().backward()
        self.assertIsNotNone(inputs.grad)
        self.assertTrue(model_signature(config.model)["returns_logits"])

    def test_model_rejects_wrong_channel_count(self):
        model = build_model(tiny_config().model)
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, 16, 16))


if __name__ == "__main__":
    unittest.main()
