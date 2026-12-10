import unittest
from unittest import mock

import torch

from branch.age.models import build_model, model_signature
from tests.age.fixtures import tiny_config


class ModelTests(unittest.TestCase):
    def test_two_head_signature(self):
        config = tiny_config()
        model = build_model(config.model)
        output = model(torch.zeros(2, 64, 16, 16))
        self.assertEqual(tuple(output["support_logits"].shape), (2, 1, 16, 16))
        self.assertEqual(tuple(output["age_logits"].shape), (2, 64, 16, 16))
        self.assertFalse(config.model.pretrained)

    def test_scalar_signature(self):
        config = tiny_config(architecture="legacy_scalar_unet")
        output = build_model(config.model)(torch.zeros(1, 64, 16, 16))
        self.assertEqual(tuple(output.shape), (1, 1, 16, 16))
        self.assertEqual(model_signature(config.model)["head_kind"], "scalar")


if __name__ == "__main__":
    unittest.main()
