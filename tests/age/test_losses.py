import unittest

import torch

from branch.age.losses import legacy_masked_mse, legacy_weighted_masked_mse, support_aware_age_loss


class LossTests(unittest.TestCase):
    def test_empty_legacy_unweighted_is_nan(self):
        prediction = torch.zeros(1, 1, 2, 2, requires_grad=True)
        target = torch.zeros_like(prediction)
        self.assertTrue(torch.isnan(legacy_masked_mse(prediction, target)))

    def test_empty_legacy_weighted_is_differentiable_zero(self):
        prediction = torch.ones(1, 1, 2, 2, requires_grad=True)
        target = torch.zeros_like(prediction)
        loss = legacy_weighted_masked_mse(prediction, target)
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.all(prediction.grad == 0))

    def test_support_aware_empty_age_is_finite(self):
        support = torch.zeros(1, 1, 2, 2, requires_grad=True)
        age = torch.zeros(1, 64, 2, 2, requires_grad=True)
        zeros = torch.zeros(1, 2, 2)
        loss = support_aware_age_loss(
            support, age, zeros, torch.ones_like(zeros, dtype=torch.bool),
            zeros.long(), torch.zeros_like(zeros, dtype=torch.bool),
            torch.zeros_like(zeros, dtype=torch.bool),
        )["total"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()


if __name__ == "__main__":
    unittest.main()
