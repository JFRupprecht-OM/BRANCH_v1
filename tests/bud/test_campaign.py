import unittest

from branch.bud.campaign import select_checkpoint, threshold_rank


class CampaignTests(unittest.TestCase):
    def test_threshold_tie_breaking_prefers_proximity_then_lower_threshold(self):
        base = {"event_f1": 0.8, "event_recall": 0.7, "event_fp": 2}
        self.assertGreater(
            threshold_rank({**base, "threshold": 0.45}),
            threshold_rank({**base, "threshold": 0.40}),
        )
        self.assertGreater(
            threshold_rank({**base, "threshold": 0.45}),
            threshold_rank({**base, "threshold": 0.55}),
        )

    def test_cross_seed_checkpoint_selection_uses_training_comparator(self):
        candidates = [
            {"run_id": "a", "epoch": 4, "event_f1": 0.7, "event_recall": 0.6, "event_fp": 2, "loss": 0.3},
            {"run_id": "b", "epoch": 3, "event_f1": 0.7, "event_recall": 0.6, "event_fp": 2, "loss": 0.3},
        ]
        self.assertEqual(select_checkpoint(candidates)["run_id"], "b")


if __name__ == "__main__":
    unittest.main()
