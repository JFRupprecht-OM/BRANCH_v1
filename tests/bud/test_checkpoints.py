import tempfile
import unittest
from pathlib import Path

from bud.fixtures import tiny_config

import torch

from branch.bud.checkpoints import load_bud_checkpoint, save_bud_checkpoint
from branch.bud.models import build_model
from branch.shared.paths import DataPathError


class CheckpointTests(unittest.TestCase):
    def test_bud_checkpoint_round_trip(self):
        config = tiny_config()
        model = build_model(config.model)
        with tempfile.TemporaryDirectory() as temporary:
            path = save_bud_checkpoint(model, Path(temporary) / "model.pth", config, epoch=2, metrics={"event_f1": 0.75})
            predictor = load_bud_checkpoint(path)
            self.assertEqual(predictor.config.sha256, config.sha256)
            self.assertEqual(predictor.checkpoint_metadata["epoch"], 2)
            for expected, actual in zip(model.parameters(), predictor.model.parameters()):
                torch.testing.assert_close(expected, actual)

    def test_seg_style_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "states_dicts.pth"
            torch.save({"model_choice": "unet", "model_state_dict": {}}, str(path))
            with self.assertRaises(DataPathError):
                load_bud_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
