import unittest

import numpy as np

from branch.bud.config import BudConfig
from branch.bud.contracts import AuxiliaryMasks, BudEvent, BudResult, SequenceMetadata
from bud.fixtures import metadata, tiny_config


class ContractTests(unittest.TestCase):
    def test_metadata_round_trip_and_physical_time(self):
        value = metadata(frame_count=3)
        restored = SequenceMetadata.from_dict(value.to_dict())
        self.assertEqual(restored.frame_indices, [0, 1, 2])
        self.assertEqual(restored.time_for_position(2), 60.0)
        self.assertEqual(restored.pixel_size_um, (0.5, 0.25))

    def test_metadata_rejects_ambiguous_axes_and_nonmonotonic_frames(self):
        with self.assertRaises(ValueError):
            SequenceMetadata("bad", [0, 1], axes="QYX")
        with self.assertRaises(ValueError):
            SequenceMetadata("bad", [0, 0])

    def test_auxiliary_masks_validate_alignment(self):
        masks = AuxiliaryMasks(valid_region=np.ones((2, 8, 9), dtype=bool))
        masks.validate((3, 8, 9))
        with self.assertRaises(ValueError):
            AuxiliaryMasks(valid_region=np.ones((7, 9))).validate((3, 8, 9))

    def test_result_requires_label_event_correspondence(self):
        labels = np.zeros((1, 4, 4), dtype=np.uint32)
        labels[0, 1, 1] = 1
        event = BudEvent("x", 1, 0, 0, 1, (1, 1), (1, 1, 2, 2), 1, 0.8)
        result = BudResult(np.zeros((1, 4, 4), dtype=np.float32), labels, [event], metadata())
        self.assertEqual(result.events_payload()["events"][0]["event_id"], "x")
        with self.assertRaises(ValueError):
            BudResult(np.zeros((1, 4, 4)), labels, [], metadata())

    def test_config_is_strict_and_hash_stable(self):
        config = tiny_config()
        restored = BudConfig.from_dict(config.to_dict())
        self.assertEqual(config.sha256, restored.sha256)
        payload = config.to_dict()
        payload["unexpected"] = True
        with self.assertRaises(ValueError):
            BudConfig.from_dict(payload)


if __name__ == "__main__":
    unittest.main()
