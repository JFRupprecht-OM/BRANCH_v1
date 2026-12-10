import unittest

import numpy as np

from branch.bud.config import PostprocessingConfig
from branch.bud.contracts import AuxiliaryMasks
from branch.bud.postprocessing import extract_events
from bud.fixtures import metadata


class PostprocessingTests(unittest.TestCase):
    def test_filtering_boundary_flags_and_deterministic_ids(self):
        probability = np.zeros((1, 8, 8), dtype=np.float32)
        probability[0, 0, 0] = 0.9
        probability[0, 3:5, 3:5] = 0.8
        labels, events = extract_events(
            probability, metadata(), PostprocessingConfig(probability_threshold=0.5, min_area_px=2)
        )
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, "tiny:f0001:e0001")
        self.assertNotIn("touches_boundary", events[0].quality_flags)
        self.assertEqual(int((labels > 0).sum()), 4)

    def test_optional_valid_mask_and_parent_label(self):
        probability = np.zeros((1, 8, 8), dtype=np.float32)
        probability[0, 3:5, 4:6] = 0.9
        valid = np.ones((1, 8, 8), dtype=bool)
        prior = np.zeros((2, 8, 8), dtype=bool)
        prior[0, 3:5, 3] = True
        parents = prior.astype(np.uint16) * 7
        masks = AuxiliaryMasks(valid_region=valid, prior_structure=prior, parent_labels=parents)
        _, events = extract_events(
            probability, metadata(), PostprocessingConfig(probability_threshold=0.5), masks
        )
        self.assertEqual(events[0].parent["parent_label"], 7)
        self.assertEqual(events[0].parent["method"], "nearest_prior_structure")

    def test_temporal_deduplication_keeps_earliest_extent(self):
        probability = np.zeros((2, 8, 8), dtype=np.float32)
        probability[0, 3:5, 3:5] = 0.8
        probability[1, 3:5, 3:5] = 0.9
        config = PostprocessingConfig(probability_threshold=0.5, temporal_deduplication=True)
        labels, events = extract_events(probability, metadata(frame_count=3), config)
        self.assertEqual(len(events), 1)
        self.assertFalse(labels[1].any())
        self.assertIn("deduplicated_across_time", events[0].quality_flags)


if __name__ == "__main__":
    unittest.main()
