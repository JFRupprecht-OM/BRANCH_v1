import tempfile
import unittest
from pathlib import Path

import numpy as np

from branch.bud.annotations import (
    AnnotationSet,
    annotation_set_from_binary_mask,
    import_legacy_validation_mask,
    load_annotations,
    write_annotations,
)
from branch.bud.contracts import AnnotationEvent
from bud.fixtures import metadata


class AnnotationTests(unittest.TestCase):
    def test_binary_annotation_round_trip(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[1:3, 2:4] = True
        mask[5:7, 5:7] = True
        value = annotation_set_from_binary_mask(mask, metadata())
        self.assertEqual(len(value.events), 2)
        with tempfile.TemporaryDirectory() as temporary:
            write_annotations(temporary, value)
            restored = load_annotations(temporary)
            np.testing.assert_array_equal(restored.event_labels, value.event_labels)
            self.assertEqual(restored.reviewed_transitions, (0,))

    def test_uncertain_extent_is_not_scorable(self):
        labels = np.zeros((1, 6, 6), dtype=np.uint32)
        labels[0, 2:4, 2:4] = 1
        event = AnnotationEvent("uncertain", 1, 0, 0, 1, status="uncertain")
        annotations = AnnotationSet(metadata(), labels, [event], reviewed_transitions=(0,))
        target, scorable = annotations.target_and_scorable_mask()
        self.assertFalse(target.any())
        self.assertFalse(scorable[0, 2, 2])
        self.assertTrue(scorable[0, 0, 0])

    def test_historical_labels_require_named_legacy_adapter(self):
        mask = np.array([[0, 1], [2, 3]], dtype=np.uint8)
        with self.assertRaises(ValueError):
            import_legacy_validation_mask(mask, metadata(frame_count=7), 5, "canonical_v1")
        value = import_legacy_validation_mask(mask, metadata(frame_count=7), 5)
        self.assertEqual(int((value.event_labels > 0).sum()), 2)


if __name__ == "__main__":
    unittest.main()
