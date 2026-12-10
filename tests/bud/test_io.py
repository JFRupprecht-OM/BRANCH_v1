import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from branch.bud.contracts import BudResult
from branch.bud.io import load_events, load_tiff_sequence, write_result
from branch.bud.inference import detect_buds
from bud.fixtures import metadata, predictor, synthetic_frames


class IoTests(unittest.TestCase):
    def test_ambiguous_qyx_requires_explicit_axes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "ambiguous.tif"
            tifffile.imwrite(str(path), np.zeros((2, 8, 8), dtype=np.uint8))
            with self.assertRaises(ValueError):
                load_tiff_sequence(path)
            array, axes = load_tiff_sequence(path, "TYX")
            self.assertEqual(array.shape, (2, 8, 8))
            self.assertEqual(axes, "TYX")

    def test_result_export_round_trip_and_no_overwrite(self):
        frames = synthetic_frames()
        result = detect_buds(frames, predictor=predictor(), metadata=metadata())
        with tempfile.TemporaryDirectory() as temporary:
            root = write_result(Path(temporary) / "result", result)
            for name in ("probability.tif", "event_labels.tif", "events.json", "run_manifest.json"):
                self.assertTrue((root / name).is_file())
            restored_metadata, events, _ = load_events(root / "events.json")
            self.assertEqual(restored_metadata.sequence_id, "tiny")
            self.assertEqual(len(events), len(result.events))
            with self.assertRaises(ValueError):
                write_result(root, result)


if __name__ == "__main__":
    unittest.main()
