import tempfile
import unittest
from pathlib import Path

from branch.bud.inference import detect_buds
from branch.bud.visualization import create_overlay, write_overlay
from bud.fixtures import metadata, predictor, synthetic_frames


class VisualizationTests(unittest.TestCase):
    def test_overlay_has_four_panels_and_writes_headless_tiff(self):
        frames = synthetic_frames()
        result = detect_buds(frames, predictor=predictor(), metadata=metadata())
        overlay = create_overlay(frames, result, 0)
        self.assertEqual(overlay.shape, (16, 64, 3))
        with tempfile.TemporaryDirectory() as temporary:
            target = write_overlay(Path(temporary) / "overlay.tif", frames, result)
            self.assertTrue(target.is_file())


if __name__ == "__main__":
    unittest.main()
