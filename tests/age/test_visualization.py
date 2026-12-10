import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from branch.age.inference import estimate_age_window
from branch.age.visualization import create_age_overlay, write_age_overlay
from tests.age.fixtures import constant_predictor, metadata


class VisualizationTests(unittest.TestCase):
    def test_overlay_is_headless_aligned_and_bounded(self):
        movie = np.arange(64 * 4 * 5, dtype=np.float32).reshape(64, 4, 5)
        result = estimate_age_window(
            movie,
            predictor=constant_predictor(age_class=6),
            metadata=metadata(),
        )
        overlay = create_age_overlay(movie, result)
        self.assertEqual(overlay.shape, (4, 10, 3))
        self.assertGreaterEqual(float(overlay.min()), 0.0)
        self.assertLessEqual(float(overlay.max()), 1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = write_age_overlay(Path(directory) / "overlay.tif", movie, result)
            stored = tifffile.imread(str(path))
            self.assertEqual(stored.shape, overlay.shape)
            self.assertEqual(stored.dtype, np.uint8)

    def test_overlay_rejects_misaligned_movie_and_index(self):
        movie = np.zeros((64, 4, 5), dtype=np.uint8)
        result = estimate_age_window(
            movie, predictor=constant_predictor(), metadata=metadata()
        )
        with self.assertRaisesRegex(ValueError, "align"):
            create_age_overlay(movie[:, :3], result)
        with self.assertRaisesRegex(ValueError, "output_index"):
            create_age_overlay(movie, result, output_index=1)


if __name__ == "__main__":
    unittest.main()
