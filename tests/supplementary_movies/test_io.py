import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from tools.supplementary_movies.io import OutputExistsError, write_tiff_stack


class SupplementaryMovieTiffTests(unittest.TestCase):
    def test_grayscale_stack_round_trips_as_uint8_tyx(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "gray.tif"
            result = write_tiff_stack(
                target,
                (np.full((4, 5), index, dtype=np.uint8) for index in range(3)),
                shape=(3, 4, 5),
                axes="TYX",
                photometric="minisblack",
                frame_interval_s=60.0,
            )
            stored = tifffile.imread(target)
            with tifffile.TiffFile(target) as tif:
                axes = tif.series[0].axes
                metadata = tif.imagej_metadata
                is_imagej = tif.is_imagej
            self.assertEqual(stored.shape, (3, 4, 5))
            self.assertEqual(stored.dtype, np.uint8)
            self.assertEqual(axes, "TYX")
            self.assertEqual(result["scientific_axes"], "TYX")
            self.assertTrue(is_imagej)
            self.assertAlmostEqual(float(metadata["finterval"]), 60.0)

    def test_rgb_stack_round_trips_as_uint8_tyxs(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "rgb.tif"
            result = write_tiff_stack(
                target,
                (
                    np.full((4, 5, 3), index * 20, dtype=np.uint8)
                    for index in range(3)
                ),
                shape=(3, 4, 5, 3),
                axes="TYXS",
                photometric="rgb",
            )
            stored = tifffile.imread(target)
            with tifffile.TiffFile(target) as tif:
                axes = tif.series[0].axes
            self.assertEqual(stored.shape, (3, 4, 5, 3))
            self.assertEqual(stored.dtype, np.uint8)
            self.assertEqual(axes, "TYXS")
            self.assertEqual(result["photometric"], "rgb")

    def test_completed_and_partial_outputs_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "movie.tif"
            target.write_bytes(b"complete")
            with self.assertRaises(OutputExistsError):
                write_tiff_stack(
                    target,
                    iter((np.zeros((2, 2), dtype=np.uint8),)),
                    shape=(1, 2, 2),
                    axes="TYX",
                    photometric="minisblack",
                )
            target.unlink()
            partial = target.with_name("movie.partial.tif")
            partial.write_bytes(b"partial")
            with self.assertRaises(OutputExistsError):
                write_tiff_stack(
                    target,
                    iter((np.zeros((2, 2), dtype=np.uint8),)),
                    shape=(1, 2, 2),
                    axes="TYX",
                    photometric="minisblack",
                )
            self.assertEqual(partial.read_bytes(), b"partial")

    def test_the_writer_is_the_shared_branch_writer(self):
        """Moved to branch.shared.tiff on 2026-10-30; the tool re-exports the same objects."""
        import branch.shared.tiff as shared
        import tools.supplementary_movies.io as tool
        import tools.supplementary_movies.workflow as workflow

        self.assertIs(tool.write_tiff_stack, shared.write_tiff_stack)
        self.assertIs(tool.OutputExistsError, shared.OutputExistsError)
        self.assertIs(workflow.write_tiff_stack, shared.write_tiff_stack)


if __name__ == "__main__":
    unittest.main()
