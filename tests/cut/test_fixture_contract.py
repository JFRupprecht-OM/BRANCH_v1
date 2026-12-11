"""The 19 packaged structure frames meet the output contract of Branch.Cut.

``skeleton_loop/neuron_structure_age`` holds outputs of the 2024 version of the
cut code, for which neither the code nor the age maps are packaged. They are
used here as examples of the output format only: they cannot say whether a cut
is in the right place. Skips when the dataset is not provisioned.
"""

import os
import unittest

import numpy as np
from scipy import ndimage

from branch.cut.contracts import OUTPUT_CUT, OUTPUT_LABELS, OUTPUT_SKELETON, OUTPUT_SOMA_NODE
from branch.shared.paths import DataPathError, resolve_dataset
from branch.shared.tiff import read_tiff

EIGHT = np.ones((3, 3), dtype=bool)


class FixtureContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            root = resolve_dataset("skeleton_loop", required=("neuron_structure_age", "mask"))
        except DataPathError as exc:
            raise unittest.SkipTest(f"skeleton_loop is not provisioned: {exc}")
        cls.names = sorted(os.listdir(root / "neuron_structure_age"))
        cls.frames = [read_tiff(root / "neuron_structure_age" / name) for name in cls.names]
        cls.mask_names = sorted(os.listdir(root / "mask"))

    def test_there_are_nineteen_frames_named_like_the_ground_truth(self) -> None:
        self.assertEqual(len(self.names), 19)
        self.assertEqual(self.names, self.mask_names)

    def test_frames_are_uint8_images_with_the_four_labels(self) -> None:
        for name, frame in zip(self.names, self.frames):
            with self.subTest(frame=name):
                self.assertEqual(frame.dtype, np.uint8)
                self.assertEqual(frame.ndim, 2)
                self.assertEqual(tuple(np.unique(frame).tolist()), OUTPUT_LABELS)

    def test_every_cut_touches_the_skeleton(self) -> None:
        """A cut is a removed skeleton pixel, so the skeleton is next to it."""
        total = 0
        for name, frame in zip(self.names, self.frames):
            with self.subTest(frame=name):
                kept = np.isin(frame, [OUTPUT_SKELETON, OUTPUT_SOMA_NODE])
                near = ndimage.binary_dilation(kept, structure=EIGHT)
                cuts = frame == OUTPUT_CUT
                total += int(cuts.sum())
                self.assertEqual(int(np.count_nonzero(cuts & ~near)), 0)
        self.assertEqual(total, 224)

    def test_one_soma_node_can_lie_off_the_skeleton(self) -> None:
        """The soma centroid is written after truncation, wherever it falls.

        Every packaged frame has at least one label-3 pixel that touches no
        skeleton pixel, which is what the port writes too.
        """
        for name, frame in zip(self.names, self.frames):
            with self.subTest(frame=name):
                near = ndimage.binary_dilation(frame == OUTPUT_SKELETON, structure=EIGHT)
                off = int(np.count_nonzero((frame == OUTPUT_SOMA_NODE) & ~near))
                self.assertGreaterEqual(off, 1)


if __name__ == "__main__":
    unittest.main()
