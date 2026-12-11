"""The port against the delivered cut code, run unmodified.

The delivered code runs in a subprocess (``_legacy_runner.py``): its two
library modules as they are, and the body of its run script executed verbatim.
The port must give the same structure stack, byte for byte, and also the same
graph at every ``make_graph`` call (nodes, edges and soma nodes, in iteration
order) and the same cut sequence at every ``get_cut_points`` call.

Needs the delivery folder ``reference/CUTMEP05122026`` on disk; the real-frame
class also needs the ``skeleton_loop`` dataset. Both skip when absent, so read
the skips before claiming this ran.
"""

import os
import unittest

import numpy as np

from tests.cut import fixtures as fx


def _cut_counts(trace) -> list:
    return [int(points.shape[0]) for points in trace.cut_calls]


class _EquivalenceMixin:
    names: list
    cases: list
    legacy: list

    def test_every_case_is_identical(self) -> None:
        for name, case, legacy in zip(self.names, self.cases, self.legacy):
            with self.subTest(case=name):
                self.assertEqual(fx.trace_differences(fx.run_port(case), legacy), [])

    def test_the_comparison_is_not_vacuous(self) -> None:
        """Cuts were made, in stability passes and in the tip-to-tip pass."""
        stability_cuts = tip_cuts = 0
        for case, legacy in zip(self.cases, self.legacy):
            per_frame = case.n_pass + 1
            for index, count in enumerate(_cut_counts(legacy)):
                if index % per_frame == case.n_pass:
                    tip_cuts += count
                else:
                    stability_cuts += count
        self.assertGreater(stability_cuts, 0)
        self.assertGreater(tip_cuts, 0)


class SyntheticEquivalenceTests(_EquivalenceMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not fx.legacy_available():
            raise unittest.SkipTest(f"the delivered cut code is not at {fx.DELIVERY}")
        cls.names, cls.cases = [], []
        for index, (name, build) in enumerate(fx.SYNTHETIC_FRAMES.items()):
            frame = build()
            # Raw-like values on frame 0, five tied levels (with zeros) on frame 1.
            cls.names.append(name)
            cls.cases.append(fx.two_frame_case(frame, fx.random_map(frame.shape, 10 + index)[0],
                                               fx.tied_map(frame.shape, 50 + index)[0]))
        # Flat maps: only the tip-to-tip pass can cut. Zeros become +inf.
        for name in ("loop", "lattice", "soma_loop"):
            frame = fx.SYNTHETIC_FRAMES[name]()
            cls.names.append(f"{name}_flat")
            cls.cases.append(fx.two_frame_case(frame, np.zeros(frame.shape, np.float32),
                                               np.full(frame.shape, 0.5, np.float32)))
        # One stability pass instead of three.
        frame = fx.lattice_frame()
        cls.names.append("lattice_one_pass")
        cls.cases.append(fx.two_frame_case(frame, fx.random_map(frame.shape, 90)[0],
                                           fx.tied_map(frame.shape, 91)[0], n_pass=1))
        # The real window, 64: a 66-frame movie whose maps have 3 planes. Only
        # the frames at the edges of the padding hold a skeleton.
        frame = fx.ladder_frame()
        labels = np.zeros((66,) + frame.shape, dtype=np.uint8)
        for index in (0, 2, 3, 62, 63, 65):
            labels[index] = frame
        cls.names.append("window_64")
        cls.cases.append(fx.Case(labels=labels,
                                 forward=fx.random_map(frame.shape, 92, planes=3),
                                 backward=fx.random_map(frame.shape, 93, planes=3)))
        cls.legacy = fx.run_legacy(cls.cases)

    def test_empty_frames_are_empty_in_both(self) -> None:
        index = self.names.index("window_64")
        structure = self.legacy[index].structure
        self.assertEqual(structure.shape[0], 66)
        self.assertEqual(int(structure[1].sum()), 0)
        self.assertGreater(int(structure[0].sum()), 0)


class RealSkeletonEquivalenceTests(_EquivalenceMixin, unittest.TestCase):
    """The 19 packaged frames as realistic skeletons.

    The input of each case is rebuilt from the packaged files: the skeleton is
    every non-zero pixel of ``neuron_structure_age/<name>`` (its cuts closed
    again) and the soma is the root region, label 2, of ``mask/<name>``. The
    age maps are synthetic and seeded. This compares the port with the
    delivered code on real geometry; it is **not** a comparison with the
    packaged outputs, which came from the 2024 code and from maps that are not
    packaged.
    """

    @classmethod
    def setUpClass(cls) -> None:
        if not fx.legacy_available():
            raise unittest.SkipTest(f"the delivered cut code is not at {fx.DELIVERY}")
        from branch.shared.paths import DataPathError, resolve_dataset
        from branch.shared.tiff import read_tiff

        try:
            root = resolve_dataset("skeleton_loop", required=("mask", "neuron_structure_age"))
        except DataPathError as exc:
            raise unittest.SkipTest(f"skeleton_loop is not provisioned: {exc}")
        cls.names, cls.cases = [], []
        for index, name in enumerate(sorted(os.listdir(root / "mask"))):
            structure = read_tiff(root / "neuron_structure_age" / name)
            mask = read_tiff(root / "mask" / name)
            frame = np.zeros(structure.shape, dtype=np.uint8)
            frame[structure > 0] = 1
            frame[mask == 2] = 2
            cls.names.append(name)
            cls.cases.append(fx.two_frame_case(frame,
                                               fx.random_map(frame.shape, 100 + index)[0],
                                               fx.tied_map(frame.shape, 200 + index)[0]))
        frame = cls.cases[0].labels[0]
        cls.names.append("first_frame_flat")
        cls.cases.append(fx.two_frame_case(frame, np.zeros(frame.shape, np.float32),
                                           np.full(frame.shape, 0.5, np.float32)))
        cls.legacy = fx.run_legacy(cls.cases)

    def test_there_are_nineteen_frames(self) -> None:
        self.assertEqual(len(self.cases), 20)


if __name__ == "__main__":
    unittest.main()
