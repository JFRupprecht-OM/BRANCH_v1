"""The WMAE port against the delivered evaluation code, run unmodified.

The delivered ``topology_metrics.global_run_comparison(..., open_cycles=True)``
runs in a subprocess (``_legacy_metrics_runner.py``) on three small synthetic
frames. With the delivered scheme (no cutoff), the port must return the same
probe points and the same twelve fields, exactly.

The ground truth of each frame is a synthetic skeleton whose contact points
are the cuts Branch.Cut makes on one stability map; the structure to score is
the Branch.Cut output for another map, and the second method is the skeleton
opened at the cuts of a third. Needs ``reference/skeletonization_validation``
on disk; skips when it is absent.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from branch.cut.evaluation import evaluate_open_cycles
from branch.cut.metrics import WmaeOptions
from branch.cut.pipeline import cut_frame, prepare_frame
from branch.shared.tiff import write_tiff
from tests.cut import fixtures as fx

DELIVERY = fx.REPOSITORY_ROOT / "reference" / "skeletonization_validation"
RUNNER = Path(__file__).with_name("_legacy_metrics_runner.py")
N_PROBES = 200
FRAMES = ("ladder", "lattice", "nested")


def evaluation_code_available() -> bool:
    return (DELIVERY / "topology_metrics.py").is_file() and (
        DELIVERY / "graph_handling.py").is_file()


def build_folders(root: Path) -> None:
    """Three frames in ``mask/``, ``neuron_structure_age/`` and ``trees/``."""
    for index, name in enumerate(FRAMES):
        frame = fx.SYNTHETIC_FRAMES[name]()
        skeleton, soma = prepare_frame(frame)
        results = [cut_frame(skeleton, soma, fx.random_map(frame.shape, 300 + 10 * index + k)[0]
                             .astype(float)) for k in range(3)]

        mask = frame.copy()                          # 1 skeleton, 2 root region
        for cut in results[0].cuts:
            if mask[cut.row, cut.column] == 1:
                mask[cut.row, cut.column] = 3        # contact points
        other = np.zeros(frame.shape, dtype=np.uint8)
        other[skeleton > 0] = 1
        for cut in results[2].cuts:
            other[cut.row, cut.column] = 0           # opened by removing the pixel
        file_name = f"{index}_{name}.tif"
        write_tiff(root / "mask" / file_name, mask)
        write_tiff(root / "neuron_structure_age" / file_name, results[1].labels)
        write_tiff(root / "trees" / file_name, other)


class MetricsEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not evaluation_code_available():
            raise unittest.SkipTest(f"the delivered evaluation code is not at {DELIVERY}")
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        build_folders(cls.root)
        output = cls.root / "legacy.json"
        environment = dict(os.environ)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["MPLBACKEND"] = "Agg"
        completed = subprocess.run(
            [sys.executable, "-B", str(RUNNER), str(DELIVERY), str(cls.root / "mask"),
             str(output), str(N_PROBES), str(cls.root / "neuron_structure_age"),
             str(cls.root / "trees")],
            cwd=str(cls.root), env=environment, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, timeout=900, check=False)
        if completed.returncode != 0:
            cls.temporary.cleanup()
            raise RuntimeError("the delivered evaluation code failed:\n" + completed.stdout
                               + completed.stderr)
        cls.legacy = json.loads(output.read_text(encoding="utf-8"))
        cls.report = evaluate_open_cycles(
            cls.root / "mask",
            {"neuron_structure_age": (cls.root / "neuron_structure_age", "structure"),
             "trees": (cls.root / "trees", "skeleton")},
            WmaeOptions(max_distance=None, n_probe_points=N_PROBES))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_probe_points_are_the_same(self) -> None:
        self.assertEqual(sorted(self.legacy["probes"]), sorted(self.report["probe_points"]))
        for name, points in self.legacy["probes"].items():
            with self.subTest(frame=name):
                np.testing.assert_array_equal(self.report["probe_points"][name],
                                              np.array(points))

    def test_the_twelve_fields_are_the_same(self) -> None:
        for method in ("neuron_structure_age", "trees"):
            ours = self.report["methods"][method]["delivered_metrics"]
            theirs = self.legacy["metrics"][method]
            self.assertEqual(sorted(ours), sorted(theirs))
            for key, value in theirs.items():
                with self.subTest(method=method, field=key):
                    a = np.asarray(ours[key], dtype=float)
                    b = np.asarray(value, dtype=float)
                    self.assertEqual(a.shape, b.shape)
                    self.assertTrue(np.array_equal(a, b, equal_nan=True),
                                    f"largest difference {np.nanmax(np.abs(a - b))}")

    def test_the_whole_range_wmae_is_the_delivered_total(self) -> None:
        for method in ("neuron_structure_age", "trees"):
            with self.subTest(method=method):
                self.assertEqual(self.report["methods"][method]["wmae"],
                                 self.legacy["metrics"][method]["total_weighted_mean_error"])

    def test_the_comparison_is_not_vacuous(self) -> None:
        """Both methods cut elsewhere than the ground truth, so both have an error."""
        for method in ("neuron_structure_age", "trees"):
            with self.subTest(method=method):
                self.assertGreater(self.report["methods"][method]["wmae"], 0.0)
                self.assertGreater(self.report["methods"][method]["kept_pairs"], 1000)

    def test_no_bytecode_of_this_interpreter_was_written_into_the_delivery(self) -> None:
        tag = sys.implementation.cache_tag
        self.assertEqual(sorted(str(path) for path in DELIVERY.rglob(f"*.{tag}.pyc")), [])


if __name__ == "__main__":
    unittest.main()
