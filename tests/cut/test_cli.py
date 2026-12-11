"""``python -m branch.cut``: run, compare, and the files a run writes."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from branch.cut.cli import build_parser, main
from branch.cut.config import CutConfig
from branch.cut.contracts import CutError
from branch.cut.io import (
    CUTS_NAME,
    LEGACY_SOURCES,
    MANIFEST_NAME,
    STRUCTURE_NAME,
    CutIOError,
    read_stack,
    write_cut_result,
)
from branch.cut.pipeline import cut_movie
from branch.shared.tiff import read_tiff, sha256_file, write_tiff
from tests.cut import fixtures as fx

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def call(arguments):
    """Run the CLI in process; returns (exit status, parsed JSON it printed)."""
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        status = main(arguments)
    return status, json.loads(stream.getvalue())


def write_inputs(folder: Path):
    """A 64-frame movie, so the default window applies: each map has one plane.

    Only frames 0 and 63 hold a skeleton. Frame 0 is cut on the persistence
    plane, frame 63 on the forward plane.
    """
    frame = fx.loop_frame()
    labels = np.zeros((64,) + frame.shape, dtype=np.uint8)
    labels[0] = frame
    labels[63] = frame
    forward = np.full((1,) + frame.shape, 0.9, dtype=np.float32)
    persistence = np.full((1,) + frame.shape, 0.9, dtype=np.float32)
    persistence[0, 50, 90] = 0.1       # frame 0
    forward[0, 150, 90] = -0.2         # frame 63: a negative value is a low stability
    paths = {"labels": folder / "skel_stack.tif", "forward": folder / "age_64_forward.tif",
             "persistence": folder / "age_64_backward.tif"}
    write_tiff(paths["labels"], labels)
    write_tiff(paths["forward"], forward)
    write_tiff(paths["persistence"], persistence)
    return paths


class RunCommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        cls.paths = write_inputs(cls.folder)
        cls.output = cls.folder / "result"
        cls.arguments = ["run", "--labels", str(cls.paths["labels"]),
                         "--forward", str(cls.paths["forward"]),
                         "--persistence", str(cls.paths["persistence"]),
                         "--output-dir", str(cls.output)]
        cls.status, cls.summary = call(cls.arguments)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_status_and_summary(self) -> None:
        self.assertEqual(self.status, 0)
        self.assertEqual(self.summary["frames"], 64)
        self.assertEqual(self.summary["empty_frames"], 62)
        self.assertEqual(self.summary["cuts"], {"stability": 2, "tip2tip": 0})
        self.assertEqual(self.summary["frames_at_iteration_cap"], [])
        self.assertEqual(self.summary["outputs"],
                         sorted([STRUCTURE_NAME, CUTS_NAME, MANIFEST_NAME]))

    def test_structure_stack(self) -> None:
        structure = read_tiff(self.output / STRUCTURE_NAME)
        self.assertEqual(structure.dtype, np.uint8)
        self.assertEqual(structure.shape, (64,) + fx.SHAPE)
        self.assertEqual(int(structure[0, 50, 90]), 2)
        self.assertEqual(int(structure[63, 150, 90]), 2)
        self.assertEqual(int(structure[1:63].sum()), 0)

    def test_cuts_file(self) -> None:
        text = (self.output / CUTS_NAME).read_text(encoding="utf-8")
        payload = json.loads(text)
        self.assertEqual(payload["schema_version"], "branch.cut.cuts/v1")
        self.assertEqual([(cut["frame"], cut["row"], cut["column"], cut["pass_kind"])
                          for cut in payload["cuts"]],
                         [(0, 50, 90, "stability"), (63, 150, 90, "stability")])
        self.assertAlmostEqual(payload["cuts"][0]["value"], float(np.float32(0.1)))
        self.assertAlmostEqual(payload["cuts"][1]["value"], float(np.float32(-0.2)))
        self.assertEqual(len(payload["empty_frames"]), 62)

    def test_manifest(self) -> None:
        manifest = json.loads((self.output / MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], "branch.cut.run/v1")
        self.assertEqual(manifest["config"], CutConfig().to_dict())
        self.assertTrue(manifest["config_is_legacy"])
        self.assertIn("min(forward age, persistence)", manifest["stability_rule"])
        for role, path in self.paths.items():
            self.assertEqual(manifest["inputs"][role]["sha256"], sha256_file(path))
        self.assertEqual(manifest["inputs"]["labels"]["shape"], [64] + list(fx.SHAPE))
        self.assertEqual(manifest["inputs"]["forward"]["dtype"], "float32")
        self.assertEqual(manifest["outputs"][STRUCTURE_NAME]["sha256"],
                         sha256_file(self.output / STRUCTURE_NAME))
        self.assertEqual(manifest["outputs"][CUTS_NAME]["sha256"],
                         sha256_file(self.output / CUTS_NAME))
        self.assertEqual(manifest["summary"]["cuts"], {"stability": 2, "tip2tip": 0})
        for library in ("python", "numpy", "scipy", "scikit-image", "skan", "networkx"):
            self.assertIn(library, manifest["libraries"])
        implementation = manifest["implementation"]
        self.assertEqual(implementation["ported_from"]["sha256"], LEGACY_SOURCES)
        self.assertIn("cycles.py", implementation["source_sha256"])

    def test_no_partial_file_is_left(self) -> None:
        self.assertEqual(sorted(path.name for path in self.output.iterdir()),
                         sorted([STRUCTURE_NAME, CUTS_NAME, MANIFEST_NAME]))

    def test_an_existing_result_is_not_replaced(self) -> None:
        before = sha256_file(self.output / MANIFEST_NAME)
        with self.assertRaises(SystemExit) as raised:
            call(self.arguments)
        self.assertIn("refusing to overwrite", str(raised.exception))
        self.assertEqual(sha256_file(self.output / MANIFEST_NAME), before)

    def test_overwrite_replaces_it(self) -> None:
        folder = self.folder / "again"
        arguments = self.arguments[:-1] + [str(folder)]
        self.assertEqual(call(arguments)[0], 0)
        self.assertEqual(call(arguments + ["--overwrite"])[0], 0)
        self.assertEqual(sha256_file(folder / STRUCTURE_NAME),
                         sha256_file(self.output / STRUCTURE_NAME))

    def test_compare_identical_and_different(self) -> None:
        status, report = call(["compare", "--result", str(self.output / STRUCTURE_NAME),
                               "--reference", str(self.output / STRUCTURE_NAME)])
        self.assertEqual(status, 0)
        self.assertTrue(report["identical"])
        self.assertEqual(report["differing_frames"], 0)
        self.assertEqual(report["cuts"], {"result": 2, "reference": 2})

        changed = read_tiff(self.output / STRUCTURE_NAME).copy()
        changed[0, 50, 90] = 1        # the cut closed again
        changed[0, 50, 100] = 2       # and made elsewhere
        other = self.folder / "changed.tif"
        write_tiff(other, changed)
        report_path = self.folder / "report" / "compare.json"
        status, report = call(["compare", "--result", str(self.output / STRUCTURE_NAME),
                               "--reference", str(other), "--output", str(report_path)])
        self.assertEqual(status, 1)
        self.assertFalse(report["identical"])
        self.assertEqual(report["differing_frames"], 1)
        self.assertEqual(report["differing_pixels"], 2)
        (difference,) = report["differences"]
        self.assertEqual(difference["frame"], 0)
        self.assertEqual(difference["cuts_only_in_result_listed"], [[50, 90]])
        self.assertEqual(difference["cuts_only_in_reference_listed"], [[50, 100]])
        self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), report)


class ErrorTests(unittest.TestCase):
    def test_a_missing_input_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(SystemExit) as raised:
                main(["run", "--labels", str(Path(folder) / "absent.tif"),
                      "--forward", str(Path(folder) / "f.tif"),
                      "--persistence", str(Path(folder) / "p.tif"),
                      "--output-dir", str(Path(folder) / "out")])
            self.assertIn("was not found", str(raised.exception))

    def test_an_unknown_dataset_key_is_reported(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            main(["compare", "--dataset", "no_such_dataset", "--result", "a.tif",
                  "--reference", "b.tif"])
        self.assertIn("Unknown dataset key", str(raised.exception))

    def test_maps_that_do_not_cover_the_movie_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            paths = write_inputs(folder)
            write_tiff(paths["labels"], np.zeros((70,) + fx.SHAPE, dtype=np.uint8))
            with self.assertRaises(SystemExit) as raised:
                main(["run", "--labels", str(paths["labels"]),
                      "--forward", str(paths["forward"]),
                      "--persistence", str(paths["persistence"]),
                      "--output-dir", str(folder / "out")])
            self.assertIn("cover only 64", str(raised.exception))
            self.assertFalse((folder / "out" / STRUCTURE_NAME).exists())

    def test_compare_refuses_labels_outside_the_contract(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "bad.tif"
            write_tiff(path, np.full((1, 4, 4), 7, dtype=np.uint8))
            with self.assertRaises(SystemExit) as raised:
                main(["compare", "--result", str(path), "--reference", str(path)])
            self.assertIn("labels outside", str(raised.exception))

    def test_read_stack_wants_three_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "flat.tif"
            write_tiff(path, np.zeros((4, 4), dtype=np.uint8))
            with self.assertRaises(CutIOError):
                read_stack(path, "the test image")

    def test_the_parser_knows_two_commands(self) -> None:
        parser = build_parser()
        for command in ("run", "compare"):
            with self.subTest(command=command):
                with self.assertRaises(SystemExit) as raised, \
                        contextlib.redirect_stdout(io.StringIO()):
                    parser.parse_args([command, "--help"])
                self.assertEqual(raised.exception.code, 0)

    def test_module_entry_point(self) -> None:
        completed = subprocess.run([sys.executable, "-m", "branch.cut", "--help"],
                                   capture_output=True, text=True, cwd=str(REPOSITORY_ROOT),
                                   check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("run", completed.stdout)
        self.assertIn("compare", completed.stdout)


class WriterTests(unittest.TestCase):
    def result(self):
        frame = fx.loop_frame()
        maps = np.zeros((1,) + frame.shape, dtype=np.float32)   # no value anywhere
        return cut_movie(np.stack([frame, frame]), maps, maps, CutConfig(age_window=2))

    def test_writer_refuses_to_overwrite(self) -> None:
        result = self.result()
        with tempfile.TemporaryDirectory() as name:
            write_cut_result(name, result)
            with self.assertRaises(CutIOError):
                write_cut_result(name, result)
            write_cut_result(name, result, overwrite=True)

    def test_io_error_is_a_cut_error(self) -> None:
        self.assertTrue(issubclass(CutIOError, CutError))

    def test_cuts_file_is_strict_json(self) -> None:
        """A cut without a finite value is written as text, not as Infinity."""
        from branch.cut.contracts import CutFrameResult, CutMovieResult, CutPoint

        labels = np.zeros((1, 4, 4), dtype=np.uint8)
        labels[0, 1, 1] = 2
        cut = CutPoint(frame=0, order=0, pass_index=0, pass_kind="stability", row=1,
                       column=1, value=float("inf"))
        frame = CutFrameResult(frame=0, labels=labels[0], cuts=(cut,), soma_node_pixels=(),
                               empty=False, iteration_cap_reached=False)
        result = CutMovieResult(labels=labels, frames=(frame,), config=CutConfig().to_dict())
        with tempfile.TemporaryDirectory() as name:
            written = write_cut_result(name, result)
            text = written[CUTS_NAME].read_text(encoding="utf-8")
            self.assertNotIn("Infinity", text)
            self.assertEqual(json.loads(text)["cuts"][0]["value"], "inf")

    def test_a_non_legacy_configuration_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            written = write_cut_result(name, self.result())
            manifest = json.loads(written[MANIFEST_NAME].read_text(encoding="utf-8"))
            self.assertFalse(manifest["config_is_legacy"])
            self.assertEqual(manifest["config"]["age_window"], 2)
            # No stability value anywhere: both frames are cut by the tip-to-tip pass.
            self.assertEqual(manifest["summary"]["cuts"], {"stability": 0, "tip2tip": 2})


if __name__ == "__main__":
    unittest.main()
