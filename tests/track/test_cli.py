"""``python -m branch.track`` surface.

``preflight``, ``track`` and ``render`` are implemented; ``detect``, ``evaluate``
and ``migrate`` arrive with the milestones that implement them.

The ``track`` tests drive ``main(["track", ...])`` end to end and assert the
files **on disk**, not the in-memory result. That distinction is not stylistic:
``junctions.npz`` was once written empty over a 1,999-row artifact while the
correct table sat in the returned object, and no test noticed because none read
the file.
"""

import contextlib
import io as _io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from branch.track.cli import build_parser, main

from tests.track.fixtures import build


def _run(argv):
    """Run the CLI, returning (exit code, stdout).

    stderr is swallowed: argparse writes usage there on the failure paths these
    tests deliberately exercise, and it would otherwise drown the suite output.
    """
    stream = _io.StringIO()
    try:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(_io.StringIO()):
            code = main(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    return code, stream.getvalue()


@contextlib.contextmanager
def _quiet():
    """Swallow both streams: argparse writes usage to stderr on failure and
    --help to stdout on success, and these tests exercise both."""
    with contextlib.redirect_stderr(_io.StringIO()),             contextlib.redirect_stdout(_io.StringIO()):
        yield


class ParserTests(unittest.TestCase):
    def test_help_responds_for_every_registered_subcommand(self) -> None:
        """Enumerated from the parser, not hard-coded, so a new subcommand is
        covered the moment it is registered rather than when someone remembers."""
        import argparse

        parser = build_parser()
        actions = [a for a in parser._actions
                   if isinstance(a, argparse._SubParsersAction)]
        names = sorted(actions[0].choices)
        self.assertGreaterEqual(len(names), 2)
        for name in names:
            with self.subTest(subcommand=name):
                self.assertIn(name, parser.format_help())
                with _quiet(), self.assertRaises(SystemExit) as caught:
                    parser.parse_args([name, "--help"])
                self.assertEqual(caught.exception.code, 0)

    def test_a_command_is_required(self) -> None:
        with _quiet(), self.assertRaises(SystemExit):
            build_parser().parse_args([])

    def test_the_label_profile_is_a_choice_not_free_text(self) -> None:
        """Never inferred from a filename, and never an arbitrary string."""
        with _quiet(), self.assertRaises(SystemExit):
            build_parser().parse_args(["preflight", "x.tif", "--label-profile", "guess"])


class PreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)
        self.addCleanup(self._directory.cleanup)

    def _write(self, name, array):
        path = self.directory / name
        tifffile.imwrite(str(path), np.asarray(array), photometric="minisblack")
        return str(path)

    def test_reports_the_profile_and_builder_flags(self) -> None:
        path = self._write("skel.tif", build("soma_marked_y"))
        code, out = _run(["preflight", path, "--label-profile", "soma_marked_v1"])
        report = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(report["has_root"], True)
        self.assertEqual(report["has_contact"], False)
        self.assertEqual(report["contact_semantics"], "soma")

    def test_binary_profile_reports_root_handling_disabled(self) -> None:
        path = self._write("skel.tif", build("binary_y"))
        code, out = _run(["preflight", path, "--label-profile", "binary_v1"])
        report = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual((report["has_contact"], report["has_root"]), (False, False))

    def test_accepts_a_binary_skeleton_plus_a_soma_mask(self) -> None:
        """The SEG boundary from the command line: SEG emits a binary skeleton."""
        stack = build("binary_y")
        skeleton = self._write("binary.tif", (stack > 0).astype(np.uint8))
        soma = np.zeros(stack.shape, dtype=np.uint8)
        soma[:, 40, 24] = 1
        code, out = _run(["preflight", "--binary-skeleton", skeleton,
                          "--soma", self._write("soma.tif", soma)])
        report = json.loads(out)
        self.assertEqual(code, 0)
        self.assertEqual(report["source"]["mode"], "semantic_skeleton")
        self.assertGreater(report["label_counts"]["2"], 0)

    def test_a_float_soma_without_a_threshold_fails_with_an_actionable_message(self) -> None:
        stack = build("binary_y")
        skeleton = self._write("binary.tif", (stack > 0).astype(np.uint8))
        soma = np.zeros(stack.shape, dtype=np.float32)
        soma[:, 40, 24] = 0.9
        code, _ = _run(["preflight", "--binary-skeleton", skeleton,
                        "--soma", self._write("soma.tif", soma)])
        self.assertNotEqual(code, 0)

    def test_supplying_both_input_forms_is_refused(self) -> None:
        path = self._write("skel.tif", build("binary_y"))
        code, _ = _run(["preflight", path, "--binary-skeleton", path])
        self.assertNotEqual(code, 0)

    def test_supplying_neither_input_form_is_refused(self) -> None:
        code, _ = _run(["preflight"])
        self.assertNotEqual(code, 0)

    def test_a_missing_file_is_refused(self) -> None:
        code, _ = _run(["preflight", str(self.directory / "absent.tif")])
        self.assertNotEqual(code, 0)

    def test_an_out_of_alphabet_label_is_refused(self) -> None:
        stack = build("binary_y").copy()
        stack[0, 0, 0] = 9
        code, _ = _run(["preflight", self._write("bad.tif", stack)])
        self.assertNotEqual(code, 0)

    def test_output_writes_the_report(self) -> None:
        path = self._write("skel.tif", build("binary_y"))
        target = self.directory / "report.json"
        code, _ = _run(["preflight", path, "--output", str(target)])
        self.assertEqual(code, 0)
        self.assertIn("label_counts", json.loads(target.read_text(encoding="utf-8")))


class TrackCommandTests(unittest.TestCase):
    """End to end through ``main``, asserting the written files."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)
        self.addCleanup(self._directory.cleanup)
        self.stack = self.directory / "skel_stack.tif"
        tifffile.imwrite(str(self.stack), build("soma_marked_y"),
                         photometric="minisblack")
        self.output = self.directory / "out"

    def _track(self, *extra):
        return _run(["track", str(self.stack),
                     "--frame-interval-s", "30", "--pixels-per-um", "16",
                     "--min-time-points", "3",
                     "--output-dir", str(self.output), *extra])

    def test_writes_all_four_outputs_with_content(self) -> None:
        from branch.track.artifacts.serialization import read_track_table

        code, out = self._track()
        self.assertEqual(code, 0, out)
        for name in ("tips.npz", "junctions.npz", "result.json", "run.json"):
            with self.subTest(artifact=name):
                self.assertTrue((self.output / name).is_file())
        for name in ("tips.npz", "junctions.npz"):
            with self.subTest(artifact=name):
                table = read_track_table(self.output / name)
                self.assertGreater(table.shape[0], 0, f"{name} was written empty")
                self.assertEqual(table.shape[1], 4)

    def test_the_written_junctions_table_holds_the_basis_trajectories(self) -> None:
        """The legacy filename says 'junctions'; the content is bases."""
        from branch.track.config import TrackConfig
        from branch.track.contracts import LabelProfile
        from branch.track.artifacts.serialization import read_track_table
        from branch.track.pipeline import track_sequence

        self.assertEqual(self._track()[0], 0)
        expected = track_sequence(build("soma_marked_y"),
                                  TrackConfig(label_profile=LabelProfile.SOMA_MARKED))
        np.testing.assert_array_equal(read_track_table(self.output / "junctions.npz"),
                                      expected.track_table("basis"))
        np.testing.assert_array_equal(read_track_table(self.output / "tips.npz"),
                                      expected.track_table("tip"))

    def test_the_summary_reports_both_track_counts(self) -> None:
        code, out = self._track()
        summary = json.loads(out)
        self.assertEqual(code, 0)
        self.assertGreater(summary["basis_tracks"], 0)
        self.assertGreater(summary["tip_tracks"], 0)

    def test_rerunning_without_overwrite_is_refused(self) -> None:
        self.assertEqual(self._track()[0], 0)
        self.assertNotEqual(self._track()[0], 0)

    def test_overwrite_is_honoured(self) -> None:
        self.assertEqual(self._track()[0], 0)
        self.assertEqual(self._track("--overwrite")[0], 0)

    def test_a_malformed_frame_range_is_refused(self) -> None:
        code, _ = self._track("--frame-range", "nonsense")
        self.assertNotEqual(code, 0)

    def test_a_frame_range_is_honoured_and_recorded(self) -> None:
        code, _ = self._track("--frame-range", "0-2")
        self.assertEqual(code, 0)
        record = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(record["frame_range"], [0, 2])

    def test_the_three_provenance_flags_are_required(self) -> None:
        """argparse refuses these; TrackConfig.require_* is the library-level
        guard for callers who bypass the CLI."""
        for missing in ("--frame-interval-s", "--pixels-per-um", "--min-time-points"):
            argv = ["track", str(self.stack), "--output-dir", str(self.output),
                    "--frame-interval-s", "30", "--pixels-per-um", "16",
                    "--min-time-points", "3"]
            index = argv.index(missing)
            del argv[index:index + 2]
            with self.subTest(flag=missing):
                self.assertNotEqual(_run(argv)[0], 0)

    def test_a_missing_input_is_refused(self) -> None:
        code, _ = _run(["track", str(self.directory / "absent.tif"),
                        "--frame-interval-s", "30", "--pixels-per-um", "16",
                        "--min-time-points", "3", "--output-dir", str(self.output)])
        self.assertNotEqual(code, 0)

    def test_an_unknown_dataset_key_is_refused(self) -> None:
        code, _ = _run(["track", "some/relative.tif", "--dataset", "no_such_key",
                        "--frame-interval-s", "30", "--pixels-per-um", "16",
                        "--min-time-points", "3", "--output-dir", str(self.output)])
        self.assertNotEqual(code, 0)


class ReadmeAgreementTests(unittest.TestCase):
    """``src/branch/track/README.md`` is a *verified* operator guide.

    Only the parts a test can hold are held here -- the command list and the
    required flags -- because those are what rot first and what a reader copies
    straight out. The scientific caveats are prose and are checked by review.
    """

    README = (Path(__file__).resolve().parents[2]
              / "src" / "branch" / "track" / "README.md")

    def test_the_readme_exists_and_names_the_module(self) -> None:
        self.assertTrue(self.README.is_file())
        self.assertTrue(self.README.read_text(encoding="utf-8")
                        .startswith("# BRANCH-TRACK"))

    def test_the_readme_lists_exactly_the_implemented_subcommands(self) -> None:
        actions = [a for a in build_parser()._subparsers._group_actions
                   if hasattr(a, "choices")]
        implemented = sorted(actions[0].choices)
        text = self.README.read_text(encoding="utf-8")
        for name in implemented:
            with self.subTest(command=name):
                self.assertIn(f"python -m branch.track {name}", text)
        for absent in ("detect", "migrate"):
            with self.subTest(command=absent):
                self.assertNotIn(absent, implemented)
                self.assertIn(f"`{absent}`", text,
                              "an unimplemented command must be named as such")

    def test_the_readme_states_every_required_caveat(self) -> None:
        """Plan section G.7 lists what the README must say. A missing one is a
        reader publishing a number they were supposed to be warned about."""
        text = self.README.read_text(encoding="utf-8")
        for fragment in (
            "30",                       # the dt error factor
            "non-causal",               # the movie-wide rescale
            "legacy_to_graph_v0",       # why it is the default
            "contact_semantics",        # what is_contact means
            "CT and TF filter differently",
            "TrackCancelled",
            "PROVENANCE_UNKNOWN",
            "48",                       # the manuscript's 40 px vs the code's 48
        ):
            with self.subTest(caveat=fragment):
                self.assertIn(fragment, text)

    def test_the_readme_marks_the_three_required_flags(self) -> None:
        text = self.README.read_text(encoding="utf-8")
        for flag in ("--frame-interval-s", "--pixels-per-um", "--min-time-points"):
            with self.subTest(flag=flag):
                self.assertIn(flag, text)


class BranchArtifactTests(unittest.TestCase):
    """The M7 outputs, asserted **through the written files**.

    All three of the M6 defect's escape routes were tests that checked the
    in-memory result, so nothing here reads one.
    """

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)
        self.addCleanup(self._directory.cleanup)
        self.stack = self.directory / "skel_stack.tif"
        tifffile.imwrite(str(self.stack), build("soma_marked_y"),
                         photometric="minisblack")
        self.output = self.directory / "out"
        code, self.summary = _run(
            ["track", str(self.stack), "--frame-interval-s", "30",
             "--pixels-per-um", "16", "--min-time-points", "3",
             "--output-dir", str(self.output)])
        self.assertEqual(code, 0, self.summary)

    def test_both_track_tables_survive_alongside_the_rendered_stacks(self) -> None:
        """`tips.npz` and `tips.tif` differ only in extension. Keying the writer
        plan on the stem wrote the table to the TIFF's name and then overwrote
        it, so `tips.npz` never appeared at all."""
        from branch.track.artifacts.serialization import read_track_table

        for name in ("tips.npz", "junctions.npz"):
            with self.subTest(artifact=name):
                self.assertEqual(read_track_table(self.output / name).shape[1], 4)
                self.assertGreater(read_track_table(self.output / name).shape[0], 0)

    def test_the_rendered_stacks_carry_the_packaged_dtypes(self) -> None:
        for name, dtype in (("tips.tif", "int32"), ("roots.tif", "int32"),
                            ("tracked_trajectories.tif", "uint16")):
            with self.subTest(artifact=name):
                path = self.output / name
                self.assertTrue(path.is_file())
                with tifffile.TiffFile(str(path)) as handle:
                    self.assertEqual(str(handle.series[0].dtype), dtype)

    def test_every_branch_gets_a_numbered_directory_with_all_three_files(self) -> None:
        directories = sorted(p for p in (self.output / "branches").iterdir()
                             if p.name.isdigit())
        self.assertEqual([p.name for p in directories],
                         [str(i) for i in range(len(directories))])
        for directory in directories:
            with self.subTest(branch=directory.name):
                for name in ("length_over_time.npz", "length_over_time.csv",
                             "skel_mask.tif"):
                    self.assertTrue((directory / name).is_file())

    def test_the_csv_has_the_five_historical_columns_and_crlf(self) -> None:
        """Declared column-compatible in plan section A.8, and the packaged
        files carry CRLF because pandas wrote them on Windows."""
        raw = (self.output / "branches" / "0" / "length_over_time.csv").read_bytes()
        self.assertTrue(raw.startswith(b"time,length,angle,surrounding,is_contact\r\n"))
        self.assertNotIn(b"\n\n", raw)
        rows = raw.decode("utf-8").strip().split("\r\n")
        self.assertGreater(len(rows), 1)
        for row in rows[1:]:
            self.assertEqual(len(row.split(",")), 5)

    def test_the_csv_and_the_npz_agree(self) -> None:
        directory = self.output / "branches" / "0"
        with np.load(str(directory / "length_over_time.npz")) as payload:
            length, angle = payload["length"], payload["angle"]
        # Read bytes: read_text applies universal-newline translation, which
        # would hide the CRLF the file actually carries.
        text = (directory / "length_over_time.csv").read_bytes().decode("utf-8")
        parsed = [line.split(",") for line in text.strip().split("\r\n")[1:]]
        self.assertEqual(len(parsed), length.shape[0])
        for i, row in enumerate(parsed):
            self.assertAlmostEqual(float(row[0]), length[i, 0], places=12)
            self.assertAlmostEqual(float(row[1]), length[i, 1], places=12)
            self.assertAlmostEqual(float(row[2]), angle[i], places=12)

    def test_the_manifest_hashes_every_artifact_including_the_branches(self) -> None:
        from branch.track.artifacts.serialization import sha256_file

        record = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        outputs = record["outputs"]
        for name in ("tips", "junctions", "tips.tif", "roots.tif",
                     "tracked_trajectories.tif",
                     "branches/0/length_over_time.csv", "branches/0/skel_mask.tif"):
            with self.subTest(output=name):
                self.assertIn(name, outputs)
                path = self.output / outputs[name]["path"]
                self.assertTrue(path.is_file())
                self.assertEqual(outputs[name]["sha256"], sha256_file(path))

    def test_the_run_record_states_the_resolved_scale(self) -> None:
        record = json.loads((self.output / "run.json").read_text(encoding="utf-8"))
        self.assertTrue(record["length_series"])
        self.assertEqual(record["pixels_per_um"], 16.0)
        self.assertEqual(record["frame_interval_s"], 30.0)
        self.assertEqual(record["min_time_points"], 3)
        self.assertEqual(record["branch_sort_kind"], "quicksort")
        self.assertTrue(record["trajectory_mask_gated"])

    def test_no_branches_writes_the_tables_and_nothing_else(self) -> None:
        """The reference's ``--do_not_do_branch``."""
        output = self.directory / "plain"
        code, summary = _run(
            ["track", str(self.stack), "--frame-interval-s", "30",
             "--pixels-per-um", "16", "--min-time-points", "3",
             "--no-branches", "--output-dir", str(output)])
        self.assertEqual(code, 0, summary)
        self.assertTrue((output / "tips.npz").is_file())
        self.assertFalse((output / "tracked_trajectories.tif").exists())
        self.assertFalse((output / "branches").exists())
        record = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertFalse(record["branches_reconstructed"])
        self.assertFalse(record["length_series"])

    def test_legacy_filenames_writes_the_alias_beside_the_canonical_name(self) -> None:
        output = self.directory / "legacy"
        code, summary = _run(
            ["track", str(self.stack), "--frame-interval-s", "30",
             "--pixels-per-um", "16", "--min-time-points", "3",
             "--legacy-filenames", "--output-dir", str(output)])
        self.assertEqual(code, 0, summary)
        canonical = output / "tracked_trajectories.tif"
        alias = output / "flowtrack_tracked_trajectories.tif"
        self.assertTrue(alias.is_file())
        self.assertEqual(canonical.read_bytes(), alias.read_bytes())

    def test_two_runs_write_byte_identical_artifacts(self) -> None:
        second = self.directory / "again"
        code, _ = _run(["track", str(self.stack), "--frame-interval-s", "30",
                        "--pixels-per-um", "16", "--min-time-points", "3",
                        "--output-dir", str(second)])
        self.assertEqual(code, 0)
        for path in sorted(self.output.rglob("*")):
            if not path.is_file() or path.name == "run.json":
                continue  # run.json embeds its own output paths
            with self.subTest(artifact=path.name):
                twin = second / path.relative_to(self.output)
                self.assertEqual(path.read_bytes(), twin.read_bytes())


class RenderCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)
        self.addCleanup(self._directory.cleanup)
        self.stack = self.directory / "skel_stack.tif"
        tifffile.imwrite(str(self.stack), build("soma_marked_y"),
                         photometric="minisblack")
        self.tracked = self.directory / "tracked"
        code, _ = _run(["track", str(self.stack), "--frame-interval-s", "30",
                        "--pixels-per-um", "16", "--min-time-points", "3",
                        "--output-dir", str(self.tracked)])
        self.assertEqual(code, 0)
        self.output = self.directory / "rendered"

    def _render(self, *extra):
        return _run(["render", str(self.stack), "--result", str(self.tracked),
                     "--output-dir", str(self.output), *extra])

    def test_render_redraws_the_three_stacks(self) -> None:
        code, out = self._render()
        self.assertEqual(code, 0, out)
        for name in ("tips.tif", "roots.tif", "tracked_trajectories.tif"):
            with self.subTest(artifact=name):
                self.assertTrue((self.output / name).is_file())

    def test_the_stub_stacks_match_the_tracked_run_exactly(self) -> None:
        """They come from the same code path, so a difference would mean the
        rebuilt graphs are not the ones that were tracked."""
        self.assertEqual(self._render()[0], 0)
        for name in ("tips.tif", "roots.tif"):
            with self.subTest(artifact=name):
                self.assertEqual((self.output / name).read_bytes(),
                                 (self.tracked / name).read_bytes())

    def test_rendering_is_ungated_by_default_and_says_so(self) -> None:
        code, out = self._render()
        self.assertEqual(code, 0)
        self.assertFalse(json.loads(out)["trajectory_mask_gated"])

    def test_min_time_points_reproduces_the_gated_artifact(self) -> None:
        code, out = self._render("--min-time-points", "3")
        self.assertEqual(code, 0, out)
        self.assertTrue(json.loads(out)["trajectory_mask_gated"])
        self.assertEqual((self.output / "tracked_trajectories.tif").read_bytes(),
                         (self.tracked / "tracked_trajectories.tif").read_bytes())

    def test_rerendering_without_overwrite_is_refused(self) -> None:
        self.assertEqual(self._render()[0], 0)
        self.assertNotEqual(self._render()[0], 0)

    def test_a_missing_result_is_refused(self) -> None:
        code, _ = _run(["render", str(self.stack),
                        "--result", str(self.directory / "absent"),
                        "--output-dir", str(self.output)])
        self.assertNotEqual(code, 0)


class EvaluateCommandTests(unittest.TestCase):
    """``evaluate`` loads no model and takes N predictions from the start."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.directory = Path(self._directory.name)
        self.addCleanup(self._directory.cleanup)

        # A tip-identity ground truth: two branches with distinct ids.
        stack = np.zeros((4, 40, 40), dtype=np.uint16)
        for t in range(4):
            stack[t, 10, 5:20 + t] = 7
            stack[t, 15:26, 30] = 12
        self.truth = self.directory / "tip_id.tif"
        tifffile.imwrite(str(self.truth), stack, photometric="minisblack")

        from branch.track.reporting.evaluation import generate_ground_truth_tracks
        from branch.track.artifacts.serialization import write_track_table

        table = generate_ground_truth_tracks(stack)
        self.perfect = self.directory / "perfect.npz"
        write_track_table(self.perfect, table)

        broken = table.copy()
        broken[broken[:, 1] >= 2, 0] += 100     # split every track halfway
        self.broken = self.directory / "broken.npz"
        write_track_table(self.broken, broken)

    def _evaluate(self, *extra):
        return _run(["evaluate", "--ground-truth", str(self.truth), *extra])

    def test_a_perfect_prediction_scores_one(self) -> None:
        code, out = self._evaluate("--prediction", f"flowtrack={self.perfect}",
                                   "--min-track-length", "2")
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertEqual(report["metrics"]["flowtrack"]["link"]["f1"], 1.0)
        self.assertEqual(report["metrics"]["flowtrack"]["complete_track"]["CT"], 1.0)

    def test_two_predictions_are_scored_in_one_run(self) -> None:
        """The reference discovers two predictions per movie, so a single-source
        interface could not express the comparison."""
        code, out = self._evaluate("--prediction", f"flowtrack={self.perfect}",
                                   "--prediction", f"utrack={self.broken}",
                                   "--min-track-length", "2")
        self.assertEqual(code, 0, out)
        report = json.loads(out)
        self.assertEqual(sorted(report["metrics"]), ["flowtrack", "utrack"])
        self.assertEqual(report["metrics"]["flowtrack"]["link"]["f1"], 1.0)
        self.assertLess(report["metrics"]["utrack"]["link"]["f1"], 1.0)

    def test_each_prediction_carries_its_own_provenance(self) -> None:
        code, out = self._evaluate("--prediction", f"flowtrack={self.perfect}",
                                   "--prediction", f"utrack={self.broken}")
        self.assertEqual(code, 0, out)
        provenance = json.loads(out)["predictions"]
        self.assertNotEqual(provenance["flowtrack"]["sha256"],
                            provenance["utrack"]["sha256"])
        for entry in provenance.values():
            self.assertEqual(entry["kind"], "track_table")
            self.assertIsNone(entry["graph_builder"])
            self.assertEqual(len(entry["sha256"]), 64)

    def test_a_prediction_supplied_as_a_stack_records_its_builder(self) -> None:
        """Only a stack builds a graph, so only a stack has a builder to name."""
        code, out = self._evaluate("--prediction", f"simulated={self.truth}",
                                   "--prediction-builder",
                                   "simulated=legacy_to_graph_v0")
        self.assertEqual(code, 0, out)
        entry = json.loads(out)["predictions"]["simulated"]
        self.assertEqual(entry["kind"], "tip_identity_stack")
        self.assertEqual(entry["graph_builder"], "legacy_to_graph_v0")

    def test_the_report_states_both_filter_conventions(self) -> None:
        """A reader must not have to know that CT and TF filter differently."""
        code, out = self._evaluate("--prediction", f"a={self.perfect}")
        conventions = json.loads(out)["filter_conventions"]
        self.assertIn(">=", conventions["complete_track"])
        self.assertIn(">", conventions["fraction"])
        self.assertIn("not filtered", conventions["fraction"])

    def test_the_report_is_written_when_asked(self) -> None:
        target = self.directory / "metrics.json"
        code, _ = self._evaluate("--prediction", f"a={self.perfect}",
                                 "--output", str(target))
        self.assertEqual(code, 0)
        report = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(report["schema_version"], "branch.track.metrics/v1")

    def test_a_prediction_without_a_label_is_refused(self) -> None:
        code, _ = self._evaluate("--prediction", str(self.perfect))
        self.assertNotEqual(code, 0)

    def test_a_repeated_label_is_refused(self) -> None:
        code, _ = self._evaluate("--prediction", f"a={self.perfect}",
                                 "--prediction", f"a={self.broken}")
        self.assertNotEqual(code, 0)

    def test_a_builder_for_an_unknown_label_is_refused(self) -> None:
        code, _ = self._evaluate("--prediction", f"a={self.perfect}",
                                 "--prediction-builder", "b=legacy_to_graph_v0")
        self.assertNotEqual(code, 0)

    def test_at_least_one_prediction_is_required(self) -> None:
        code, _ = _run(["evaluate", "--ground-truth", str(self.truth)])
        self.assertNotEqual(code, 0)

    def test_a_missing_prediction_file_is_refused(self) -> None:
        code, _ = self._evaluate("--prediction", f"a={self.directory / 'absent.npz'}")
        self.assertNotEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
