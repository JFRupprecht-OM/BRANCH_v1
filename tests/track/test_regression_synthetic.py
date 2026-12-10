"""The portable regression path: synthetic input, no ``data/``, never skips.

This is the guarantee that a clean clone can verify Branch.Track. Every input is
generated in code by ``fixtures.py``, every expectation is a committed golden,
and nothing here touches the catalog -- so it passes with ``VALIDATION_DATA_ROOT``
pointing at an empty directory.

``CLAUDE.md`` warns that a green run does not mean the data-backed paths ran.
This module is the other half of that: it must *never* skip, so a green run here
always means something.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from branch.track.config import TrackConfig
from branch.track.contracts import LabelProfile
from branch.track.artifacts.serialization import (
    read_track_result,
    read_track_table,
    write_track_result,
)
from branch.track.matching.linking import LinkingError
from branch.track.pipeline import TrackCancelled, track_sequence
from branch.track.analysis.trajectories import identity_partition

from tests.track.fixtures import build
from tests.track.test_graphs import PROFILES

DATA = Path(__file__).resolve().parent / "data"

#: Fixtures the reference could track end to end, so a golden exists.
#:
#: M9 added the eleven section E.3 difficult cases. They are here rather than
#: only in ``test_ambiguity`` because the reference tracked every one of them,
#: so each extends the **byte-for-byte** comparison rather than only checking
#: that this port does something sensible.
TRACKABLE = ["binary_y", "soma_marked_y", "contact_closed_loop",
             "two_bases_one_junction", "dropped_middle_frame",
             "noisy_edges", "spurious_spur", "close_tips", "abrupt_motion",
             "two_frame_tip", "full_retraction", "boundary_tips",
             "topology_change", "isolated_loop", "junctionless_frame",
             "equal_lifetime_branches"]


def run(name):
    return track_sequence(build(name), TrackConfig(label_profile=PROFILES[name][0]))


def golden(name):
    with np.load(str(DATA / f"{name}.npz")) as payload:
        return {key: payload[key] for key in payload.files}


class ReferenceAgreementTests(unittest.TestCase):
    def test_every_trackable_fixture_matches_the_reference_byte_for_byte(self) -> None:
        for name in TRACKABLE:
            expected = golden(name)
            with self.subTest(fixture=name):
                result = run(name)
                np.testing.assert_array_equal(result.track_table("tip"),
                                              expected["tips_npz"])
                np.testing.assert_array_equal(result.track_table("basis"),
                                              expected["junctions_npz"])

    def test_track_counts_match_the_reference(self) -> None:
        for name in TRACKABLE:
            payload = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
            with self.subTest(fixture=name):
                result = run(name)
                self.assertEqual(
                    len({t.track_id for t in result.trajectories if t.kind == "tip"}),
                    payload["tip_track_count"])
                self.assertEqual(
                    len({t.track_id for t in result.trajectories if t.kind == "basis"}),
                    payload["basis_track_count"])


class DeterminismTests(unittest.TestCase):
    def test_two_runs_agree_exactly(self) -> None:
        for name in TRACKABLE:
            with self.subTest(fixture=name):
                np.testing.assert_array_equal(run(name).track_table("tip"),
                                              run(name).track_table("tip"))

    def test_two_runs_write_byte_identical_files(self) -> None:
        """**Every** written artifact, not just the tables.

        Hashing tips.npz alone once hid a stopwatch reading inside result.json,
        which made the manifest differ on every run while the data matched.
        """
        digests = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as directory:
                written = write_track_result(directory, run("binary_y"))
                digests.append({name: Path(path).read_bytes()
                                for name, path in written.items()})
        for name in sorted(digests[0]):
            with self.subTest(output=name):
                self.assertEqual(digests[0][name], digests[1][name])

    def test_the_run_record_carries_no_timing(self) -> None:
        """A manifest asserting byte-identical runs cannot embed a timer."""
        record = run("binary_y").run
        self.assertNotIn("elapsed_s", record)
        # Parenthesised: `A or (B and C)` made this inert, so it asserted less
        # than it read. No run-record key may look like a clock.
        suspicious = [k for k in record
                      if ("elapsed" in k.lower() or "duration" in k.lower()
                          or "timestamp" in k.lower())]
        self.assertEqual(suspicious, [])


class RoundTripTests(unittest.TestCase):
    def test_a_written_result_reads_back_unchanged(self) -> None:
        result = run("soma_marked_y")
        with tempfile.TemporaryDirectory() as directory:
            write_track_result(directory, result)
            restored = read_track_result(directory)
            table = read_track_table(Path(directory) / "tips.npz")
        self.assertEqual(len(restored.trajectories), len(result.trajectories))
        np.testing.assert_array_equal(table, result.track_table("tip"))

    #: Every field plan section G.5 specifies for branch.track.run/v1. Asserted
    #: by name rather than as a subset: a presence check on seven of them let
    #: `inputs` and `versions["branch"]` go missing unnoticed.
    RUN_V1_FIELDS = (
        "schema_version", "config", "label_profile", "contact_semantics",
        "has_contact", "graph_builder", "mask2nx_cycle_removal", "detection_order",
        "branch_sort_kind", "frame_range", "cost_rescale", "inputs", "outputs",
        "versions", "sequence_id", "frame_indices", "detection_counts",
        "mapped_bases_per_pair", "tied_decisions", "frames_available",
    )

    def test_run_json_records_every_contracted_field(self) -> None:
        result = run("binary_y")
        with tempfile.TemporaryDirectory() as directory:
            written = write_track_result(directory, result)
            run_record = json.loads(Path(written["run"]).read_text(encoding="utf-8"))
        for key in self.RUN_V1_FIELDS:
            with self.subTest(field=key):
                self.assertIn(key, run_record)
        self.assertIn("basis", run_record["cost_rescale"])

    def test_the_manifest_records_the_port_version_not_only_its_libraries(self) -> None:
        """A run manifest that cannot say which branch produced it is not a
        reproducibility record."""
        record = run("binary_y").run
        for library in ("branch", "networkx", "skan", "numpy", "python"):
            with self.subTest(library=library):
                self.assertIn(library, record["versions"])

    def test_the_manifest_hashes_its_input_when_one_is_known(self) -> None:
        from branch.track.contracts import SequenceMetadata
        from branch.track.pipeline import track_sequence

        stack = build("binary_y")
        metadata = SequenceMetadata(
            sequence_id="probe", frame_indices=list(range(stack.shape[0])),
            source_uri="/somewhere/skel_stack.tif", input_sha256="0" * 64)
        record = track_sequence(stack, TrackConfig(label_profile=LabelProfile.BINARY),
                                metadata).run
        self.assertEqual(record["inputs"],
                         [{"path": "/somewhere/skel_stack.tif", "sha256": "0" * 64}])

    def test_an_in_memory_run_records_no_input(self) -> None:
        """Empty, not absent: the field is contracted even when there is no file."""
        self.assertEqual(run("binary_y").run["inputs"], [])


class FrameRangeTests(unittest.TestCase):
    def test_a_range_is_recorded_because_it_changes_the_answer(self) -> None:
        """The cost rescale spans the whole movie, so a shorter range rescales
        differently. Recording it is what makes two runs comparable or not."""
        result = track_sequence(build("binary_y"),
                                TrackConfig(label_profile=LabelProfile.BINARY),
                                frame_range=(0, 2))
        self.assertEqual(result.run["frame_range"], [0, 2])
        self.assertEqual(result.run["frames_available"], 4)
        self.assertEqual(len(result.metadata.frame_indices), 3)

    def test_the_frame_column_is_local_while_frame_indices_are_absolute(self) -> None:
        """Pinned before M7 inherits it: the length series builds its time axis
        from the frame column, so a silent change of origin becomes a published
        axis error."""
        result = track_sequence(build("binary_y"),
                                TrackConfig(label_profile=LabelProfile.BINARY),
                                frame_range=(1, 3))
        table = result.track_table("tip")
        self.assertEqual(sorted(set(table[:, 1].astype(int))), [0, 1, 2])
        self.assertEqual(list(result.metadata.frame_indices), [1, 2, 3])
        for trajectory in result.trajectories:
            for observation in trajectory.observations:
                self.assertLess(observation.frame, 3)

    def test_an_out_of_bounds_range_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "outside the movie"):
            track_sequence(build("binary_y"),
                           TrackConfig(label_profile=LabelProfile.BINARY),
                           frame_range=(0, 99))


class FailureTests(unittest.TestCase):
    def test_a_degenerate_movie_is_refused_with_an_explanation(self) -> None:
        for name in ("root_ring", "degenerate_rescale"):
            with self.subTest(fixture=name), self.assertRaises(LinkingError):
                run(name)

    def test_a_single_frame_movie_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two frames"):
            track_sequence(build("single_frame"),
                           TrackConfig(label_profile=LabelProfile.BINARY))

    def test_an_empty_frame_no_longer_crashes_graph_construction(self) -> None:
        """The reference dies inside skan with 'index pointer size (0) should be
        (1)'. The port builds an empty graph for that frame instead, so the run
        reaches a failure it can explain rather than one from scipy sparse."""
        from branch.track.graph.construction import build_graphs

        graphs = build_graphs(build("empty_frame"),
                              TrackConfig(label_profile=LabelProfile.BINARY))
        self.assertEqual(graphs[1].number_of_nodes(), 0)
        self.assertGreater(graphs[0].number_of_nodes(), 0)

    def test_an_empty_frame_severs_the_movie_and_says_so(self) -> None:
        """With frame 1 empty, both frame pairs have an empty side, so no
        candidate link exists anywhere and the rescale has nothing to work
        with. Refusing is right -- the alternative is a movie of pure births
        and deaths presented as a result."""
        with self.assertRaises(LinkingError) as caught:
            track_sequence(build("empty_frame"),
                           TrackConfig(label_profile=LabelProfile.BINARY))
        self.assertIn("no admissible link", str(caught.exception))


class CancellationTests(unittest.TestCase):
    def test_cancelling_raises_and_returns_nothing(self) -> None:
        calls = {"n": 0}

        def cancel():
            calls["n"] += 1
            return calls["n"] > 2

        with self.assertRaises(TrackCancelled):
            track_sequence(build("binary_y"),
                           TrackConfig(label_profile=LabelProfile.BINARY),
                           should_cancel=cancel)

    def test_progress_reports_named_stages(self) -> None:
        seen = []
        track_sequence(build("binary_y"), TrackConfig(label_profile=LabelProfile.BINARY),
                       progress=lambda event: seen.append(event["stage"]))
        self.assertIn("graphs", seen)
        self.assertIn("tip_linking", seen)
        for event in seen:
            self.assertIsInstance(event, str)


class PartitionTests(unittest.TestCase):
    def test_the_partition_helper_agrees_with_the_reference_tables(self) -> None:
        """M6's hard gate is structural, so the helper it uses must be right."""
        for name in TRACKABLE:
            with self.subTest(fixture=name):
                self.assertEqual(identity_partition(run(name).track_table("tip")),
                                 identity_partition(golden(name)["tips_npz"]))


if __name__ == "__main__":
    unittest.main()
