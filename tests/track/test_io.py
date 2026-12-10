"""Atomic writes, hashes, and the legacy-compatible layouts."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from branch.track.contracts import (
    Detection,
    Link,
    Observation,
    SequenceMetadata,
    TrackResult,
    TrackedBranch,
    Trajectory,
)
from branch.track.artifacts.serialization import (
    LABEL_DTYPE,
    TrackIOError,
    read_label_stack,
    read_track_result,
    read_track_table,
    result_from_payload,
    result_payload,
    sha256_file,
    write_label_stack,
    write_track_result,
    write_track_table,
)


def _result(frames=3):
    return TrackResult(
        metadata=SequenceMetadata(sequence_id="fixture", frame_indices=list(range(frames))),
        detections=[Detection(frame=0, index=0, kind="basis", node=(4, 5),
                              edge_target=(6, 7), angle=0.5)],
        links=[Link(frame=0, source_index=0, target_index=0, kind="basis",
                    cost=1.5, second_best_local_cost=2.0, gated_out=3)],
        # kind="basis", not "junction". The pipeline emits only "tip" and
        # "basis"; a fixture inventing "junction" is what let the writer ask for
        # an empty table and no test notice.
        trajectories=[
            Trajectory(track_id=0, kind="tip",
                       observations=[Observation(frame=f, detection_index=0,
                                                 row=1.0 + f, column=2.0)
                                     for f in range(frames)]),
            Trajectory(track_id=1, kind="basis",
                       observations=[Observation(frame=0, detection_index=0,
                                                 row=4.0, column=5.0)]),
        ],
        branches=[TrackedBranch(tip_track_id=0, frames=[0, 2], length_um=[1.0, 2.0])],
        run={"graph_builder": "legacy_to_graph_v0", "detection_order": "reference_insertion_v0"},
    )


class TrackTableTests(unittest.TestCase):
    def test_round_trip_preserves_layout_and_dtype(self) -> None:
        table = np.array([[0.0, 0.0, 3.0, 4.0], [0.0, 1.0, 3.5, 4.5]])
        with tempfile.TemporaryDirectory() as directory:
            path = write_track_table(Path(directory) / "tips.npz", table)
            restored = read_track_table(path)
        np.testing.assert_array_equal(restored, table)
        self.assertEqual(restored.dtype, np.float64)

    def test_the_array_is_named_track_as_the_legacy_readers_expect(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_track_table(Path(directory) / "tips.npz", np.zeros((1, 4)))
            with np.load(str(path)) as payload:
                self.assertEqual(sorted(payload.files), ["track"])

    def test_a_wrong_column_count_is_rejected_on_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TrackIOError, r"\(N, 4\)"):
                write_track_table(Path(directory) / "bad.npz", np.zeros((2, 3)))

    def test_an_npz_without_a_track_array_names_what_it_found(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.npz"
            np.savez(str(path), tracks=np.zeros((1, 4)))
            with self.assertRaisesRegex(TrackIOError, "tracks"):
                read_track_table(path)

    def test_a_missing_file_is_named(self) -> None:
        with self.assertRaisesRegex(TrackIOError, "was not found"):
            read_track_table("no/such/tips.npz")


class LabelStackTests(unittest.TestCase):
    def test_label_stacks_are_written_as_int32(self) -> None:
        """The reference used dtype=int, which is int32 on Windows and int64 on
        Linux; the packaged files are int32, so the width must be explicit."""
        stack = np.arange(2 * 3 * 4, dtype=np.uint16).reshape(2, 3, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = write_label_stack(Path(directory) / "tips.tif", stack)
            restored = read_label_stack(path)
        self.assertEqual(restored.dtype, LABEL_DTYPE)
        np.testing.assert_array_equal(restored, stack)

    def test_a_float_stack_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TrackIOError, "integer"):
                write_label_stack(Path(directory) / "x.tif",
                                  np.zeros((2, 2, 2), dtype=np.float32))

    def test_negative_labels_are_rejected(self) -> None:
        stack = np.zeros((2, 2, 2), dtype=np.int32)
        stack[0, 0, 0] = -1
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TrackIOError, "non-negative"):
                write_label_stack(Path(directory) / "x.tif", stack)

    def test_a_narrow_stack_is_not_mistaken_for_rgb(self) -> None:
        """Without an explicit photometric, tifffile reads a trailing axis of 3
        or 4 as colour samples, so a narrow label stack would round-trip with
        the wrong shape purely because of its width."""
        for width in (3, 4):
            with self.subTest(width=width):
                stack = np.arange(2 * 5 * width, dtype=np.int32).reshape(2, 5, width)
                with tempfile.TemporaryDirectory() as directory:
                    path = write_label_stack(Path(directory) / "narrow.tif", stack)
                    restored = read_label_stack(path)
                self.assertEqual(restored.shape, stack.shape)
                np.testing.assert_array_equal(restored, stack)

    def test_a_two_dimensional_stack_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TrackIOError, "time, row, column"):
                write_label_stack(Path(directory) / "x.tif", np.zeros((4, 4), dtype=np.int32))


class ResultPayloadTests(unittest.TestCase):
    def test_round_trip_through_the_payload(self) -> None:
        original = _result()
        restored = result_from_payload(result_payload(original))
        self.assertEqual(result_payload(restored), result_payload(original))

    def test_every_section_carries_its_schema_version(self) -> None:
        payload = result_payload(_result())
        for section in ("detections", "links", "trajectories", "branches", "run"):
            with self.subTest(section=section):
                self.assertTrue(payload[section]["schema_version"].startswith("branch.track."))

    def test_a_missing_section_is_named(self) -> None:
        payload = result_payload(_result())
        del payload["links"]
        with self.assertRaisesRegex(TrackIOError, "links"):
            result_from_payload(payload)

    def test_the_payload_is_json_serialisable(self) -> None:
        json.dumps(result_payload(_result()))


class WriteResultTests(unittest.TestCase):
    def test_writes_the_four_canonical_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            written = write_track_result(directory, _result())
        self.assertEqual(sorted(written), ["junctions", "result", "run", "tips"])

    def test_legacy_filenames_refuses_rather_than_silently_doing_nothing(self) -> None:
        """The only aliased artifact is the trajectory stack, so asking for the
        alias without supplying the rasters cannot be honoured. It used to
        accept the flag and write no alias at all."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(TrackIOError, "nothing to alias"):
                write_track_result(directory, _result(), legacy_filenames=True)

    def test_run_json_records_a_hash_for_every_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            written = write_track_result(directory, _result())
            run = json.loads(Path(written["run"]).read_text(encoding="utf-8"))
            for name in ("tips", "junctions", "result"):
                with self.subTest(output=name):
                    digest = run["outputs"][name]["sha256"]
                    self.assertEqual(len(digest), 64)
                    self.assertEqual(digest, sha256_file(written[name]))

    def test_rewriting_without_overwrite_is_refused_and_names_the_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            write_track_result(directory, _result())
            with self.assertRaisesRegex(TrackIOError, "refusing to overwrite"):
                write_track_result(directory, _result())

    def test_overwrite_is_honoured_when_asked_for(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            write_track_result(directory, _result())
            write_track_result(directory, _result(), overwrite=True)

    def test_the_result_reads_back(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            write_track_result(directory, _result())
            restored = read_track_result(directory)
        self.assertEqual(len(restored.trajectories), 2)
        self.assertEqual(restored.metadata.sequence_id, "fixture")

    def test_the_written_tips_table_matches_the_result(self) -> None:
        result = _result()
        with tempfile.TemporaryDirectory() as directory:
            written = write_track_result(directory, result)
            table = read_track_table(written["tips"])
        np.testing.assert_array_equal(table, result.track_table("tip"))

    def test_a_failed_write_leaves_no_partial_file(self) -> None:
        """Atomicity: the temporary must not survive under the final name."""
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "tips.npz"
            with self.assertRaises(TrackIOError):
                write_track_table(target, np.zeros((2, 9)))
            self.assertFalse(target.exists())
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), [])


class WriterPipelineContractTests(unittest.TestCase):
    """The writer may only ask for kinds the pipeline actually produces.

    `write_track_result` once asked for `track_table("junction")`, which the
    pipeline never emits, so `junctions.npz` was written with 0 rows over a
    packaged 1,999. Four test layers missed it, including a fixture that
    fabricated the missing kind. These two tests close that gap at the boundary
    rather than at any one call site.
    """

    def test_every_written_kind_is_one_the_pipeline_emits(self) -> None:
        from branch.track.config import TrackConfig
        from branch.track.contracts import LabelProfile
        from branch.track.artifacts.serialization import ARTIFACT_TABLE_KINDS
        from branch.track.pipeline import track_sequence

        from tests.track.fixtures import build

        produced = {t.kind for t in track_sequence(
            build("binary_y"), TrackConfig(label_profile=LabelProfile.BINARY)).trajectories}
        self.assertTrue(
            set(ARTIFACT_TABLE_KINDS.values()) <= produced,
            f"the writer asks for {sorted(set(ARTIFACT_TABLE_KINDS.values()) - produced)}, "
            f"which the pipeline never produces (it emits {sorted(produced)})")

    def test_written_tables_are_non_empty_for_real_pipeline_output(self) -> None:
        """Reads the files back from disk, not the in-memory result."""
        from branch.track.config import TrackConfig
        from branch.track.contracts import LabelProfile
        from branch.track.pipeline import track_sequence

        from tests.track.fixtures import build

        result = track_sequence(build("binary_y"),
                                TrackConfig(label_profile=LabelProfile.BINARY))
        with tempfile.TemporaryDirectory() as directory:
            written = write_track_result(directory, result)
            for name, kind in (("tips", "tip"), ("junctions", "basis")):
                with self.subTest(artifact=name):
                    on_disk = read_track_table(written[name])
                    self.assertGreater(on_disk.shape[0], 0,
                                       f"{name}.npz was written empty")
                    np.testing.assert_array_equal(on_disk, result.track_table(kind))


if __name__ == "__main__":
    unittest.main()
