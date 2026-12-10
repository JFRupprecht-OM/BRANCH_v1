"""BRANCH.TOT worker contracts, without napari or Qt.

The three stage generators are replaced by deterministic fakes that keep their
protocols (``SegTrackProgress`` for SEG + TRACK, ``ProgressRecord`` for the rest,
the same result classes), so these pin what TOT adds: the stage order, SEG
running once, one frame base for every stage, the picture's alignment, the
error and cancellation protocol napari's worker needs, and the saved format.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile

from branch.age.visualization import compose_age_membrane_rgb
from branch.presentation.overall_dynamics import contrast_transform
from branch_napari._core import ProgressRecord, sha256_file
from branch_napari._worker import (
    TOT_PICTURE_FILENAME,
    AgeRunResult,
    BudRunResult,
    CancellationToken,
    SegRunResult,
    SegTrackProgress,
    SegTrackRunResult,
    SegTrackStageError,
    TotInferenceCancelled,
    TotModelLoad,
    TotProgress,
    TotRunResult,
    TotStageError,
    load_tot_models_for_plugin,
    save_tot_run,
    tot_inference_steps,
)

OFFSET = 5
COUNT = 70  # 7 AGE planes, source frames 68..74
SHAPE = (24, 32)
ALL = ("SEG", "TRACK", "BUD", "AGE")


class _FakeCancelled(RuntimeError):
    """Stands in for the library's ``*Cancelled`` errors, all ``RuntimeError``."""


class _Tracks:
    def __init__(self, frame_indices):
        self._tables = {
            "tip": np.array([[7.0, 66.0, 18.0, 6.0]]),
            "basis": np.array([[2.0, 63.0, 6.0, 26.0]]),
        }
        self.run = {}
        self.metadata = SimpleNamespace(frame_indices=list(frame_indices))

    def track_table(self, kind):
        return self._tables[kind]


def _movie(count=COUNT):
    rng = np.random.default_rng(1030)
    return rng.integers(20, 200, size=(count,) + SHAPE, dtype=np.uint8)


def _seg_result(array, run_id):
    mask = np.zeros(array.shape, dtype=bool)
    mask[:, 8:20, 2:18] = True
    soma = np.zeros(array.shape, dtype=bool)
    soma[:, 1:3, 1:3] = True
    return SegRunResult(
        probability=mask.astype(np.float32),
        binary=mask,
        skeleton=mask.copy(),
        input_shape=tuple(array.shape),
        run_id=run_id,
        soma_probability=soma.astype(np.float32),
        soma_mask=soma,
    )


def _fakes(calls, *, bud_onset=None, fail=None, cancel=None):
    """Fake stage generators recording their keyword arguments in ``calls``."""

    def seg_track(**kwargs):
        calls.setdefault("seg_track", []).append(kwargs)
        array = np.asarray(kwargs["array"])
        offset, count = int(kwargs["frame_offset"]), int(array.shape[0])
        yield SegTrackProgress("SEG", ProgressRecord(1, count, "membrane and soma frame 1"))
        if cancel == "SEG":
            kwargs["token"].cancel()
            raise SegTrackStageError("SEG", _FakeCancelled("SEG inference cancelled"))
        seg = _seg_result(array, kwargs["run_id"])
        yield SegTrackProgress("SEG", ProgressRecord(count, count, "SEG complete"), seg_result=seg)
        yield SegTrackProgress("TRACK", ProgressRecord(0, count, "graphs: 0 of frames"))
        if fail == "TRACK":
            raise SegTrackStageError("TRACK", ValueError("linking failed"))
        tracks = _Tracks(range(offset, offset + count))
        tracks.run["frame_range"] = [offset, offset + count - 1]
        return SegTrackRunResult(seg, tracks, np.zeros(array.shape, np.uint8), kwargs["run_id"])

    def seg_only(**kwargs):
        calls.setdefault("seg_only", []).append(kwargs)
        array = np.asarray(kwargs["array"])
        yield ProgressRecord(1, array.shape[0], "membrane and soma frame 1")
        return _seg_result(array, kwargs["run_id"])

    def bud(**kwargs):
        calls.setdefault("bud", []).append(kwargs)
        frames, metadata = np.asarray(kwargs["frames"]), kwargs["metadata"]
        yield ProgressRecord(0, frames.shape[0] - 1, "0 of N frame pairs")
        if cancel == "BUD":
            kwargs["token"].cancel()
            raise _FakeCancelled("Historical BUD inference was cancelled")
        labels = np.zeros((frames.shape[0] - 1,) + SHAPE, dtype=np.uint32)
        labels[0, 2:5, 22:26] = 1
        onset = list(metadata.frame_indices)[66] if bud_onset is None else bud_onset
        event = SimpleNamespace(
            event_id="e1", onset_frame=int(onset), previous_frame=int(onset) - 1,
            extent_plane=0, extent_label=1,
        )
        result = SimpleNamespace(
            probability=np.zeros(labels.shape, np.float32), event_labels=labels,
            events=[event], metadata=metadata,
            run_manifest={"schema_version": "branch.bud.run/v1"}, warnings=["bud warning"],
        )
        # BudResult.events_payload, in BUD's own branch.bud.events/v1 shape.
        result.events_payload = lambda: {
            "schema_version": "branch.bud.events/v1",
            "sequence": {"frame_indices": [int(v) for v in metadata.frame_indices]},
            "events": [{
                "event_id": "e1", "onset_frame": int(onset), "previous_frame": int(onset) - 1,
                "centroid_rc": [3.0, 23.5], "bbox_rc": [2, 22, 5, 26], "area_px": 12,
            }],
            "warnings": ["bud warning"],
        }
        return BudRunResult(result, frames, kwargs["run_id"])

    def age(**kwargs):
        calls.setdefault("age", []).append(kwargs)
        frames, metadata = np.asarray(kwargs["frames"]), kwargs["metadata"]
        yield ProgressRecord(0, 1, "0 of 1 tile batches")
        if fail == "AGE":
            raise RuntimeError("CUDA out of memory")
        planes = frames.shape[0] - 63
        indices = np.asarray(metadata.frame_indices)
        result = SimpleNamespace(
            age_frames=np.full((planes,) + SHAPE, 20.0, np.float32),
            validity_mask=np.ones((planes,) + SHAPE, bool),
            confidence_map=np.ones((planes,) + SHAPE, np.float32),
            source_frame_indices=indices[63:],
            metadata=metadata,
            run_manifest={"schema_version": "branch.age.run/v1"},
            warnings=("age warning",),
        )
        return AgeRunResult(result, frames, kwargs["run_id"])

    return {
        "branch_napari._worker.seg_track_inference_steps": seg_track,
        "branch_napari._worker.seg_artifact_inference_steps": seg_only,
        "branch_napari._worker.bud_inference_steps": bud,
        "branch_napari._worker.age_inference_steps": age,
    }


def _models(*, seg=True, bud=True, age=True):
    membrane = SimpleNamespace(
        predictor=object(), metadata={"threshold": 0.3, "artifact_id": "seg"}, path=Path("membrane"),
    )
    soma = SimpleNamespace(predictor=object(), metadata={"artifact_id": "soma"}, path=Path("soma"))
    bud_config = SimpleNamespace(to_dict=lambda: {"postprocessing": {"probability_threshold": 0.5}})
    return TotModelLoad(
        seg=SimpleNamespace(membrane=membrane, soma=soma) if seg else None,
        bud=SimpleNamespace(
            predictor=object(), config=bud_config, runtime_kind="portable_historical",
            payload={"artifact_id": "bud"}, path=Path("bud"),
        ) if bud else None,
        age=SimpleNamespace(
            predictor=object(), config=SimpleNamespace(name="age config"),
            payload={"artifact_id": "age"}, path=Path("age"),
        ) if age else None,
        errors={} if (seg and bud and age) else {"AGE": "FileNotFoundError: not cached"},
    )


def _run(stages=ALL, *, models=None, token=None, fakes_kwargs=None, **overrides):
    """Drain a TOT run; return (result, records, exception, calls)."""
    calls: dict = {}
    whole = _movie(COUNT + OFFSET)
    arguments = dict(
        frames=whole[OFFSET:],
        contrast_frames=whole,
        models=_models() if models is None else models,
        stages=stages,
        sequence_id="clip",
        source_path=Path("clip.tif"),
        frame_offset=OFFSET,
        frames_available=COUNT + OFFSET,
        soma_history=whole[:OFFSET],
        frame_interval_s=60.0,
        input_sha256="0" * 64,
        token=token or CancellationToken(),
    )
    arguments.update(overrides)
    patches = [patch(name, value) for name, value in _fakes(calls, **(fakes_kwargs or {})).items()]
    patches.append(patch("branch_napari._worker.TOT_CANCEL_GRACE_SECONDS", 0.0))
    for item in patches:
        item.start()
    records = []
    try:
        generator = tot_inference_steps(**arguments)
        while True:
            try:
                records.append(next(generator))
            except StopIteration as stop:
                return stop.value, records, None, calls, whole
            except Exception as exc:  # noqa: BLE001 - the protocol under test
                return None, records, exc, calls, whole
    finally:
        for item in patches:
            item.stop()


class TotGeneratorTests(unittest.TestCase):
    def test_all_four_stages_run_in_order_with_one_progress_type_and_seg_once(self):
        result, records, error, calls, _ = _run()
        self.assertIsNone(error)
        self.assertTrue(all(isinstance(record, TotProgress) for record in records))
        order = []
        for record in records:
            if not order or order[-1] != record.stage:
                order.append(record.stage)
        self.assertEqual(order, ["SEG", "TRACK", "BUD", "AGE", "RENDER"])
        self.assertEqual(len(calls["seg_track"]), 1, "SEG runs once for TRACK and AGE")
        self.assertNotIn("seg_only", calls)
        self.assertEqual(result.stages, ALL)
        self.assertEqual(result.composite.shape, (COUNT - 63,) + SHAPE + (3,))
        self.assertEqual(result.composite.dtype, np.uint8)
        self.assertTrue(result.render_record["equals_render_s10_frames"])
        self.assertEqual(result.render_record["membrane_mask"]["threshold"], 0.3)

    def test_every_stage_gets_the_slice_and_one_frame_base(self):
        result, _, error, calls, whole = _run()
        self.assertIsNone(error)
        seg = calls["seg_track"][0]
        self.assertEqual(seg["array"].shape, (COUNT,) + SHAPE)
        np.testing.assert_array_equal(seg["soma_history"], whole[:OFFSET])
        self.assertEqual(seg["frame_offset"], OFFSET)
        self.assertEqual(seg["frames_available"], COUNT + OFFSET)
        self.assertEqual(seg["threshold"], 0.3, "the release-record threshold, not a control")
        bud = calls["bud"][0]
        age = calls["age"][0]
        expected = list(range(OFFSET, OFFSET + COUNT))
        self.assertEqual(list(bud["metadata"].frame_indices), expected)
        self.assertEqual(list(age["metadata"].frame_indices), expected)
        self.assertEqual(bud["runtime_kind"], "portable_historical")
        self.assertEqual(bud["artifact_metadata"], {"artifact_id": "bud"})
        self.assertIsNone(age["runtime"], "AGE runs its promoted default runtime")
        self.assertEqual(age["config"].name, "age config")
        self.assertEqual(bud["metadata"].frame_interval_s, 60.0)
        self.assertEqual(result.frame_indices, tuple(expected))
        self.assertEqual(result.frame_offset, OFFSET)

    def test_the_picture_is_age_on_the_seg_mask_of_the_whole_slice(self):
        result, _, error, _, whole = _run(stages=("SEG", "AGE"))
        self.assertIsNone(error)
        transform = contrast_transform(whole)
        frames = whole[OFFSET:]
        mask = result.seg.binary
        for index in range(result.composite.shape[0]):
            expected = compose_age_membrane_rgb(
                frames[63 + index], (transform.low, transform.high),
                result.age.result.age_frames[index], result.age.result.validity_mask[index],
                result.age.result.confidence_map[index], mask[63 + index],
            )
            np.testing.assert_array_equal(result.composite[index], expected)
        self.assertEqual(result.transform.low, transform.low, "contrast over the loaded movie")

    def test_seg_alone_uses_the_seg_generator_and_draws_every_frame(self):
        result, records, error, calls, _ = _run(stages=("SEG",))
        self.assertIsNone(error)
        self.assertNotIn("seg_track", calls)
        self.assertEqual(calls["seg_only"][0]["skeletonize"], True)
        self.assertEqual(calls["seg_only"][0]["threshold"], 0.3)
        self.assertEqual(result.composite.shape[0], COUNT)
        self.assertIsNone(result.track)
        self.assertEqual({record.stage for record in records}, {"SEG", "RENDER"})

    def test_bud_alone_needs_no_seg_model(self):
        result, _, error, calls, _ = _run(stages=("BUD",), models=_models(seg=False))
        self.assertIsNone(error)
        self.assertEqual(set(calls), {"bud"})
        self.assertEqual(result.composite.shape[0], COUNT)
        self.assertIsNone(result.seg)

    def test_a_missing_model_for_a_ticked_stage_is_refused_before_any_stage(self):
        _, _, error, calls, _ = _run(models=_models(age=False))
        self.assertIsInstance(error, TotStageError)
        self.assertEqual(error.stage, "AGE")
        self.assertEqual(calls, {})

    def test_a_failure_is_a_tot_stage_error_never_a_runtime_error(self):
        """napari's generator worker swallows a RuntimeError: no errored, no finished."""
        _, _, error, _, _ = _run(fakes_kwargs={"fail": "AGE"})
        self.assertIsInstance(error, TotStageError)
        self.assertNotIsInstance(error, RuntimeError)
        self.assertEqual(error.stage, "AGE")
        self.assertIn("CUDA out of memory", str(error))
        _, _, error, calls, _ = _run(fakes_kwargs={"fail": "TRACK"})
        self.assertIsInstance(error, TotStageError)
        self.assertEqual(error.stage, "TRACK")
        self.assertIsInstance(error.cause, ValueError)
        self.assertNotIn("bud", calls, "nothing runs after a failed stage")

    def test_a_cancellation_yields_cancelled_then_raises_a_non_runtime_error(self):
        for stage, later in (("SEG", "bud"), ("BUD", "age")):
            with self.subTest(stage=stage):
                token = CancellationToken()
                _, records, error, calls, _ = _run(token=token, fakes_kwargs={"cancel": stage})
                self.assertIsInstance(error, TotInferenceCancelled)
                self.assertNotIsInstance(error, RuntimeError)
                self.assertEqual(error.stage, stage)
                self.assertEqual(records[-1].record.message, "cancelled")
                self.assertNotIn(later, calls)

    def test_a_cancellation_during_the_picture_keeps_nothing(self):
        calls: dict = {}
        whole = _movie(COUNT + OFFSET)
        token = CancellationToken()
        patches = [patch(name, value) for name, value in _fakes(calls).items()]
        patches.append(patch("branch_napari._worker.TOT_CANCEL_GRACE_SECONDS", 0.0))
        for item in patches:
            item.start()
        try:
            generator = tot_inference_steps(
                frames=whole[OFFSET:], contrast_frames=whole, models=_models(), stages=ALL,
                sequence_id="clip", source_path=Path("clip.tif"), frame_offset=OFFSET,
                soma_history=whole[:OFFSET], input_sha256="0" * 64, token=token,
            )
            for record in generator:
                if record.stage == "RENDER" and record.record.completed == 2:
                    token.cancel()
                    break
            with self.assertRaises(TotInferenceCancelled) as raised:
                for _ in generator:
                    pass
            self.assertEqual(raised.exception.stage, "RENDER")
        finally:
            for item in patches:
                item.stop()

    def test_the_input_is_hashed_on_the_worker_when_no_digest_is_given(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "clip.tif"
            source.write_bytes(b"movie bytes")
            result, _, error, _, _ = _run(
                stages=("BUD",), models=_models(seg=False), input_sha256=None, source_path=source,
            )
        self.assertIsNone(error)
        import hashlib

        self.assertEqual(result.input_sha256, hashlib.sha256(b"movie bytes").hexdigest())


class TotModelLoadTests(unittest.TestCase):
    def test_one_missing_model_never_hides_the_others(self):
        bundle = SimpleNamespace(
            membrane=SimpleNamespace(contract=SimpleNamespace(accepted=True)),
            soma=SimpleNamespace(contract=SimpleNamespace(accepted=True)),
        )
        seen = {}

        def seg_loader(**kwargs):
            seen["seg"] = kwargs
            return bundle

        def bud_loader(alias, **kwargs):
            raise FileNotFoundError("bud-default is not in the verified cache")

        def age_loader(alias, **kwargs):
            seen["age"] = (alias, kwargs)
            return SimpleNamespace(path=Path("age"))

        with patch("branch_napari._worker.load_seg_model_bundle_for_plugin", seg_loader), \
             patch("branch_napari._worker.load_bud_artifact_for_plugin", bud_loader), \
             patch("branch_napari._worker.load_age_artifact_for_plugin", age_loader):
            load = load_tot_models_for_plugin(device="cuda")
        self.assertIs(load.seg, bundle)
        self.assertIsNone(load.bud)
        self.assertIsNotNone(load.age)
        self.assertEqual(seen["seg"]["device"], "cpu", "SEG moves to the run device when it runs")
        self.assertEqual(seen["age"], ("age-default", {"device": "cuda", "registry_path": None,
                                                        "model_root": None}))
        self.assertIn("not in the verified cache", load.errors["BUD"])
        self.assertEqual(set(load.missing_for(["SEG", "BUD"])), {"BUD"})
        self.assertEqual(load.missing_for(["SEG", "TRACK", "AGE"]), {})
        self.assertEqual(set(TotModelLoad().missing_for(["AGE"])), {"SEG", "AGE"},
                         "AGE needs SEG's membrane mask too")


class TotSaveTests(unittest.TestCase):
    def test_the_picture_is_saved_in_the_s10_format_with_its_manifest(self):
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "clip" / "clip__run"
            written = save_tot_run(
                result=result, output_directory=target, models=_models(),
                frame_range={"requested": "5-74", "entire_movie": False},
                input_path=Path("clip.tif"), movie_name="clip", frames_available=COUNT + OFFSET,
                device="cpu",
            )
            self.assertEqual(Path(written), target.resolve())
            picture = target / TOT_PICTURE_FILENAME
            with tifffile.TiffFile(str(picture)) as tif:
                series = tif.series[0]
                self.assertEqual(series.axes, "TYXS")
                self.assertEqual(tuple(series.shape), result.composite.shape)
                self.assertEqual(str(series.dtype), "uint8")
                self.assertTrue(tif.is_imagej)
                self.assertAlmostEqual(float(tif.imagej_metadata["finterval"]), 60.0)
                # Lossless deflate, as written for the supplementary movies.
                self.assertIn("DEFLATE", tif.pages[0].compression.name)
            np.testing.assert_array_equal(tifffile.imread(str(picture)), result.composite)
            manifest = json.loads((target / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], "branch_napari.tot.run/v1")
            self.assertEqual(manifest["stages"], list(ALL))
            self.assertEqual(manifest["input"]["sha256"], "0" * 64)
            self.assertEqual(manifest["frame_range"]["first_frame"], OFFSET)
            self.assertEqual(manifest["picture"]["path"], TOT_PICTURE_FILENAME)
            self.assertEqual(
                set(manifest["models"]),
                {"seg-default", "seg-soma-default", "bud-default", "age-default"},
            )
            self.assertEqual(manifest["track"]["run"]["frame_range"], [OFFSET, OFFSET + COUNT - 1])
            self.assertEqual(manifest["bud"]["event_count"], 1)
            self.assertEqual(manifest["age"]["first_source_frame"], OFFSET + 63)
            self.assertEqual(manifest["render"]["profile"], "branch.presentation.overall-dynamics/v1")
            self.assertEqual(manifest["render"]["contrast"]["frame_count"], COUNT + OFFSET)
            self.assertEqual(list(Path(directory, "clip").glob("*.staging-*")), [])

            # TRACK's trajectories in TRACK's own table format, with absolute frames
            # (the fake's tip sits on local frame 66 and its base on 63; OFFSET is 5).
            from branch.track import read_track_table

            tips = read_track_table(target / "tip_trajectories.npz")
            bases = read_track_table(target / "basis_trajectories.npz")
            np.testing.assert_array_equal(tips, [[7.0, 66.0 + OFFSET, 18.0, 6.0]])
            np.testing.assert_array_equal(bases, [[2.0, 63.0 + OFFSET, 6.0, 26.0]])
            self.assertEqual(manifest["track"]["saved_tables"]["tip"], "tip_trajectories.npz")
            column = manifest["track"]["saved_tables"]["frame_column"]
            self.assertIn("absolute source frame", column)
            self.assertIn("count 0 to n-1 over the range", column)
            # The picture's digest is the writer's own, and it matches the file.
            self.assertEqual(
                manifest["outputs"][TOT_PICTURE_FILENAME]["sha256"], manifest["picture"]["sha256"]
            )
            # BUD's new-branch events in BUD's own format, absolute onset frame.
            events = json.loads((target / "events.json").read_text(encoding="utf-8"))
            self.assertEqual(events["schema_version"], "branch.bud.events/v1")
            self.assertEqual(events["events"][0]["onset_frame"], OFFSET + 66)
            self.assertEqual(events["events"][0]["centroid_rc"], [3.0, 23.5])
            self.assertEqual(manifest["bud"]["saved_events"], "events.json")
            # Every saved file is named, hashed and sized in the manifest.
            names = {TOT_PICTURE_FILENAME, "tip_trajectories.npz", "basis_trajectories.npz",
                     "events.json"}
            self.assertEqual(set(manifest["outputs"]), names)
            self.assertEqual(
                {path.name for path in target.iterdir()}, names | {"run_manifest.json"}
            )
            for name in names:
                with self.subTest(output=name):
                    record = manifest["outputs"][name]
                    self.assertEqual(record["path"], name)
                    self.assertEqual(record["sha256"], sha256_file(target / name))
                    self.assertEqual(record["bytes"], (target / name).stat().st_size)
            with self.assertRaises(ValueError):
                save_tot_run(
                    result=result, output_directory=target, models=_models(), frame_range={},
                    input_path=Path("clip.tif"), movie_name="clip",
                    frames_available=COUNT + OFFSET, device="cpu",
                )

    def test_only_the_stages_that_ran_add_their_tables(self):
        for stages, expected in (
            (("SEG", "BUD"), {"events.json"}),
            (("SEG", "TRACK"), {"tip_trajectories.npz", "basis_trajectories.npz"}),
            (("SEG",), set()),
        ):
            with self.subTest(stages=stages):
                result, _, error, _, _ = _run(stages=stages)
                self.assertIsNone(error)
                with tempfile.TemporaryDirectory() as directory:
                    target = Path(directory) / "clip__run"
                    save_tot_run(
                        result=result, output_directory=target, models=_models(),
                        frame_range={"requested": "5-74"}, input_path=Path("clip.tif"),
                        movie_name="clip", frames_available=COUNT + OFFSET, device="cpu",
                    )
                    self.assertEqual(
                        {path.name for path in target.iterdir()},
                        {TOT_PICTURE_FILENAME, "run_manifest.json"} | expected,
                    )
                    manifest = json.loads((target / "run_manifest.json").read_text("utf-8"))
                    self.assertEqual(set(manifest["outputs"]), {TOT_PICTURE_FILENAME} | expected)


if __name__ == "__main__":
    unittest.main()
