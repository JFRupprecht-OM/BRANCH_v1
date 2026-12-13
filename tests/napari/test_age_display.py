"""The napari AGE dock's membrane display (owner decisions D60-D67; amendments AM-AD-1 and AM-AD-2).

Qt-free tests: membrane_mask_steps, age_display_inference_steps with a stub AGE run and a stub
seg-default (record sequence, masks of frames[63:], composite, contrast of the whole loaded movie,
predictor reuse, a failing seg-default, cancellations), and save_age_run with a display. Qt tests
(skipped without Qt): layers, names, order, visibility and alignment; the layout without a mask;
the numeric-layer control; the export; the Run guard with stub workers; and real superqt threads
cancelled during AGE's setup, during the seg-default load and during a SEG forward.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication
except Exception:  # optional plugin dependency
    QApplication = None

from branch.age.visualization import compose_age_membrane_planes, membrane_contrast_limits
from branch_napari._core import ProgressRecord
from branch_napari._worker import (
    AGE_DISPLAY_CANCEL_GRACE_RECORDS,
    AgeMembraneDisplay,
    AgeRunResult,
    CancellationToken,
    MODEL_INSTALL_INSTRUCTION,
    SegArtifactLoad,
    SegOutputContract,
    age_display_inference_steps,
    membrane_mask_steps,
    save_age_run,
)
from tests.napari.test_age_widget import _age_result, _stub_display
from tests.napari.test_widgets import _Viewer, capturing_worker

PREDICT = "branch.seg.portable.predict_historical_seg_probabilities"
STUB_METADATA = {"threshold": 0.3, "artifact_id": "stub-seg", "artifact_sha256": "a" * 64,
                 "manifest_sha256": "b" * 64, "release_record_sha256": "c" * 64}
SEG_INSTALL = f"If seg-default is not installed, {MODEL_INSTALL_INSTRUCTION}."


def _seg_load(device="cpu"):
    return SegArtifactLoad(Path("stub-seg.safetensors"), SimpleNamespace(device=device), dict(STUB_METADATA),
                           SegOutputContract(True, output_count=1, output_channels=1), {})


def _probability(frame, *, predictor):
    return (np.asarray(frame, dtype=np.float32) / 255.0)[None, None]


def _drain(generator):
    records = []
    while True:
        try:
            records.append(next(generator))
        except StopIteration as stop:
            return stop.value, records


def _drain_until_raised(generator, records):
    while True:
        records.append(next(generator))


def _frames(count=66, shape=(6, 5), seed=11):
    return np.random.default_rng(seed).integers(0, 256, size=(count,) + shape, dtype=np.uint8)


def _stub_result(frames):
    planes = frames.shape[0] - 63
    shape = (planes,) + frames.shape[1:]
    ages = np.linspace(0.0, 63.0, int(np.prod(shape)), dtype=np.float32).reshape(shape)
    valid = np.ones(shape, dtype=bool)
    valid[:, 0, :] = False
    return SimpleNamespace(age_frames=ages, validity_mask=valid, confidence_map=valid.astype(np.float32),
                           source_frame_indices=np.arange(63, frames.shape[0]))


def _stub_age_steps(result, *, raise_exc=None):
    def _steps(*, frames, predictor, metadata, config, run_id=0, token=None, runtime=None):
        yield ProgressRecord(0, 1, "0 of 1 tile batches")
        if raise_exc is not None:
            raise raise_exc
        return AgeRunResult(result, np.asarray(frames), run_id)
    return _steps


def _run_display(frames, result, **kwargs):
    arguments = dict(frames=frames, predictor=None, metadata=None, config=None, run_id=4,
                     token=CancellationToken(), contrast_frames=frames, seg_device="cpu")
    arguments.update(kwargs)
    return age_display_inference_steps(**arguments)


class MembraneDisplayStepTests(unittest.TestCase):
    def test_membrane_mask_steps_yield_one_record_per_frame_and_apply_the_threshold(self) -> None:
        frames = _frames(4)
        with patch(PREDICT, _probability):
            masks, records = _drain(membrane_mask_steps(frames=frames, seg_load=_seg_load(), token=CancellationToken()))
        self.assertEqual([(r.completed, r.total, r.message) for r in records],
                         [(k, 4, f"membrane mask frame {k} of 4") for k in range(1, 5)])
        self.assertEqual(masks.dtype, np.bool_)
        np.testing.assert_array_equal(masks, frames.astype(np.float32) / 255.0 > 0.3)

    def test_membrane_mask_steps_start_no_forward_after_a_cancel(self) -> None:
        from branch.seg.inference import SegInferenceCancelled

        calls = []

        def _counting(frame, *, predictor):
            calls.append(1)
            return _probability(frame, predictor=predictor)

        token = CancellationToken()
        with patch(PREDICT, _counting):
            generator = membrane_mask_steps(frames=_frames(4), seg_load=_seg_load(), token=token)
            next(generator)
            token.cancel()
            with self.assertRaises(SegInferenceCancelled):
                next(generator)
        self.assertEqual(len(calls), 1)

    def test_the_display_follows_the_age_run_with_the_recorded_sequence(self) -> None:
        frames = _frames(66)
        contrast = frames.astype(np.uint16) * 3 + 7
        result = _stub_result(frames)
        loads = []

        def _loader(alias, *, device):
            loads.append((alias, device))
            return _seg_load(device)

        with patch("branch_napari._worker.age_inference_steps", _stub_age_steps(result)), patch(PREDICT, _probability):
            payload, records = _drain(_run_display(frames, result, contrast_frames=contrast, seg_loader=_loader))
        self.assertEqual(loads, [("seg-default", "cpu")])
        self.assertEqual([r.message for r in records], [
            "0 of 1 tile batches",
            "membrane mask: contrast computed; loading seg-default",
            "membrane mask: seg-default loaded",
            "membrane mask frame 1 of 3", "membrane mask frame 2 of 3", "membrane mask frame 3 of 3",
            "membrane mask: AGE on membrane drawn",
        ])
        self.assertEqual([r.total for r in records[1:]], [1, 1, 3, 3, 3, 3])
        self.assertIsNone(payload.display_error)
        self.assertIs(payload.result, result)
        self.assertEqual(payload.run_id, 4)
        display = payload.display
        source = frames[63:]
        np.testing.assert_array_equal(display.masks, source.astype(np.float32) / 255.0 > 0.3)
        limits = membrane_contrast_limits(contrast)
        self.assertEqual(display.contrast_limits, limits)
        self.assertNotEqual(limits, membrane_contrast_limits(frames))
        np.testing.assert_array_equal(display.composite, compose_age_membrane_planes(
            source, limits, result.age_frames, result.validity_mask, result.confidence_map, display.masks))
        record = display.record
        self.assertEqual(record["schema"], "branch_napari.age.membrane-display/v1")
        self.assertEqual(record["membrane_mask"]["alias"], "seg-default")
        self.assertEqual(record["membrane_mask"]["threshold"], 0.3)
        self.assertEqual(record["membrane_mask"]["comparison"], "probability > threshold")
        self.assertFalse(record["membrane_mask"]["skeletonize"])
        self.assertEqual(record["membrane_mask"]["artifact_sha256"], "a" * 64)
        self.assertEqual(record["source_frame_indices"], [63, 64, 65])
        self.assertEqual(record["contrast"]["frame_count"], 66)
        self.assertEqual(record["contrast"]["percentiles"], [1.0, 99.8])
        self.assertEqual(record["colormap_table_sha256"],
                         "18545f7c72a02f02a54f2e3f6ff9dcf357e0190ab9117a1f8fae44c6eaf179e0")
        self.assertEqual(record["max_alpha"], 0.32)

    def test_the_seg_default_predictor_is_reused_on_its_device_and_reloaded_otherwise(self) -> None:
        frames = _frames(64)
        result = _stub_result(frames)
        cached = _seg_load("cpu")
        loads = []

        def _loader(alias, *, device):
            loads.append(device)
            return _seg_load(device)

        with patch("branch_napari._worker.age_inference_steps", _stub_age_steps(result)), patch(PREDICT, _probability):
            same, _ = _drain(_run_display(frames, result, seg_load=cached, seg_loader=_loader, seg_device="cpu"))
            other, _ = _drain(_run_display(frames, result, seg_load=cached, seg_loader=_loader, seg_device="cuda"))
        self.assertIs(same.seg_load, cached)
        self.assertEqual(loads, ["cuda"])
        self.assertEqual(other.seg_load.predictor.device, "cuda")
        self.assertEqual(other.display.record["membrane_mask"]["device"], "cuda")

    def test_a_missing_seg_default_keeps_the_age_result(self) -> None:
        frames = _frames(64)
        result = _stub_result(frames)

        def _missing(alias, *, device):
            raise FileNotFoundError("seg-default is not in the model cache")

        with patch("branch_napari._worker.age_inference_steps", _stub_age_steps(result)):
            payload, records = _drain(_run_display(frames, result, seg_loader=_missing))
        self.assertIs(payload.result, result)
        self.assertIsNone(payload.display)
        self.assertEqual(payload.display_error, "FileNotFoundError: seg-default is not in the model cache")
        self.assertNotIn("cancelled", [r.message for r in records])

    def test_a_cancel_during_the_mask_step_yields_cancelled_then_raises(self) -> None:
        from branch.seg.inference import SegInferenceCancelled

        frames = _frames(66)
        result = _stub_result(frames)
        token = CancellationToken()
        calls = []

        def _counting(frame, *, predictor):
            calls.append(1)
            return _probability(frame, predictor=predictor)

        records = []
        with patch("branch_napari._worker.age_inference_steps", _stub_age_steps(result)), patch(PREDICT, _counting):
            generator = _run_display(frames, result, token=token, seg_loader=lambda alias, *, device: _seg_load(device))
            while not records or not records[-1].message.startswith("membrane mask frame"):
                records.append(next(generator))
            token.cancel()
            with self.assertRaises(SegInferenceCancelled):
                _drain_until_raised(generator, records)
        cancelled = [r for r in records if r.message == "cancelled"]
        self.assertEqual(len(cancelled), 1 + AGE_DISPLAY_CANCEL_GRACE_RECORDS)
        self.assertEqual(records[-1].message, "cancelled")
        self.assertEqual(len(calls), 1, "no SEG forward may start after the cancel")

    def test_a_cancelled_age_setup_yields_cancelled_and_never_loads_seg_default(self) -> None:
        from branch.age.inference import AgeInferenceCancelled

        frames = _frames(64)
        result = _stub_result(frames)
        loads = []
        records = []
        failure = AgeInferenceCancelled("Branch.Age inference cancelled before source frame 63")
        with patch("branch_napari._worker.age_inference_steps", _stub_age_steps(result, raise_exc=failure)):
            generator = _run_display(frames, result, seg_loader=lambda alias, *, device: loads.append(device))
            with self.assertRaises(AgeInferenceCancelled):
                _drain_until_raised(generator, records)
        self.assertEqual(records[0].message, "0 of 1 tile batches")
        self.assertEqual(records[1].message, "cancelled")
        self.assertEqual(len(records), 2 + AGE_DISPLAY_CANCEL_GRACE_RECORDS)
        self.assertEqual(loads, [])

    def test_saving_with_a_display_adds_membrane_display_and_keeps_the_age_files(self) -> None:
        from branch.age.io import load_age_result

        result = _age_result(planes=3)
        masks = np.zeros(result.age_frames.shape, dtype=bool)
        masks[:, 2:5, 2:5] = True
        frames = np.full(result.age_frames.shape, 120, dtype=np.uint8)
        composite = compose_age_membrane_planes(
            frames, (0.0, 255.0), result.age_frames, result.validity_mask, result.confidence_map, masks
        )
        display = AgeMembraneDisplay(masks, composite, (0.0, 255.0),
                                     {"schema": "branch_napari.age.membrane-display/v1", "planes": 3})
        with tempfile.TemporaryDirectory() as directory:
            plain = save_age_run(result=result, output_directory=Path(directory) / "plain")
            shown = save_age_run(result=result, output_directory=Path(directory) / "shown", display=display)
            plain_files = {p.relative_to(plain).as_posix(): p.read_bytes() for p in plain.rglob("*") if p.is_file()}
            shown_files = {p.relative_to(shown).as_posix(): p.read_bytes() for p in shown.rglob("*") if p.is_file()}
            age_files = {k: v for k, v in shown_files.items() if not k.startswith("membrane_display/")}
            self.assertEqual(age_files, plain_files)
            self.assertEqual(sorted(k for k in shown_files if k.startswith("membrane_display/")),
                             ["membrane_display/display_manifest.json", "membrane_display/membrane_mask.tif"])
            manifest = json.loads(shown_files["membrane_display/display_manifest.json"].decode("utf-8"))
            self.assertEqual(manifest["age_run_manifest_sha256"],
                             hashlib.sha256(shown_files["run_manifest.json"]).hexdigest())
            self.assertEqual(manifest["outputs"], {
                "membrane_mask.tif": hashlib.sha256(shown_files["membrane_display/membrane_mask.tif"]).hexdigest()})
            self.assertEqual(manifest["planes"], 3)
            mask = tifffile.imread(str(shown / "membrane_display" / "membrane_mask.tif"))
            self.assertEqual(mask.dtype, np.uint8)
            np.testing.assert_array_equal(mask, masks.astype(np.uint8))
            loaded = load_age_result(shown)
            np.testing.assert_array_equal(np.asarray(loaded.age_frames), result.age_frames)
            del loaded
            gc.collect()
            leftovers = [p.name for p in Path(directory).rglob("*") if ".staging-" in p.name or ".partial" in p.name]
            self.assertEqual(leftovers, [])


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class AgeDockDisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._age_widget import AgeInferenceWidget

        self.viewer = _Viewer()
        self.widget = AgeInferenceWidget(self.viewer, autoload_defaults=False)
        self.widget._seg_loader = self._refusing_loader

    def tearDown(self) -> None:
        self.widget.close()
        self.app.processEvents()

    @staticmethod
    def _refusing_loader(*args, **kwargs):
        raise RuntimeError("seg-default is not loaded in this test")

    def _loaded(self, frames=70, shape=(8, 8)):
        from branch_napari._core import validate_age_input

        widget = self.widget
        widget._frames = np.zeros((frames,) + shape, dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = Path("movie_dt60s_ij_sift.tif")
        widget._movie_layer_name = "movie"
        widget._axis_assertion.setChecked(True)
        # What a real load does: the default interval is capped to this movie.
        widget._reset_frame_range(validate_age_input(widget._frames.shape, "TYX"))
        return widget

    def _movie_file(self, frames):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, True)
        movie = Path(directory) / "clip" / "movie_dt60s_ij_sift.tif"
        movie.parent.mkdir(parents=True)
        tifffile.imwrite(movie, np.zeros((frames, 8, 8), dtype=np.uint8), metadata={"axes": "ZYX"},
                         photometric="minisblack")
        return Path(directory), movie

    def _process_until(self, condition, timeout=60.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return True
            time.sleep(0.01)
        return False

    # ------------------------------------------------------------- layers

    def test_the_picture_numeric_and_mask_layers_share_names_order_and_alignment(self) -> None:
        widget = self._loaded()
        widget._range.setText("2-69")
        widget._result_range = widget._frame_range()
        result = _age_result()
        display = _stub_display(result)
        widget._show_result(result, display)
        prefix = "movie — AGE "
        order = [name for name in self.viewer.layers._items if name.startswith(prefix)]
        self.assertEqual(order[:3], [prefix + "on membrane", prefix + "age map", prefix + "membrane mask"])
        composite = self.viewer.layers[prefix + "on membrane"]
        numeric = self.viewer.layers[prefix + "age map"]
        mask = self.viewer.layers[prefix + "membrane mask"]
        self.assertTrue(composite.visible)
        self.assertFalse(numeric.visible)
        self.assertFalse(mask.visible)
        self.assertTrue(composite.kwargs["rgb"])
        self.assertEqual(tuple(composite.kwargs["contrast_limits"]), (0, 255))
        self.assertEqual(numeric.kwargs["colormap"], "viridis")
        self.assertEqual(tuple(numeric.kwargs["contrast_limits"]), (0.0, 63.0))
        for layer in (composite, numeric, mask):
            self.assertEqual(tuple(layer.kwargs["translate"]), (65.0, 0.0, 0.0))
            self.assertEqual(tuple(layer.kwargs["scale"]), tuple(numeric.kwargs["scale"]))
        self.assertEqual(self.viewer.dims.steps[0], 65)
        np.testing.assert_array_equal(composite.data, display.composite)
        self.assertEqual(mask.data.dtype, np.uint8)
        np.testing.assert_array_equal(mask.data, display.masks.astype(np.uint8))
        keep = result.validity_mask & display.masks
        self.assertTrue(np.isnan(numeric.data[~keep]).all())
        np.testing.assert_allclose(numeric.data[keep], 5.0)
        self.assertEqual(numeric.metadata["masked_to"], "valid membrane pixels")
        self.assertEqual(composite.metadata["branch_role"], "age_membrane_composite")
        self.assertEqual(composite.metadata["display_record"], display.record)

    def test_without_a_membrane_mask_the_numeric_layer_keeps_its_name_and_stays_hidden(self) -> None:
        widget = self._loaded()
        widget._display_error = "FileNotFoundError: seg-default is not in the model cache"
        result = _age_result()
        widget._result = result
        widget._show_result(result, None)
        numeric = self.viewer.layers["movie — AGE age map"]
        self.assertFalse(numeric.visible)
        self.assertNotIn("movie — AGE on membrane", self.viewer.layers._items)
        self.assertNotIn("movie — AGE membrane mask", self.viewer.layers._items)
        self.assertEqual(numeric.kwargs["colormap"], "viridis")
        self.assertEqual(self.viewer.dims.steps[0], 63)
        self.assertTrue(np.isnan(numeric.data[~result.validity_mask]).all())
        self.assertIn("unavailable", numeric.metadata["membrane_mask"])
        self.assertIn("seg-default is not in the model cache", numeric.metadata["membrane_mask"])
        with patch("branch_napari._age_widget._qt.pick_directory") as pick:
            widget._on_export_overlay()
        pick.assert_not_called()
        message = widget._errors._text.toPlainText()
        self.assertIn("Export refused", message)
        self.assertIn("seg-default is not in the model cache", message)

    def test_a_result_without_a_mask_is_kept_and_the_missing_mask_is_named(self) -> None:
        widget = self._loaded()
        widget._auto_save.setChecked(False)
        widget._run_id = 3
        result = _age_result()
        payload = AgeRunResult(result, np.zeros((65, 8, 8), dtype=np.uint8), 3, display=None,
                               display_error="RuntimeError: CUDA out of memory")
        widget._on_returned(payload)
        self.assertIs(widget._result, result)
        self.assertEqual(widget._errors._text.toPlainText(),
                         "Membrane mask unavailable: RuntimeError: CUDA out of memory. The AGE result is kept. "
                         + SEG_INSTALL)
        self.assertIn("Membrane mask unavailable", widget._controls._status.text())
        self.assertFalse(self.viewer.layers["movie — AGE age map"].visible)

    def test_the_numeric_layer_control_never_changes_the_picture(self) -> None:
        widget = self._loaded()
        self.assertEqual(widget._hide_invalid.text(),
                         "Show numeric ages only on valid membrane pixels (NaN elsewhere)")
        self.assertTrue(widget._hide_invalid.isChecked())
        result = _age_result()
        display = _stub_display(result)
        widget._result = result
        widget._show_result(result, display)
        picture = self.viewer.layers["movie — AGE on membrane"].data.copy()
        widget._hide_invalid.setChecked(False)
        numeric = self.viewer.layers["movie — AGE age map"].data
        self.assertFalse(np.isnan(numeric).any())
        np.testing.assert_array_equal(numeric, result.age_frames)
        np.testing.assert_array_equal(self.viewer.layers["movie — AGE on membrane"].data, picture)
        widget._hide_invalid.setChecked(True)
        keep = result.validity_mask & display.masks
        self.assertTrue(np.isnan(self.viewer.layers["movie — AGE age map"].data[~keep]).all())
        np.testing.assert_array_equal(self.viewer.layers["movie — AGE on membrane"].data, picture)

    def test_export_writes_the_age_on_membrane_plane(self) -> None:
        widget = self._loaded()
        result = _age_result()
        display = _stub_display(result)
        widget._result = result
        widget._show_result(result, display)
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, True)
        with patch("branch_napari._age_widget._qt.pick_directory", return_value=directory):
            widget._on_export_overlay()
        target = Path(directory) / "movie__age_on_membrane_frame_63.tif"
        self.assertTrue(target.is_file())
        written = tifffile.imread(str(target))
        self.assertEqual(written.dtype, np.uint8)
        self.assertEqual(written.shape, (8, 8, 3))
        np.testing.assert_array_equal(written, display.composite[0])

    # ---------------------------------------------------------------- run

    def test_run_stays_disabled_through_the_mask_step_with_stub_workers(self) -> None:
        from branch.age.config import AgeConfig

        captured = {}
        widget = self._loaded(frames=200)
        _directory, movie = self._movie_file(200)
        widget._input_path = movie
        widget._predictor = SimpleNamespace(config=AgeConfig(), device="cpu")
        widget._checkpoint_config = AgeConfig()
        widget._auto_save.setChecked(False)
        widget._range.set_entire(True)
        widget._refresh_range()
        with patch("branch_napari._age_widget.as_thread_worker", capturing_worker(captured)):
            widget._on_run()
        self.assertFalse(widget._controls._run.isEnabled())
        self.assertIs(captured["contrast_frames"], widget._frames)
        self.assertEqual(captured["frames"].shape, (200, 8, 8))
        self.assertEqual(captured["seg_device"], "cpu")
        self.assertIs(captured["seg_loader"], widget._seg_loader)
        self.assertIsNone(captured["seg_load"])
        widget._on_progress(ProgressRecord(1, 3, "membrane mask frame 1 of 3"))
        widget._refresh_gate()
        self.assertFalse(widget._controls._run.isEnabled())
        self.assertEqual(widget._controls._blocked_reason, "AGE inference is running.")
        widget._on_aborted()
        widget._on_finished()
        self.assertTrue(widget._controls._run.isEnabled())

    def _ready_real(self, model):
        from tests.napari.test_age_runtime_promotion import _provisional_predictor, _scalar_config

        w = self.widget
        config = _scalar_config()
        directory, movie = self._movie_file(70)
        output_root = directory / "outputs"
        patcher = patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": str(output_root)}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        w._frames = np.random.RandomState(44).randint(0, 256, size=(70, 8, 8)).astype(np.uint8)
        w._detected_axes = "TYX"
        w._input_path = movie
        w._movie_layer_name = "clip"
        w._axis_assertion.setChecked(True)
        w._predictor = _provisional_predictor(model, config)
        w._checkpoint_config = config
        w._checkpoint_payload = {"provisional": True, "promoted": False}
        w._tile_size.setValue(16)
        w._overlap.setValue(4)
        w._tile_batch.setValue(2)
        w._auto_save.setChecked(True)
        w._range.set_entire(True)
        w._refresh_range()
        self.assertEqual(w._controls._blocked_reason, "")
        return w, output_root

    def _assert_cancelled(self, w, output_root):
        self._process_until(lambda: False, timeout=0.3)
        self.assertIsNone(w._worker)
        self.assertTrue(w._controls._run.isEnabled())
        self.assertEqual(w._controls._status.text(), "Cancelled — nothing was written.")
        self.assertIsNone(w._result)
        published = [p for p in output_root.rglob("*") if p.is_dir() and p.name.startswith("clip__")]
        self.assertEqual(published, [])

    def test_real_threads_cancel_during_age_setup(self) -> None:
        import branch.age.inference as inference
        from tests.napari.test_age_runtime_promotion import _BlockingScalar, _superqt_worker

        real = inference.estimate_age_movie
        entered, release = threading.Event(), threading.Event()

        def setup_then_run(*args, **kwargs):
            entered.set()
            release.wait(10)
            return real(*args, **kwargs)

        model = _BlockingScalar()
        model.release.set()
        w, output_root = self._ready_real(model)
        loads, forwards = [], []
        w._seg_loader = lambda alias, *, device: loads.append(device) or _seg_load(device)

        def _counting(frame, *, predictor):
            forwards.append(1)
            return _probability(frame, predictor=predictor)

        with patch.object(inference, "estimate_age_movie", setup_then_run), \
                patch("branch_napari._age_widget.as_thread_worker", _superqt_worker), patch(PREDICT, _counting):
            w._on_run()
            self.assertTrue(self._process_until(entered.is_set, timeout=10))
            w._on_cancel()
            release.set()
            self.assertTrue(self._process_until(lambda: w._worker is None, timeout=30))
        self._assert_cancelled(w, output_root)
        self.assertEqual(loads, [])
        self.assertEqual(forwards, [])

    def test_real_threads_cancel_while_seg_default_loads(self) -> None:
        from tests.napari.test_age_runtime_promotion import _BlockingScalar, _superqt_worker

        model = _BlockingScalar()
        model.release.set()
        w, output_root = self._ready_real(model)
        entered, release = threading.Event(), threading.Event()

        def _blocking_loader(alias, *, device):
            entered.set()
            release.wait(10)
            return _seg_load(device)

        w._seg_loader = _blocking_loader
        forwards = []

        def _counting(frame, *, predictor):
            forwards.append(1)
            return _probability(frame, predictor=predictor)

        with patch("branch_napari._age_widget.as_thread_worker", _superqt_worker), patch(PREDICT, _counting):
            w._on_run()
            self.assertTrue(self._process_until(entered.is_set, timeout=60))
            w._on_cancel()
            release.set()
            self.assertTrue(self._process_until(lambda: w._worker is None, timeout=30))
        self._assert_cancelled(w, output_root)
        self.assertEqual(forwards, [], "no SEG forward may run after the abort")

    def test_real_threads_cancel_during_a_seg_forward(self) -> None:
        from tests.napari.test_age_runtime_promotion import _BlockingScalar, _superqt_worker

        model = _BlockingScalar()
        model.release.set()
        w, output_root = self._ready_real(model)
        w._seg_loader = lambda alias, *, device: _seg_load(device)
        entered, release = threading.Event(), threading.Event()
        forwards = []

        def _blocking_forward(frame, *, predictor):
            forwards.append(1)
            entered.set()
            release.wait(10)
            return _probability(frame, predictor=predictor)

        with patch("branch_napari._age_widget.as_thread_worker", _superqt_worker), patch(PREDICT, _blocking_forward):
            w._on_run()
            self.assertTrue(self._process_until(entered.is_set, timeout=60))
            w._on_cancel()
            release.set()
            self.assertTrue(self._process_until(lambda: w._worker is None, timeout=30))
        self._assert_cancelled(w, output_root)
        self.assertEqual(len(forwards), 1, "no SEG forward may start after the abort")


if __name__ == "__main__":
    unittest.main()
