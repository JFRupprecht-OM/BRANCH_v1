"""The napari AGE dock and worker under the promoted historical runtime of age-default.

Qt-free tests: the worker runs the predictor's default runtime (release record V2:
historical_train_bn_b1_v1), counts its progress in historical tile groups, honours an explicit
runtime, never finishes or hands a record back on a cancelled run while its inference thread
lives, and the banner text names the promoted runtime. Qt tests (skipped without Qt): the
label and banner, the control lock of the owner's answer OQ2 (a), and the Run guard of D58.
"""

from __future__ import annotations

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
import torch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication
except Exception:  # optional plugin dependency
    QApplication = None

from branch_napari._core import age_provenance_statements
from branch_napari._worker import CancellationToken, ProgressRecord, age_inference_steps

HIST = "historical_train_bn_b1_v1"
SAFE = "safe_eval_minimal_cover_v1"
V2_KIND = "historical_runtime_reproduces_stored_outputs_class_r_not_bitwise"
LOCK_TOOLTIP = "Fixed by the promoted historical runtime historical_train_bn_b1_v1 (forward age only)"
INNER_THREAD = "branch-age-inference"


class _ConvBN(torch.nn.Module):
    def __init__(self, seed: int = 0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.conv = torch.nn.Conv2d(64, 4, 3, padding=1)
        self.bn = torch.nn.BatchNorm2d(4)
        self.head = torch.nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.1)
            self.bn.running_mean.copy_(torch.randn(4, generator=generator))
            self.bn.running_var.copy_(torch.rand(4, generator=generator) + 0.5)
        self.eval()

    def forward(self, inputs):
        return self.head(torch.relu(self.bn(self.conv(inputs))))


class _BlockingScalar(torch.nn.Module):
    """Scalar-head stub whose forward waits for ``release`` after signalling ``entered``."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def forward(self, inputs):
        self.entered.set()
        if not self.release.wait(timeout=60):
            raise RuntimeError("test release never came")
        batch, _, rows, columns = inputs.shape
        return torch.full((batch, 1, rows, columns), 8.0 / 64.0, dtype=inputs.dtype)


def _v2_payload():
    return {
        "artifact_id": "mep_20260727_age_weighted_resnet50_v1",
        "provisional": False,
        "promoted": True,
        "default_runtime_profile": HIST,
        "release_schema_version": "branch.age-model-promotion/v2",
        "selection_scope": "canonical_historical_runtime_with_owner_approved_provenance_exception",
        "runtime_contract_kind": V2_KIND,
        "historical_numerical_equivalence": False,
        "historical_reference_valid_case_count": 31,
        "historical_reference_expected_case_count": 33,
        "target_base": "unknown",
        "support_rule": "none",
        "superseded_runtime_profile": SAFE,
        "superseded_selection_scope": "superseded_stabilized_runtime_selected_explicitly",
        "superseded_runtime_contract_kind": "new_stabilized_runtime_not_historical_reproduction",
        "superseded_historical_numerical_equivalence": False,
        "calibration": {"support_temperature": 1.0, "age_temperature": 1.0, "support_threshold": 0.5},
    }


def _v2_predictor(model=None):
    from branch.age.checkpoints import AgePredictor
    from branch.age.portable import historical_age_config

    return AgePredictor(model=_ConvBN() if model is None else model, device="cpu", config=historical_age_config(),
                        checkpoint_metadata=_v2_payload())


def _scalar_config():
    from branch.age.config import AgeConfig

    payload = AgeConfig().to_dict()
    payload["model"].update({"base_channels": 4, "depth": 3})
    payload["tiling"].update({"tile_size": 16, "overlap": 4, "batch_size": 2})
    return AgeConfig.from_dict(payload)


def _provisional_predictor(model, config):
    from branch.age.checkpoints import AgePredictor

    return AgePredictor(model, "cpu", config, checkpoint_metadata={
        "schema_version": "branch.age.checkpoint/v1", "provisional": True, "promoted": False,
        "selection_scope": "internal_validation_only",
        "calibration": {"support_temperature": 1.0, "age_temperature": 1.0, "support_threshold": 0.5}})


def _metadata(frame_count: int):
    from branch.age.contracts import AgeSequenceMetadata

    return AgeSequenceMetadata(sequence_id="napari-promotion", frame_indices=list(range(frame_count)), storage_axes="TYX",
                               axis_assertion_verified=True, registration_state="unknown")


def _refusing_seg_loader(*args, **kwargs):
    """The dock's seg-default loader in these tests: no real SEG model loads inside the D58 guard tests."""
    raise RuntimeError("seg-default is not loaded in the D58 guard tests")


def _drain(generator):
    records = []
    while True:
        try:
            records.append(next(generator))
        except StopIteration as stop:
            return stop.value, records


def _inner_threads():
    return [thread for thread in threading.enumerate() if thread.name == INNER_THREAD and thread.is_alive()]


def _uint32(array):
    return np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)


def _superqt_worker(function, **kwargs):
    """The thread-worker factory napari re-exports (napari.qt.threading wraps superqt's).

    ``tests/napari/`` shadows the real napari package during discovery, so the dock's own
    ``as_thread_worker`` cannot import ``napari.qt`` here; superqt's is the same machinery.
    """
    from superqt.utils import thread_worker

    return thread_worker(function, **kwargs)


class WorkerRuntimeTests(unittest.TestCase):
    def test_the_v2_default_runs_the_historical_runtime_with_historical_progress_units(self) -> None:
        from branch.age.inference import estimate_age_movie, historical_tile_unit_count

        predictor = _v2_predictor()
        frames = np.random.RandomState(40).randint(0, 256, size=(66, 20, 24)).astype(np.uint8)
        payload, records = _drain(age_inference_steps(frames=frames, predictor=predictor, metadata=_metadata(66),
                                                      config=predictor.config))
        expected_total = historical_tile_unit_count(3, 20, 24)
        self.assertEqual(records[0].total, expected_total)
        self.assertTrue(all(record.total == expected_total for record in records))
        direct = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(66), runtime=HIST)
        for name in ("age_frames", "confidence_map"):
            self.assertTrue(np.array_equal(_uint32(getattr(payload.result, name)), _uint32(getattr(direct, name))), name)
        for name in ("validity_mask", "capped_mask"):
            self.assertTrue(np.array_equal(getattr(payload.result, name), getattr(direct, name)), name)
        self.assertTrue(np.array_equal(payload.result.birth_frame_map, direct.birth_frame_map, equal_nan=True))
        self.assertEqual(payload.result.run_manifest["runtime_profile"], HIST)
        self.assertIs(payload.result.run_manifest["runtime_promoted"], True)

    def test_an_explicit_safe_runtime_is_honoured(self) -> None:
        from branch.age.inference import estimate_age_movie, tile_unit_count

        predictor = _v2_predictor()
        frames = np.random.RandomState(41).randint(0, 256, size=(66, 20, 24)).astype(np.uint8)
        payload, records = _drain(age_inference_steps(frames=frames, predictor=predictor, metadata=_metadata(66),
                                                      config=predictor.config, runtime=SAFE))
        self.assertEqual(records[0].total, tile_unit_count(3, 20, 24, predictor.config.tiling))
        direct = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(66), runtime=SAFE)
        self.assertTrue(np.array_equal(_uint32(payload.result.age_frames), _uint32(direct.age_frames)))
        self.assertEqual(payload.result.run_manifest["runtime_profile"], SAFE)
        self.assertIs(payload.result.run_manifest["runtime_promoted"], False)

    def test_a_provisional_stub_runs_the_safe_runtime(self) -> None:
        from branch.age.inference import tile_unit_count

        config = _scalar_config()
        model = _BlockingScalar()
        model.release.set()
        frames = np.random.RandomState(42).randint(0, 256, size=(65, 24, 24)).astype(np.uint8)
        payload, records = _drain(age_inference_steps(frames=frames, predictor=_provisional_predictor(model, config),
                                                      metadata=_metadata(65), config=config))
        self.assertEqual(records[0].total, tile_unit_count(2, 24, 24, config.tiling))
        self.assertEqual(payload.result.run_manifest["runtime_profile"], SAFE)
        self.assertIs(payload.result.run_manifest["runtime_promoted"], False)

    def _blocked_generator(self, token):
        config = _scalar_config()
        model = _BlockingScalar()
        frames = np.random.RandomState(43).randint(0, 256, size=(70, 8, 8)).astype(np.uint8)
        generator = age_inference_steps(frames=frames, predictor=_provisional_predictor(model, config),
                                        metadata=_metadata(70), config=config, token=token)
        first = next(generator)
        self.assertIsInstance(first, ProgressRecord)
        self.assertTrue(model.entered.wait(timeout=30))
        return generator, model

    def test_closing_the_generator_early_cancels_and_joins_the_inner_thread(self) -> None:
        for token in (CancellationToken(), None):
            with self.subTest(token=token is not None):
                generator, model = self._blocked_generator(token)
                self.assertTrue(_inner_threads())
                closer = threading.Thread(target=generator.close)
                closer.start()
                closer.join(timeout=0.3)
                self.assertTrue(closer.is_alive(), "close() returned while the inference thread was inside a forward")
                model.release.set()
                closer.join(timeout=30)
                self.assertFalse(closer.is_alive())
                self.assertEqual(_inner_threads(), [])
                if token is not None:
                    self.assertTrue(token.cancelled)

    def test_a_cancelled_run_hands_back_nothing_while_its_inner_thread_lives(self) -> None:
        from branch.age.inference import AgeInferenceCancelled

        token = CancellationToken()
        generator, model = self._blocked_generator(token)
        token.cancel()
        outcome = {}

        def _advance():
            try:
                outcome["record"] = next(generator)
            except StopIteration as stop:
                outcome["stop"] = stop
            except AgeInferenceCancelled as exc:
                outcome["cancelled"] = exc
            outcome["inner_alive_at_return"] = bool(_inner_threads())

        advancer = threading.Thread(target=_advance)
        advancer.start()
        advancer.join(timeout=0.3)
        self.assertTrue(advancer.is_alive(), "the generator handed control back while the inference thread lived")
        model.release.set()
        advancer.join(timeout=30)
        self.assertFalse(advancer.is_alive())
        self.assertIs(outcome["inner_alive_at_return"], False)
        if "record" in outcome:
            with self.assertRaises(AgeInferenceCancelled):
                _drain(generator)
        else:
            self.assertIn("cancelled", outcome)


class ProvenanceTextTests(unittest.TestCase):
    def test_a_v2_payload_names_the_promoted_historical_runtime(self) -> None:
        statements = age_provenance_statements(
            _v2_payload(),
            ("historical_runtime_batch_composition_dependent", "historical_runtime_not_promoted",
             "safe_runtime_superseded_by_release_default"),
        )
        status = statements[0]
        self.assertEqual(status.label, "Status")
        self.assertEqual(status.value, "PROMOTED historical runtime historical_train_bn_b1_v1 -- reproduces the stored "
                                       "historical outputs (class R), not bitwise")
        self.assertTrue(status.warning)
        text = " ".join(statement.value for statement in statements)
        for phrase in ("outputs depend on the tile grid and batch composition (historical runtime)",
                       "historical runtime is not the promoted runtime of this model",
                       "superseded safe runtime selected explicitly"):
            self.assertIn(phrase, text)
        stabilized = dict(_v2_payload(), runtime_contract_kind="new_stabilized_runtime_not_historical_reproduction")
        self.assertIn("stabilized runtime", age_provenance_statements(stabilized)[0].value)


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class AgeDockPromotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._age_widget import AgeInferenceWidget
        from tests.napari.test_widgets import _Viewer

        self.viewer = _Viewer()
        self.widget = AgeInferenceWidget(self.viewer, autoload_defaults=False)
        self.widget._seg_loader = _refusing_seg_loader

    def tearDown(self) -> None:
        self.widget.close()
        self.app.processEvents()

    def _load(self, payload_dict, config, *, promoted=True, load_id=5):
        from branch_napari._worker import AgeCheckpointLoad

        self.widget._checkpoint_load_id = load_id
        load = AgeCheckpointLoad(path=Path("cache") / "runs" / "model.safetensors", predictor=SimpleNamespace(config=config),
                                 payload=payload_dict, config=config, model_card=None)
        with patch("branch_napari._age_widget.read_age_campaign_splits", return_value=None), \
             patch("branch_napari._age_widget.read_age_metric", return_value=None):
            self.widget._on_checkpoint_loaded(load, load_id, True)
        return load

    def _controls(self):
        w = self.widget
        return (w._reverse, w._stability, w._tile_size, w._overlap, w._tile_batch)

    def test_the_label_names_the_promoted_historical_runtime(self) -> None:
        from branch.age.portable import historical_age_config

        self._load(_v2_payload(), historical_age_config())
        text = self.widget._checkpoint_label.text()
        for phrase in ("promoted historical runtime historical_train_bn_b1_v1",
                       "forward age only", "31/33"):
            self.assertIn(phrase, text)
        # Owner request 2026-10-30: the class-R clause left the model line, and
        # the AGE dock shows neither provenance rows nor a pointer at them.
        for phrase in ("class R", "not bitwise", "not historical numerical parity",
                       "provenance warning"):
            self.assertNotIn(phrase, text)
        self.assertFalse(hasattr(self.widget, "_banner"))

    def test_the_historical_default_locks_the_controls_and_a_provisional_model_unlocks_them(self) -> None:
        from branch.age.config import AgeConfig
        from branch.age.portable import historical_age_config

        w = self.widget
        original = {control: control.toolTip() for control in self._controls()}
        w._frames = np.zeros((200, 8, 8), dtype=np.uint8)
        w._refresh_stability_availability()
        w._stability.setChecked(True)
        self.assertTrue(w._reverse.isChecked())
        self._load(_v2_payload(), historical_age_config())
        for control in self._controls():
            self.assertFalse(control.isEnabled())
            self.assertEqual(control.toolTip(), LOCK_TOOLTIP)
        self.assertEqual((w._tile_size.value(), w._overlap.value(), w._tile_batch.value()), (256, 100, 1))
        self.assertFalse(w._reverse.isChecked())
        self.assertFalse(w._stability.isChecked())
        w._refresh_stability_availability()
        self.assertFalse(w._stability.isEnabled(), "the lock must not be lifted by the stability refresh")
        provisional = {"provisional": True, "promoted": False, "selection_scope": "internal_validation_only",
                       "support_rule": "none", "metrics": {}}
        self._load(provisional, AgeConfig(), load_id=6)
        for control in (w._reverse, w._tile_size, w._overlap, w._tile_batch):
            self.assertTrue(control.isEnabled())
            self.assertEqual(control.toolTip(), original[control])
        self.assertTrue(w._stability.isEnabled())
        self.assertNotEqual(w._stability.toolTip(), LOCK_TOOLTIP)

    def _ready(self, model):
        w = self.widget
        w._seg_loader = _refusing_seg_loader
        config = _scalar_config()
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, True)
        movie = Path(directory) / "clip" / "movie_dt60s_ij_sift.tif"
        movie.parent.mkdir(parents=True)
        import tifffile

        tifffile.imwrite(movie, np.zeros((70, 8, 8), dtype=np.uint8), metadata={"axes": "ZYX"}, photometric="minisblack")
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
        w._auto_save.setChecked(False)
        w._range.set_entire(True)
        w._refresh_range()
        self.assertEqual(w._controls._blocked_reason, "")
        return w

    def test_the_run_guard_with_stub_workers(self) -> None:
        from tests.napari.test_widgets import _IdleWorker

        built = []

        def _factory(function):
            def _build(**kwargs):
                built.append(kwargs)
                return _IdleWorker()
            return _build

        model = _BlockingScalar()
        model.release.set()
        w = self._ready(model)
        with patch("branch_napari._age_widget.as_thread_worker", _factory):
            w._on_run()
            self.assertEqual(len(built), 1)
            self.assertFalse(w._controls._run.isEnabled())
            w._tile_batch.setValue(1)
            self.assertEqual(w._controls._blocked_reason, "AGE inference is running.")
            self.assertFalse(w._controls._run.isEnabled())
            w._on_run()
            self.assertEqual(len(built), 1, "a second worker started on the same predictor")
            w._on_finished()
        self.assertEqual(w._controls._blocked_reason, "")
        self.assertTrue(w._controls._run.isEnabled())

    def _process_until(self, condition, timeout=60.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if condition():
                return True
            time.sleep(0.01)
        return False

    def test_the_run_guard_with_real_threads_cancel_and_finish(self) -> None:
        model = _BlockingScalar()
        w = self._ready(model)
        patcher = patch("branch_napari._age_widget.as_thread_worker", _superqt_worker)
        patcher.start()
        self.addCleanup(patcher.stop)
        try:
            w._on_run()
            self.assertTrue(self._process_until(model.entered.is_set))
            self.assertFalse(w._controls._run.isEnabled())
            w._tile_batch.setValue(1)
            self.assertEqual(w._controls._blocked_reason, "AGE inference is running.")
            worker = w._worker
            w._on_run()
            self.assertIs(w._worker, worker)
            w._on_cancel()
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertTrue(_inner_threads(), "the inference thread should still be inside its forward")
            self.assertFalse(w._controls._run.isEnabled(), "Run re-enabled while the inference thread lived")
        finally:
            model.release.set()
        self.assertTrue(self._process_until(lambda: w._worker is None and not _inner_threads()))
        self.assertTrue(w._controls._run.isEnabled())
        # A complete run in which an option changed re-enables Run when it ends.
        w._on_run()
        w._tile_batch.setValue(2)
        self.assertFalse(w._controls._run.isEnabled())
        self.assertTrue(self._process_until(lambda: w._worker is None))
        self.assertIsNotNone(w._result)
        self.assertEqual(w._controls._blocked_reason, "")
        self.assertTrue(w._controls._run.isEnabled())


if __name__ == "__main__":
    unittest.main()
