"""The device selector in the four docks: Automatic by default, the check off the interface thread,
models that follow the device, one device per run, a CPU retry after a failure on the GPU, diagnostics.

The card and the PyTorch build are stand-ins, so every case runs on any machine.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication
except Exception:  # optional plugin dependency
    QApplication = None

from branch_napari import _device
from branch_napari._device import AUTO, CPU, CUDA, DeviceProbe
from tests.napari.test_widgets import _Viewer, capturing_worker

MEASURED = ("2.13.0", "13.0")
UNMEASURED = ("2.10.0", "13.0")
GOOD = DeviceProbe(True, True, "", "Test card", (7, 5))
BROKEN = DeviceProbe(True, False, "this PyTorch build cannot compute on the card (RuntimeError: no kernel image)")


def _stage_error(stage):
    """An exception that names the stage it failed in, as the TOT worker's do."""
    error = RuntimeError(f"{stage} failed on the card")
    error.stage = stage
    return error


DOCKS = {
    "seg": ("branch_napari._seg_widget", "SegInferenceWidget"),
    "bud": ("branch_napari._bud_widget", "BudInferenceWidget"),
    "age": ("branch_napari._age_widget", "AgeInferenceWidget"),
    "tot": ("branch_napari._tot_widget", "TotInferenceWidget"),
}


@contextlib.contextmanager
def machine(probe=GOOD, build=MEASURED):
    """A machine whose card gave ``probe`` and whose PyTorch is ``build``; ``probe=None``: not checked yet."""
    with patch.object(_device, "_PROBE", probe), patch.object(_device, "torch_build", return_value=build):
        yield


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class _QtCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari import _qt

        self.qt = _qt
        self.widgets = []
        self._stack = contextlib.ExitStack()
        self.addCleanup(self._stack.close)

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()

    def enter(self, context):
        return self._stack.enter_context(context)

    def selector(self, devices=("cpu", "cuda")):
        selector = self.qt.DeviceSelector(devices)
        self.widgets.append(selector)
        return selector

    def unchecked_machine(self):
        """The card is not checked yet and no thread is started: the test ends the check itself."""
        self.enter(machine(probe=None))
        relay = self.qt._GpuCheck()
        self.enter(patch.object(self.qt, "_start_gpu_check", return_value=relay))

        def finish(probe=GOOD):
            _device._PROBE = probe
            relay.done.emit()

        return finish


class DeviceSelectorTests(_QtCase):
    def test_automatic_is_the_default_and_takes_a_measured_card_that_computes(self) -> None:
        self.enter(machine())
        selector = self.selector()
        self.assertEqual([selector.itemText(i) for i in range(selector.count())], ["Automatic", "CPU", "GPU"])
        self.assertEqual(selector.request(), AUTO)
        self.assertFalse(selector.pending())
        self.assertEqual(selector.device(), CUDA)
        self.assertIn("Test card", selector.note.text())
        self.assertTrue(selector.alert.isHidden(), "nothing to warn about")
        self.assertEqual(selector.blocked_reason(), "")

    def test_without_a_card_there_is_no_gpu_choice_and_nothing_to_check(self) -> None:
        self.enter(machine(probe=None))
        with patch.object(self.qt, "_start_gpu_check") as start:
            selector = self.selector(("cpu",))
        start.assert_not_called()
        self.assertEqual([selector.itemData(i) for i in range(selector.count())], [AUTO, CPU])
        self.assertFalse(selector.pending())
        self.assertEqual(selector.device(), CPU)
        self.assertTrue(selector.alert.isHidden(), "a CPU-only machine is not an alert")
        with self.assertRaises(ValueError):
            selector.set_request(CUDA)

    def test_automatic_falls_back_to_the_cpu_with_an_alert(self) -> None:
        for probe, build, expected in (
            (GOOD, UNMEASURED, "not a build BRANCH was measured with"),
            (BROKEN, MEASURED, "cannot compute on the card"),
        ):
            with self.subTest(expected=expected), machine(probe, build):
                selector = self.selector()
                self.assertEqual(selector.device(), CPU)
                self.assertFalse(selector.alert.isHidden())
                self.assertIn(expected, selector.alert.text())
                self.assertEqual(selector.note.text(), selector.alert.text())
                self.assertEqual(selector.blocked_reason(), "", "the run goes ahead, on the CPU")

    def test_a_processor_only_build_asks_the_driver_off_the_interface_thread(self) -> None:
        """PyPI's Windows PyTorch: no GPU choice, but the check runs to learn whether a card is there."""
        finish = self.unchecked_machine()
        self.enter(patch.object(_device, "torch_build", return_value=("2.14.1+cpu", None)))
        self.enter(patch.object(_device, "install_hint", return_value="To use the card, type: THE LINE"))
        selector = self.selector(("cpu",))
        self.assertEqual([selector.itemData(i) for i in range(selector.count())], [AUTO, CPU])
        self.assertTrue(selector.pending(), "the driver is being asked")
        loaded = []
        selector.when_known(lambda: loaded.append(selector.load_device()))
        self.assertEqual(loaded, [])
        finish(DeviceProbe(False, False, "this PyTorch sees no NVIDIA card", card_seen="Quadro RTX 5000"))
        self.assertEqual(loaded, [CPU])
        self.assertEqual(selector.device(), CPU)
        self.assertFalse(selector.alert.isHidden(), "the card is there and unused: say so")
        self.assertIn("Quadro RTX 5000", selector.alert.text())
        self.assertIn("THE LINE", selector.alert.text())
        self.assertTrue(selector.alert.textInteractionFlags() & self.qt.Qt.TextSelectableByMouse,
                        "the line can be selected and copied")
        self.assertTrue(selector.copy_line_button.isHidden(), "the stand-in hint carries no single line")
        self.assertEqual(selector.blocked_reason(), "", "the run goes ahead, on the processor")
        selector.set_request(CPU)
        self.assertTrue(selector.alert.isHidden(), "asked for the processor: nothing to say")

    def test_the_line_to_type_can_be_copied_whole(self) -> None:
        """A narrow dock cuts a long command on screen; the button copies it exactly."""
        finish = self.unchecked_machine()
        self.enter(patch.object(_device, "torch_build", return_value=("2.14.1+cpu", None)))
        self.enter(patch.object(_device, "_installed_by", return_value="pip"))
        selector = self.selector(("cpu",))
        self.assertTrue(selector.copy_line_button.isHidden(), "nothing to copy while the card is checked")
        finish(DeviceProbe(False, False, "this PyTorch sees no NVIDIA card", card_seen="Quadro RTX 5000"))
        self.assertIn(_device.CARD_REPAIR_LINE, selector.alert.text())
        self.assertFalse(selector.copy_line_button.isHidden())
        self.assertTrue(selector.copy_line_button.toolTip())
        selector.copy_line_button.click()
        self.assertEqual(QApplication.clipboard().text(), _device.CARD_REPAIR_LINE)
        self.assertEqual(selector.copy_line_button.text(), "Line copied")
        selector.set_request(CPU)
        self.assertTrue(selector.copy_line_button.isHidden())

    def test_a_checkout_or_a_conda_install_gets_words_and_no_line_to_copy(self) -> None:
        for how, expected in (("checkout", "README"), ("conda", "pytorch=*=cuda*")):
            with self.subTest(how=how):
                finish = self.unchecked_machine()
                self.enter(patch.object(_device, "torch_build", return_value=("2.5.1+cpu", None)))
                self.enter(patch.object(_device, "_installed_by", return_value=how))
                selector = self.selector(("cpu",))
                finish(DeviceProbe(False, False, "this PyTorch sees no NVIDIA card", card_seen="Quadro RTX 5000"))
                self.assertFalse(selector.alert.isHidden())
                self.assertIn(expected, selector.alert.text())
                self.assertTrue(selector.copy_line_button.isHidden())
                self._stack.close()

    def test_a_processor_only_build_without_a_card_stays_silent(self) -> None:
        finish = self.unchecked_machine()
        self.enter(patch.object(_device, "torch_build", return_value=("2.14.1+cpu", None)))
        selector = self.selector(("cpu",))
        finish(DeviceProbe(False, False, "this PyTorch sees no NVIDIA card"))
        self.assertTrue(selector.alert.isHidden())
        self.assertEqual(selector.note.text(), "CPU: this PyTorch sees no NVIDIA card.")

    def test_a_forced_cpu_is_respected_on_a_machine_with_a_card(self) -> None:
        self.enter(machine())
        selector = self.selector()
        selector.set_request(CPU)
        self.assertEqual(selector.device(), CPU)
        self.assertIn("as chosen", selector.note.text())
        self.assertTrue(selector.alert.isHidden())

    def test_an_explicit_gpu_that_cannot_compute_is_refused_in_words(self) -> None:
        self.enter(machine(BROKEN))
        selector = self.selector()
        selector.set_request(CUDA)
        self.assertIsNone(selector.device())
        self.assertEqual(selector.load_device(), CPU, "a model can still be loaded, on the CPU")
        self.assertIn("cannot be used", selector.blocked_reason())
        self.assertFalse(selector.alert.isHidden())
        self.assertIn("#b00020", selector.alert.styleSheet())

    def test_an_explicit_gpu_on_an_unmeasured_build_runs_with_a_reservation(self) -> None:
        self.enter(machine(GOOD, UNMEASURED))
        selector = self.selector()
        selector.set_request(CUDA)
        self.assertEqual(selector.device(), CUDA)
        self.assertFalse(selector.alert.isHidden())
        self.assertEqual(selector.blocked_reason(), "")

    def test_while_the_card_is_checked_actions_wait_and_cpu_does_not(self) -> None:
        finish = self.unchecked_machine()
        selector = self.selector()
        events = []
        selector.resolved.connect(lambda: events.append("resolved"))
        self.assertTrue(selector.pending())
        self.assertIn("Checking", selector.note.text())
        self.assertTrue(selector.alert.isHidden())
        selector.when_known(lambda: events.append("load"))
        self.assertEqual(events, [], "nothing runs before the check ends")
        self.assertIn("Checking the graphics card", selector.blocked_reason())
        finish()
        self.assertEqual(events, ["load", "resolved"])
        self.assertFalse(selector.pending())
        self.assertEqual(selector.blocked_reason(), "")
        self.assertEqual(selector.device(), CUDA)
        selector.when_known(lambda: events.append("now"))
        self.assertEqual(events[-1], "now", "once known, an action runs at once")

    def test_choosing_the_cpu_during_the_check_releases_what_waited(self) -> None:
        self.unchecked_machine()
        selector = self.selector()
        done = []
        selector.when_known(lambda: done.append(selector.load_device()))
        selector.set_request(CPU)
        self.assertEqual(done, [CPU])
        self.assertFalse(selector.pending())

    def test_a_run_started_during_the_check_waits_for_it(self) -> None:
        self.unchecked_machine()
        selector = self.selector()
        with patch.object(self.qt, "_wait_for_gpu_check", return_value=GOOD) as wait:
            self.assertEqual(selector.device(), CUDA)
        wait.assert_called_once()

    def test_the_check_runs_off_the_interface_thread_and_reports_back_on_it(self) -> None:
        threads = []

        def probe():
            threads.append(threading.current_thread())
            return GOOD

        self.enter(machine(probe=None))
        with patch.object(self.qt, "_gpu_check", None), patch.object(self.qt, "_gpu_check_thread", None), \
                patch.object(_device, "probe_cuda", probe):
            first, second = self.selector(), self.selector()
            reported, loaded = [], []
            first.resolved.connect(lambda: reported.append(threading.current_thread()))
            second.when_known(lambda: loaded.append(second.load_device()))
            self.qt._gpu_check_thread.join()
            self.assertEqual(self.qt._wait_for_gpu_check(), GOOD)
            self.app.processEvents()
            self.assertEqual(len(threads), 1, "one check per process, whatever the number of docks")
            self.assertIsNot(threads[0], threading.main_thread(), "the check ran on its own thread")
            self.assertTrue(reported, "the selector was told")
            self.assertEqual(set(reported), {threading.main_thread()}, "on the interface thread")
            self.assertEqual(loaded, [CUDA], "what waited for the check ran once")
            self.assertFalse(first.pending())
            self.assertIn("Test card", first.note.text())

    def test_copy_diagnostics_puts_a_text_without_the_home_folder_on_the_clipboard(self) -> None:
        self.enter(machine(BROKEN))
        self.enter(patch.object(_device, "_driver_version", return_value="581.95"))
        selector = self.selector()
        selector.diagnostics_button.click()
        text = QApplication.clipboard().text()
        self.assertEqual(text, selector.diagnostics_text())
        self.assertIn("Device asked: auto", text)
        self.assertIn("Device used: cpu", text)
        self.assertIn("GPU check: failed", text)
        self.assertNotIn(str(Path.home()), text)
        self.assertEqual(selector.diagnostics_button.text(), "Diagnostics copied")
        self.assertTrue(selector.diagnostics_button.toolTip())

    def test_when_the_clipboard_is_held_the_diagnostics_are_shown_instead(self) -> None:
        from qtpy.QtWidgets import QTextEdit

        self.enter(machine())
        self.enter(patch.object(_device, "_driver_version", return_value="581.95"))
        selector = self.selector()
        held = type("Clipboard", (), {"setText": lambda self, text: None, "text": lambda self: ""})()
        with patch.object(self.qt.QApplication, "clipboard", return_value=held):
            selector.diagnostics_button.click()
        self.assertEqual(selector.diagnostics_button.text(), "Copy diagnostics", "nothing is claimed")
        dialog = selector._diagnostics_dialog
        self.widgets.append(dialog)
        self.assertFalse(dialog.isHidden())
        self.assertEqual(dialog.findChild(QTextEdit).toPlainText(), selector.diagnostics_text())

    def test_the_cpu_retry_sets_the_cpu_then_asks_for_the_run(self) -> None:
        self.enter(machine())
        selector = self.selector()
        self.assertTrue(selector.retry_button.isHidden())
        events = []
        selector.resolved.connect(lambda: events.append(("resolved", selector.request())))
        selector.cpu_retry_requested.connect(lambda: events.append(("retry", selector.request())))
        selector.offer_cpu_retry()
        self.assertFalse(selector.retry_button.isHidden())
        selector.retry_button.click()
        self.assertEqual(events, [("resolved", CPU), ("retry", CPU)], "the models reload before the run is asked")
        self.assertTrue(selector.retry_button.isHidden())


class DockDeviceTests(_QtCase):
    def setUp(self) -> None:
        super().setUp()
        self.viewer = _Viewer()
        self._directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.enter(patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": str(Path(self._directory.name) / "outputs")}))

    def dock(self, key, devices=("cpu", "cuda")):
        import importlib

        module_name, class_name = DOCKS[key]
        module = importlib.import_module(module_name)
        with patch.object(module, "available_devices", return_value=devices):
            widget = getattr(module, class_name)(self.viewer, autoload_defaults=False)
        self.widgets.append(widget)
        return widget

    def movie(self, frames=40):
        import tifffile

        path = Path(self._directory.name) / "clip" / "movie.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, np.zeros((frames, 8, 8), dtype=np.uint8),
                         metadata={"axes": "QYX"}, photometric="minisblack")
        return path

    def seg(self):
        widget = self.dock("seg")
        widget._array = np.zeros((40, 8, 8), dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = self.movie()
        widget._movie_layer_name = "movie"
        widget._predictor = object()
        widget._soma_predictor = object()
        widget._auto_save.setChecked(False)
        widget._refresh_range()
        return widget

    def bud(self, loaded_on=CUDA):
        from branch.bud.config import BudConfig

        widget = self.dock("bud")
        widget._frames = np.zeros((40, 8, 8), dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = self.movie()
        widget._movie_layer_name = "movie"
        widget._predictor = object()
        widget._checkpoint_config = BudConfig()
        widget._loaded_device = loaded_on
        widget._reload_model = widget._start_artifact_load
        widget._auto_save.setChecked(False)
        widget._refresh_range()
        return widget

    def tot(self, loaded_on=CUDA):
        from branch_napari._core import validate_tot_input
        from tests.napari.test_tot_worker import SHAPE, _models

        widget = self.dock("tot")
        widget._frames = np.zeros((200,) + SHAPE, dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = self.movie()
        widget._movie_layer_name = "movie"
        widget._axis_assertion.setChecked(True)
        widget._reset_frame_range(validate_tot_input(widget._frames.shape, "TYX"))
        widget._models = _models()
        widget._models.device = loaded_on
        widget._auto_save.setChecked(False)
        widget._refresh_range()
        return widget

    # ------------------------------------------------------------- layout

    def test_every_dock_keeps_the_device_under_advanced_and_alerts_only_when_needed(self) -> None:
        self.enter(machine())
        for key in DOCKS:
            with self.subTest(dock=key):
                widget = self.dock(key)
                device = widget._device
                self.assertIsInstance(device, self.qt.DeviceSelector)
                self.assertEqual(device.request(), AUTO)
                content = widget._advanced.content
                for piece in (device, device.note, device.diagnostics_button):
                    self.assertTrue(content.isAncestorOf(piece))
                    self.assertTrue(piece.toolTip().strip())
                layout = widget.layout()
                self.assertEqual(
                    layout.indexOf(device.alert), layout.indexOf(widget._relation_alert) + 1,
                    "the device alert sits with the other alerts, above Run",
                )
                self.assertEqual(layout.indexOf(device.copy_line_button), layout.indexOf(device.alert) + 1)
                self.assertTrue(device.copy_line_button.isHidden())
                self.assertLess(layout.indexOf(device.alert), layout.indexOf(widget._controls))
                self.assertTrue(device.alert.isHidden(), "no alert on a measured card that computes")
                self.assertEqual(layout.indexOf(device.retry_button), layout.indexOf(widget._errors) + 1)
                self.assertTrue(device.retry_button.isHidden())
                self.assertLess(layout.indexOf(device.retry_button), layout.indexOf(widget._saved_note),
                                "the saved line stays the last line")

    def test_an_unmeasured_build_shows_its_alert_in_the_default_view(self) -> None:
        self.enter(machine(GOOD, UNMEASURED))
        for key in DOCKS:
            with self.subTest(dock=key):
                widget = self.dock(key)
                self.assertFalse(widget._device.alert.isHidden())
                self.assertIn("not a build BRANCH was measured with", widget._device.alert.text())

    # ---------------------------------------------------------------- SEG

    def test_seg_reads_the_device_once_for_the_worker_and_the_manifest(self) -> None:
        self.enter(machine())
        seg = self.seg()
        captured = {}
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker(captured)):
            seg._on_run()
        self.assertEqual(captured["device"], CUDA)
        self.assertEqual(seg._pending_device, CUDA)
        self.assertFalse(seg._device.isEnabled(), "the device cannot change under a run")
        seg._worker = None
        seg._on_finished()
        self.assertTrue(seg._device.isEnabled())
        # The result of that run keeps its device, whatever is chosen afterwards.
        seg._result_device = seg._pending_device
        seg._device.set_request(CPU)
        self.assertEqual(seg._result_device, CUDA)
        self.assertNotEqual(
            seg._seg_cache_signature(seg._frame_range(), CUDA), seg._seg_cache_signature(seg._frame_range()),
            "a result computed on one device is not reused for a run on another",
        )

    def test_seg_refuses_a_run_on_a_gpu_that_cannot_compute(self) -> None:
        self.enter(machine(BROKEN))
        seg = self.seg()
        seg._device.set_request(CUDA)
        self.assertIn("cannot be used", seg._controls._blocked_reason)
        captured = {}
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker(captured)):
            seg._on_run()
        self.assertEqual(captured, {}, "nothing starts")
        self.assertIn("cannot be used", seg._errors._text.toPlainText())
        seg._device.set_request(CPU)
        self.assertEqual(seg._controls._blocked_reason, "")

    def test_seg_offers_the_cpu_after_a_seg_failure_on_the_gpu_and_reruns_there(self) -> None:
        from branch_napari._worker import SegTrackStageError

        self.enter(machine())
        seg = self.seg()
        captured = {}
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker(captured)):
            seg._on_run()
            seg._on_errored(SegTrackStageError("TRACK", ValueError("no skeleton")))
            self.assertTrue(seg._device.retry_button.isHidden(), "TRACK computes on the CPU")
            seg._on_errored(SegTrackStageError("SEG", RuntimeError("CUDA out of memory")))
            self.assertFalse(seg._device.retry_button.isHidden())
            seg._worker = None
            seg._on_finished()
            captured.clear()
            seg._device.retry_button.click()
        self.assertEqual(seg._device.request(), CPU)
        self.assertEqual(captured["device"], CPU, "the same run, from the start, on the CPU")
        self.assertTrue(seg._device.retry_button.isHidden())

    def test_a_failure_carried_out_of_the_worker_is_shown_and_offers_the_cpu(self) -> None:
        """What the dock really receives for an out-of-memory error on the card (see test_worker_failures)."""
        from branch_napari._worker import SegTrackStageError, WorkerFailure

        self.enter(machine())
        seg = self.seg()
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker({})):
            seg._on_run()
        seg._on_errored(WorkerFailure(SegTrackStageError("SEG", RuntimeError("CUDA out of memory"))))
        self.assertIn("SEG failed", seg._controls._status.text())
        self.assertIn("CUDA out of memory", seg._errors._text.toPlainText())
        self.assertNotIn("WorkerFailure", seg._errors._text.toPlainText())
        self.assertFalse(seg._device.retry_button.isHidden())

    def test_no_cpu_retry_is_offered_after_a_failure_on_the_cpu(self) -> None:
        self.enter(machine())
        seg = self.seg()
        seg._device.set_request(CPU)
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker({})):
            seg._on_run()
        seg._on_errored(RuntimeError("something else"))
        self.assertTrue(seg._device.retry_button.isHidden())

    # ------------------------------------------------------ BUD, AGE, TOT

    def test_the_bud_model_waits_for_the_check_of_the_card_then_loads_on_its_answer(self) -> None:
        finish = self.unchecked_machine()
        bud = self.dock("bud")
        captured = {}
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker(captured)):
            bud._load_default_checkpoint()
            self.assertEqual(captured, {}, "no load while the card is being checked")
            self.assertIsNone(bud._checkpoint_worker)
            finish()
        self.assertEqual(captured["device"], CUDA)
        self.assertEqual(bud._loaded_device, CUDA)
        self.assertFalse(bud._device.isEnabled(), "the device cannot change under a load")

    def test_the_seg_age_and_tot_models_wait_for_the_check_too(self) -> None:
        for key, start in (
            ("seg", "_load_default_checkpoint"), ("age", "_load_default_checkpoint"), ("tot", "_load_default_models"),
        ):
            with self.subTest(dock=key):
                finish = self.unchecked_machine()
                widget = self.dock(key)
                captured = {}
                with patch(f"{DOCKS[key][0]}.as_thread_worker", capturing_worker(captured)):
                    getattr(widget, start)()
                    self.assertEqual(captured, {})
                    self.assertIn("Checking the graphics card", widget._device.blocked_reason())
                    finish(BROKEN)
                self.assertEqual(captured["device"], CPU, "a card that cannot compute: the models load on the CPU")
                self._stack.close()

    def test_the_bud_model_follows_the_device(self) -> None:
        self.enter(machine())
        bud = self.bud(loaded_on=CUDA)
        captured = {}
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker(captured)):
            bud._device.set_request(CUDA)
            self.assertEqual(captured, {}, "Automatic and GPU are the same device here: no reload")
            bud._device.set_request(CPU)
        self.assertEqual(captured["artifact"], "bud-default")
        self.assertEqual(captured["device"], CPU)
        self.assertIsNone(bud._predictor, "the model of the other device is dropped")

    def test_the_age_model_follows_the_device(self) -> None:
        self.enter(machine())
        age = self.dock("age")
        age._predictor = object()
        age._loaded_device = CUDA
        age._reload_model = age._start_artifact_load
        captured = {}
        with patch("branch_napari._age_widget.as_thread_worker", capturing_worker(captured)):
            age._device.set_request(CPU)
        self.assertEqual(captured["artifact"], "age-default")
        self.assertEqual(captured["device"], CPU)

    def test_the_tot_models_follow_the_device(self) -> None:
        self.enter(machine())
        tot = self.tot(loaded_on=CUDA)
        captured = {}
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker(captured)):
            tot._device.set_request(CUDA)
            self.assertEqual(captured, {})
            tot._device.set_request(CPU)
        self.assertEqual(captured["device"], CPU)

    def test_the_bud_cpu_retry_reloads_the_model_then_runs(self) -> None:
        self.enter(machine())
        bud = self.bud(loaded_on=CUDA)
        loads, runs = {}, {}
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker(runs)):
            bud._on_run()
        self.assertEqual(bud._pending_device, CUDA)
        bud._on_errored(RuntimeError("CUDA error: device-side assert"))
        self.assertFalse(bud._device.retry_button.isHidden())
        bud._worker = None
        bud._on_finished()
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker(loads)):
            bud._device.retry_button.click()
        self.assertEqual(loads["device"], CPU, "the model reloads on the CPU first")
        self.assertTrue(bud._run_after_load, "the run waits for that reload")
        # The reload ends with a model: the run starts by itself, once.
        from branch.bud.config import BudConfig

        bud._predictor = object()
        bud._checkpoint_config = BudConfig()
        runs.clear()
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker(runs)):
            bud._on_checkpoint_load_finished(bud._checkpoint_load_id, True, "canonical alias bud-default")
        self.assertIn("frames", runs)
        self.assertEqual(bud._pending_device, CPU)
        self.assertFalse(bud._run_after_load)

    def test_a_failed_reload_does_not_start_the_waiting_run(self) -> None:
        self.enter(machine())
        bud = self.bud(loaded_on=CUDA)
        bud._pending_device = CUDA
        bud._device.offer_cpu_retry()
        runs = {}
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker({})):
            bud._device.retry_button.click()
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker(runs)):
            bud._on_checkpoint_load_finished(bud._checkpoint_load_id, True, "canonical alias bud-default")
        self.assertEqual(runs, {}, "no model, no run")
        self.assertFalse(bud._run_after_load)

    def test_tot_reads_the_device_once_and_offers_the_cpu_after_a_neural_stage_fails(self) -> None:
        self.enter(machine())
        tot = self.tot(loaded_on=CUDA)
        captured = {}
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker(captured)):
            tot._on_run()
        self.assertEqual(captured["device"], CUDA)
        self.assertEqual(tot._pending_device, CUDA)
        self.assertFalse(tot._device.isEnabled())
        tot._on_errored(_stage_error("TRACK"), tot._run_id)
        self.assertTrue(tot._device.retry_button.isHidden(), "TRACK computes on the CPU")
        tot._on_errored(_stage_error("AGE"), tot._run_id)
        self.assertFalse(tot._device.retry_button.isHidden())
        tot._worker = None
        tot._on_finished(tot._run_id)
        self.assertTrue(tot._device.isEnabled())
        loads = {}
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker(loads)):
            tot._device.retry_button.click()
        self.assertEqual(loads["device"], CPU)
        self.assertTrue(tot._run_after_load)


if __name__ == "__main__":
    unittest.main()
