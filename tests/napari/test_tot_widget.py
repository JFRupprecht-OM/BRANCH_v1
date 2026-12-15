"""Headless Qt checks for the BRANCH.TOT dock (owner request, 2026-10-30)."""

from __future__ import annotations

import inspect
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication
except Exception:  # optional plugin dependency
    QApplication = None

from branch_napari._core import TOT_DEFAULT_FRAME_WINDOW, TrainingRelation, training_relation_report
from tests.napari.test_tot_worker import SHAPE, _fakes, _models, _run
from tests.napari.test_widgets import _Viewer, capturing_worker

ALL = ("SEG", "TRACK", "BUD", "AGE")


def _superqt_worker(function, **kwargs):
    """superqt's thread worker, which napari's ``thread_worker`` wraps.

    ``tests/napari/`` shadows the real napari package during discovery, so the
    dock's own ``as_thread_worker`` cannot import ``napari.qt`` here.
    ``ignore_errors``: superqt otherwise re-raises a worker's error inside a Qt
    slot of the main thread, which napari's exception hook shows as a
    notification but which aborts a bare PyQt5 test process. The dock's own
    ``errored`` handler, the thing under test, runs either way.
    """
    from superqt.utils import thread_worker

    return thread_worker(function, ignore_errors=True, **kwargs)


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class TotWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._tot_widget import TotInferenceWidget

        self.TotInferenceWidget = TotInferenceWidget
        self.viewer = _Viewer()
        self.widgets = []
        self._directory = tempfile.TemporaryDirectory()
        self.movie_path = Path(self._directory.name) / "clip" / "movie.tif"
        self.movie_path.parent.mkdir(parents=True)
        self.movie_path.write_bytes(b"stand-in movie bytes")

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()
        self._directory.cleanup()

    def _tot(self, viewer=None):
        widget = self.TotInferenceWidget(
            self.viewer if viewer is None else viewer, autoload_defaults=False
        )
        self.widgets.append(widget)
        return widget

    def _loaded(self, frames=200, models=True):
        """A dock with a movie and (fake) models in place, ready to gate."""
        from branch_napari._core import validate_tot_input

        widget = self._tot()
        rng = np.random.default_rng(7)
        widget._frames = rng.integers(20, 200, size=(frames,) + SHAPE, dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = self.movie_path
        widget._movie_layer_name = "movie"
        widget._axis_assertion.setChecked(True)
        widget._reset_frame_range(validate_tot_input(widget._frames.shape, "TYX"))
        if models:
            widget._models = _models()
        widget._refresh_range()
        return widget

    def _box(self, widget, stage):
        return widget._stage_boxes[stage]

    # ------------------------------------------------------------- layout

    def test_the_default_view_is_compact_and_in_the_order_of_the_work(self) -> None:
        widget = self._tot()
        layout = widget.layout()
        row = layout.itemAt(0).layout()
        self.assertIsNotNone(row, "the movie picker is the first row")
        self.assertGreaterEqual(row.indexOf(widget._clip_selector), 0)
        self.assertGreaterEqual(row.indexOf(widget._pick_movie), 0)
        # The save box with its disk alert under it, directly under Advanced
        # configuration, where the output actions are; the run's summary directly
        # under the box; the save line is the very last item (owner requests,
        # 2026-10-30).
        save_rows = [
            index for index in range(layout.count())
            if layout.itemAt(index).layout() is not None
            and layout.itemAt(index).layout().indexOf(widget._auto_save) >= 0
        ]
        self.assertEqual(len(save_rows), 1, "the save box is in one row of the default view")
        save_row = layout.itemAt(save_rows[0]).layout()
        self.assertLess(save_row.indexOf(widget._auto_save), save_row.indexOf(widget._disk_note))
        order = [
            widget._input_label, widget._axis_assertion, widget._range_label,
            widget._memory_notice, widget._checkpoint_label, widget._relation_alert,
            widget._controls, widget._stage_status, widget._advanced, save_row,
            widget._summary, widget._postprocessing, widget._save, widget._errors,
            widget._saved_note,
        ]
        positions = [
            save_rows[0] if item is save_row else layout.indexOf(item) for item in order
        ]
        self.assertTrue(all(position >= 0 for position in positions), positions)
        self.assertEqual(positions, sorted(positions), "default-view order")
        self.assertEqual(
            positions[order.index(save_row)], positions[order.index(widget._advanced)] + 1,
            "the save box sits directly under Advanced configuration",
        )
        self.assertEqual(
            positions[order.index(widget._summary)], positions[order.index(save_row)] + 1,
            "the run's summary sits directly under the save box",
        )
        self.assertTrue(
            all(layout.itemAt(index).spacerItem() is not None
                for index in range(positions[-1] + 1, layout.count())),
            "nothing but the stretch follows the save line",
        )
        content = widget._advanced.content
        for stage in ALL:
            box = self._box(widget, stage)
            self.assertFalse(content.isAncestorOf(box), f"{stage} is ticked in the default view")
            self.assertTrue(box.toolTip())
        self.assertFalse(widget._auto_save.isHidden(), "saving is a default-view choice")
        self.assertTrue(widget._auto_save.toolTip())
        for hidden in (widget._range_label, widget._stage_status, widget._relation_alert,
                       widget._summary, widget._postprocessing, widget._save,
                       widget._disk_note, widget._saved_note):
            self.assertTrue(hidden.isHidden())
        self.assertIn("seg-default", widget._checkpoint_label.text())
        self.assertIn("age-default", widget._checkpoint_label.text())
        self.assertEqual(widget._controls._run.text(), "Run selected stages")
        self.assertLessEqual(widget.minimumSizeHint().width(), 320)
        widget._advanced.set_expanded(True)
        self.assertLessEqual(widget.minimumSizeHint().width(), 320)

    def test_advanced_holds_the_retry_relation_device_calibration_and_output_folder(self) -> None:
        widget = self._tot()
        content = widget._advanced.content
        self.assertFalse(widget._advanced.is_expanded())
        self.assertEqual(widget._advanced._toggle.text(), "Advanced configuration")
        for name in (
            "_pick_checkpoint", "_training_relation", "_device", "_interval",
            "_pixel_row", "_pixel_column", "_output_label",
        ):
            self.assertTrue(content.isAncestorOf(getattr(widget, name)), name)
        # The save box and its disk estimate left Advanced (owner request, 2026-10-30).
        for name in ("_auto_save", "_disk_note"):
            self.assertFalse(content.isAncestorOf(getattr(widget, name)), name)
        # Canonical models only, no provenance rows, one frame base.
        for absent in ("_banner", "_use_default_model", "_first_frame", "_threshold"):
            self.assertFalse(hasattr(widget, absent), absent)
        self.assertEqual(widget._training_relation.title(), "")
        self.assertTrue(widget._training_relation.toolTip())
        self.assertIn("retry", widget._pick_checkpoint.text().lower())

    def test_the_defaults_are_all_four_stages_over_0_96(self) -> None:
        widget = self._tot()
        self.assertEqual(TOT_DEFAULT_FRAME_WINDOW, 97)
        self.assertEqual(widget._range.text(), "0-96")
        self.assertFalse(widget._range.entire_selected())
        self.assertEqual(widget._stages(), ALL)
        seg = self._box(widget, "SEG")
        self.assertTrue(seg.isChecked())
        self.assertFalse(seg.isEnabled(), "SEG is locked while TRACK or AGE needs it")
        self.assertIn("runs once", seg.toolTip())
        self.assertTrue(widget._auto_save.isChecked(), "saving is on by default")
        self.assertEqual(widget._auto_save.text(), "Save the results automatically")
        for name in ("overall_dynamics.tif", "tip_trajectories.npz", "events.json"):
            self.assertIn(name, widget._auto_save.toolTip())

    # ------------------------------------------------------------- stages

    def test_track_or_age_ticks_and_locks_seg(self) -> None:
        widget = self._loaded()
        seg = self._box(widget, "SEG")
        self._box(widget, "TRACK").setChecked(False)
        self.assertFalse(seg.isEnabled(), "AGE still needs SEG")
        self._box(widget, "AGE").setChecked(False)
        self.assertTrue(seg.isEnabled())
        self.assertEqual(widget._stages(), ("SEG", "BUD"))
        seg.setChecked(False)
        self.assertEqual(widget._stages(), ("BUD",))
        self._box(widget, "BUD").setChecked(False)
        self.assertEqual(widget._stages(), ())
        self.assertEqual(widget._controls._blocked_reason, "Tick at least one stage to run.")
        self._box(widget, "AGE").setChecked(True)
        self.assertTrue(seg.isChecked(), "ticking AGE ticks SEG again")
        self.assertFalse(seg.isEnabled())
        self.assertEqual(widget._stages(), ("SEG", "AGE"))

    def test_the_frame_floor_follows_the_ticked_stages(self) -> None:
        widget = self._loaded()
        widget._range.setText("10-20")
        self.assertIn("AGE needs at least 64 frames", widget._controls._blocked_reason)
        self.assertFalse(widget._range_label.isHidden(), "a refused range is shown")
        self._box(widget, "AGE").setChecked(False)
        self.assertTrue(widget._frame_range().accepted, "TRACK and BUD need two frames")
        self.assertTrue(widget._range_label.isHidden())
        self.assertEqual(widget._controls._blocked_reason, "")
        estimate_without_age = widget._memory.required_bytes
        self._box(widget, "AGE").setChecked(True)
        widget._range.setText("0-96")
        self.assertTrue(widget._frame_range().accepted)
        self.assertIn("TOT needs about", widget._memory_notice.text())
        self.assertIn("GiB of RAM", widget._memory_notice.text(), "the estimate names RAM")
        self.assertIsNotNone(estimate_without_age)

    def test_the_disk_estimate_follows_the_range_and_the_stages(self) -> None:
        from branch_napari._core import tot_disk_estimate

        widget = self._tot()
        self.assertTrue(widget._disk_note.isHidden(), "no estimate without a movie")
        self.assertIsNone(widget._disk)
        widget = self._loaded()
        self.assertEqual(widget._range.text(), "0-96")
        expected = tot_disk_estimate(97, SHAPE, ALL)
        self.assertEqual(widget._disk, expected)
        # The estimate is always one hover away, in the save box's tooltip.
        self.assertIn(expected.message, widget._auto_save.toolTip())
        self.assertIn("34 uint8 RGB planes", widget._auto_save.toolTip())
        # Without AGE the picture has a plane per frame, so the estimate grows.
        self._box(widget, "AGE").setChecked(False)
        self._box(widget, "TRACK").setChecked(False)
        without_age = tot_disk_estimate(97, SHAPE, ("SEG", "BUD"))
        self.assertEqual(widget._disk, without_age)
        self.assertGreater(without_age.raw_bytes, expected.raw_bytes)
        self.assertIn("97 uint8 RGB planes", widget._auto_save.toolTip())
        # A refused range, or no stage at all, leaves no estimate.
        self._box(widget, "AGE").setChecked(True)
        widget._range.setText("10-20")
        self.assertFalse(widget._frame_range().accepted)
        self.assertIsNone(widget._disk)
        self.assertNotIn("Saving writes", widget._auto_save.toolTip())
        widget._range.setText("0-96")
        self.assertIsNotNone(widget._disk)
        for stage in ("AGE", "TRACK", "SEG", "BUD"):
            self._box(widget, stage).setChecked(False)
        self.assertEqual(widget._stages(), ())
        self.assertIsNone(widget._disk)

    def test_the_disk_line_appears_in_orange_only_near_the_free_space(self) -> None:
        """Owner request, 2026-10-30: nothing unless a save nears what is left on disk."""
        from branch_napari._core import DISK_ALERT_FRACTION, disk_alert

        self.assertEqual(DISK_ALERT_FRACTION, 0.20)
        widget = self._loaded()
        widget._output_root = Path(self._directory.name)
        high = widget._disk.high_bytes
        for free, shown in (
            (None, False),          # free space unknown: nothing
            (high * 100, False),    # a save is 1% of the free space
            (high * 5 + 1, False),  # just under a fifth
            (high * 4, True),       # a quarter of the free space
            (high // 2, True),      # more than the free space
        ):
            with self.subTest(free=free), patch(
                "branch_napari._tot_widget.available_disk_bytes", return_value=free
            ):
                widget._refresh_range()
                self.assertEqual(widget._disk_note.isHidden(), not shown)
                if shown:
                    self.assertEqual(widget._disk_note.text(), disk_alert(widget._disk, free))
                    self.assertIn("#b35c00", widget._disk_note.styleSheet(), "orange")
                    self.assertIn(widget._disk.message, widget._disk_note.toolTip())
                else:
                    self.assertEqual(widget._disk_note.text(), "")
        with patch("branch_napari._tot_widget.available_disk_bytes", return_value=high // 2):
            widget._refresh_range()
        self.assertIn("more than the", widget._disk_note.text())

    def test_the_save_box_names_the_automatic_output_folder(self) -> None:
        from branch_napari._core import default_output_root

        widget = self._loaded()
        outputs = Path(self._directory.name) / "outputs"
        with patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": str(outputs)}):
            widget._update_output_label()
            root = default_output_root("tot", "movie")
        self.assertTrue(str(root).startswith(str(outputs)))
        self.assertIn(f"Folder: {root}", widget._auto_save.toolTip())
        self.assertIn(str(root), widget._output_label.text())
        widget._input_path = None
        widget._update_output_label()
        self.assertNotIn("Folder:", widget._auto_save.toolTip())

    def test_a_new_movie_resets_to_0_96_capped_and_describes_itself_without_the_file(self) -> None:
        import tifffile

        widget = self._tot()
        directory = Path(self._directory.name)
        for name, frames in (("long", 400), ("short", 80)):
            path = directory / name / "movie.tif"
            path.parent.mkdir()
            tifffile.imwrite(
                path, np.zeros((frames,) + SHAPE, dtype=np.uint8),
                metadata={"axes": "QYX"}, photometric="minisblack",
            )
        widget._range.setText("5-50")
        widget._set_input(directory / "long" / "movie.tif")
        self.assertEqual(widget._range.text(), "0-96")
        self.assertFalse(widget._input_label.text().startswith("movie.tif"))
        self.assertIn("(400, 24, 32)", widget._input_label.text())
        self.assertEqual(widget._input_label.toolTip(), str(directory / "long" / "movie.tif"))
        widget._set_input(directory / "short" / "movie.tif")
        self.assertEqual(widget._range.text(), "0-79", "capped to the 80-frame movie")
        self.assertTrue(widget._frame_range().accepted)

    # --------------------------------------------------------------- gate

    def test_the_gate_names_what_is_missing(self) -> None:
        from branch_napari._worker import GET_MODELS_BUTTON_TEXT

        widget = self._tot()
        self.assertEqual(widget._controls._blocked_reason, "Load a grayscale TYX movie.")
        widget = self._loaded(models=False)
        self.assertIn("not loaded", widget._controls._blocked_reason)
        widget._models_worker = object()
        widget._refresh_gate()
        self.assertIn("Loading the canonical", widget._controls._blocked_reason)
        widget._models_worker = None
        widget._models = _models(age=False)
        widget._refresh_gate()
        self.assertIn("AGE", widget._controls._blocked_reason)
        self.assertIn(GET_MODELS_BUTTON_TEXT, widget._controls._blocked_reason)
        self.assertNotIn("branch.models fetch", widget._controls._blocked_reason)
        self.assertFalse(widget._controls._run.isEnabled())
        # A missing model blocks only the stages that need it.
        self._box(widget, "AGE").setChecked(False)
        self.assertEqual(widget._controls._blocked_reason, "")
        self.assertTrue(widget._controls._run.isEnabled())
        self.assertEqual(widget._controls._status.text(), "Ready for inference.")

    def test_the_model_line_names_the_canonical_models_or_the_install_route(self) -> None:
        from branch_napari._worker import (
            GET_MODELS_BUTTON_TEXT, MODEL_INSTALL_COMMAND, MODEL_RECORD_URL,
        )

        widget = self._loaded(models=False)
        widget._models_load_id = 3
        widget._on_models_loaded(_models(), 3)
        widget._on_models_load_finished(3)
        text = widget._checkpoint_label.text()
        for alias in ("seg-default", "seg-soma-default", "bud-default", "age-default"):
            self.assertIn(alias, text)
        # Just the names (owner request, 2026-10-30).
        self.assertEqual(
            text, "<b>Models:</b> seg-default, seg-soma-default, bud-default and age-default"
        )
        self.assertNotIn("verified", text)
        self.assertNotIn("canonical", text)
        self.assertNotIn("provenance warning", text)
        self.assertEqual(widget._controls._status.text(), "Ready for inference.")
        widget._models_load_id = 4
        widget._on_models_loaded(_models(age=False), 4)
        line = widget._checkpoint_label.text()
        panel = widget._errors._text.toPlainText()
        self.assertIn("Not installed</b> — age-default.", line)
        self.assertIn(GET_MODELS_BUTTON_TEXT, line)
        self.assertIn(MODEL_RECORD_URL, line)
        self.assertFalse(widget._get_models.isHidden())
        self.assertTrue(widget._checkpoint_label.openExternalLinks())
        self.assertIn(GET_MODELS_BUTTON_TEXT, panel)
        self.assertIn(MODEL_INSTALL_COMMAND, panel)
        self.assertNotIn("curl", line + panel)
        self.assertNotIn("branch.models fetch", line + panel)
        # A stale load never overwrites the current one.
        widget._on_models_loaded(_models(), 3)
        self.assertIn(GET_MODELS_BUTTON_TEXT, widget._checkpoint_label.text())

    # ---------------------------------------------------------------- run

    def test_run_passes_the_slice_the_soma_history_and_one_frame_base(self) -> None:
        captured = {}
        widget = self._loaded()
        widget._auto_save.setChecked(False)
        widget._range.setText("10-96")
        self.assertTrue(widget._stage_status.isHidden(), "no stage line before the first run")
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker(captured)):
            widget._on_run()
        self.assertIsNone(widget._automatic_output, "unticked: no folder reserved")
        np.testing.assert_array_equal(captured["frames"], widget._frames[10:97])
        self.assertEqual(captured["soma_history"].shape, (10,) + SHAPE)
        self.assertEqual(captured["frame_offset"], 10)
        self.assertEqual(captured["frames_available"], 200)
        self.assertIs(captured["contrast_frames"], widget._frames)
        self.assertIs(captured["models"], widget._models)
        self.assertEqual(captured["stages"], ALL)
        self.assertEqual(captured["device"], widget._device.device())
        self.assertIsNone(captured["input_sha256"], "hashed on the worker the first time")
        self.assertEqual(captured["source_path"], self.movie_path)
        self.assertFalse(widget._stage_status.isHidden())
        self.assertIn("SEG running", widget._stage_status.text())
        self.assertEqual(widget._controls._blocked_reason, "TOT inference is running.")
        self.assertFalse(widget._controls._run.isEnabled())
        widget._on_cancel()
        self.assertTrue(widget._token.cancelled)
        self.assertTrue(widget._worker.stopped)

    def test_bud_alone_needs_no_soma_history(self) -> None:
        captured = {}
        widget = self._loaded()
        widget._auto_save.setChecked(False)
        for stage in ("TRACK", "AGE", "SEG"):
            self._box(widget, stage).setChecked(False)
        widget._range.setText("10-30")
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker(captured)):
            widget._on_run()
        self.assertEqual(captured["stages"], ("BUD",))
        self.assertIsNone(captured["soma_history"])

    def test_failure_cancellation_and_a_silent_end_are_all_reported(self) -> None:
        from branch_napari._worker import TotInferenceCancelled, TotStageError

        widget = self._loaded()
        widget._auto_save.setChecked(False)
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker({})):
            widget._on_run()
        run_id = widget._run_id
        widget._on_errored(TotStageError("AGE", RuntimeError("CUDA out of memory")), run_id)
        self.assertEqual(widget._controls._status.text(), "Failed at AGE — nothing was written.")
        self.assertIn("CUDA out of memory", widget._errors._text.toPlainText())
        self.assertIn("AGE failed", widget._stage_status.text())
        widget._on_finished(run_id)
        self.assertIsNone(widget._worker)
        self.assertEqual(
            widget._controls._status.text(), "Failed at AGE — nothing was written.",
            "the failure stays readable after the gate reopens",
        )

        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker({})):
            widget._on_run()
        run_id = widget._run_id
        widget._on_errored(TotInferenceCancelled("BUD"), run_id)
        self.assertEqual(widget._controls._status.text(), "Cancelled — nothing was written.")
        widget._on_finished(run_id)

        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker({})):
            widget._on_run()
        run_id = widget._run_id
        widget._on_finished(run_id)  # quit after the last record: no returned, no aborted
        self.assertEqual(widget._controls._status.text(), "Cancelled — nothing was written.")
        self.assertIsNone(widget._worker)
        self.assertTrue(widget._controls._run.isEnabled())

    # ------------------------------------------------------------- layers

    def test_the_picture_is_shown_with_every_stage_hidden_under_it(self) -> None:
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        widget = self._loaded()
        widget._show_result(result)
        layers = self.viewer.layers
        picture = layers["movie — TOT overall dynamics"]
        self.assertTrue(picture.visible)
        self.assertTrue(picture.kwargs["rgb"])
        self.assertEqual(tuple(picture.kwargs["translate"]), (5.0 + 63.0, 0.0, 0.0))
        self.assertEqual(picture.metadata["stages"], list(ALL))
        self.assertIs(layers.selection.active, picture)
        self.assertEqual(self.viewer.dims.steps[0], 68, "the first AGE plane")
        for name, translate in (
            ("membrane mask", 5.0), ("skeleton", 5.0), ("soma mask", 5.0),
            ("bud event labels", 6.0), ("age map", 68.0),
        ):
            layer = layers[f"movie — TOT {name}"]
            with self.subTest(layer=name):
                self.assertFalse(layer.visible, "component layers are hidden")
                self.assertEqual(tuple(layer.kwargs["translate"]), (translate, 0.0, 0.0))
        self.assertEqual(set(np.unique(layers["movie — TOT soma mask"].data)), {0, 2})
        self.assertEqual(layers["movie — TOT bud event labels"].data.dtype, np.uint32)
        self.assertEqual(layers["movie — TOT age map"].kwargs["colormap"], "viridis")
        tips = layers["movie — TOT tip trajectories"]
        self.assertFalse(tips.visible)
        np.testing.assert_array_equal(tips.data[:, 1], [71.0], "absolute frame of local 66")
        self.assertIn("movie — TOT basis trajectories", layers)

    def test_without_age_the_picture_starts_at_the_range(self) -> None:
        result, _, error, _, _ = _run(stages=("SEG", "BUD"))
        self.assertIsNone(error)
        widget = self._loaded()
        widget._show_result(result)
        picture = self.viewer.layers["movie — TOT overall dynamics"]
        self.assertEqual(tuple(picture.kwargs["translate"]), (5.0, 0.0, 0.0))
        self.assertEqual(self.viewer.dims.steps[0], 5)
        self.assertNotIn("movie — TOT age map", self.viewer.layers)
        self.assertNotIn("movie — TOT tip trajectories", self.viewer.layers)

    def test_a_returned_run_is_shown_and_saved_automatically(self) -> None:
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        widget = self._loaded()
        widget._run_id = result.run_id
        widget._pending_stages = result.stages
        widget._pending_range = widget._frame_range()
        destination = Path(self._directory.name) / "out" / "movie__run"
        widget._automatic_output = (result.run_id, destination)
        captured = {}
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker(captured)):
            widget._on_returned(result)
        self.assertIs(widget._result, result)
        self.assertEqual(captured["output_directory"], destination)
        self.assertIs(captured["result"], result)
        self.assertEqual(captured["movie_name"], "movie")
        # Saved automatically, the picture file holds every plane: no plane
        # export and no second copy (owner request, 2026-10-30).
        self.assertTrue(widget._postprocessing.isHidden())
        self.assertTrue(widget._save.isHidden())
        # The summary under the save box, the save line under it at the bottom
        # of the dock; the status line is ready for the next run.
        self.assertFalse(widget._summary.isHidden())
        self.assertTrue(widget._summary.text().startswith("Done — 7 planes"))
        self.assertFalse(widget._saved_note.isHidden())
        self.assertIn("Automatically saving", widget._saved_note.text())
        self.assertIn(str(destination), widget._saved_note.text())
        self.assertEqual(widget._controls._status.text(), "Ready for inference.")
        widget._on_save_returned(destination, result.run_id, True)
        widget._on_save_finished(result.run_id)
        self.assertEqual(
            widget._saved_note.text(),
            f"Analysis and image output automatically saved to {destination}",
        )
        self.assertTrue(widget._summary.text().startswith("Done — 7 planes"))
        self.assertTrue(widget._postprocessing.isHidden())
        self.assertTrue(widget._save.isHidden())
        self.assertEqual(widget._input_sha256, (self.movie_path, "0" * 64))

    def test_a_failed_automatic_save_offers_the_export_and_a_copy_again(self) -> None:
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        widget = self._returning(result, reserved=Path(self._directory.name) / "reserved")
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker({})):
            widget._on_returned(result)
        self.assertTrue(widget._postprocessing.isHidden())
        widget._on_save_error(OSError("disk full"), result.run_id, True)
        widget._on_save_finished(result.run_id)
        self.assertFalse(widget._postprocessing.isHidden())
        self.assertFalse(widget._save.isHidden())
        self.assertTrue(widget._save.isEnabled())
        self.assertEqual(
            widget._controls._status.text(),
            "Automatic save failed; the results remain visible.",
        )

    def test_a_save_that_cannot_start_leaves_the_export_and_the_copy(self) -> None:
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        widget = self._returning(result, reserved=Path(self._directory.name) / "reserved")
        # An earlier run's save still writing; closing the dock quits it.
        widget._save_worker = SimpleNamespace(quit=lambda: None)
        widget._on_returned(result)
        self.assertFalse(widget._postprocessing.isHidden())
        self.assertFalse(widget._save.isHidden())
        self.assertEqual(widget._controls._status.text(), "A save is already in progress.")

    def test_the_summary_counts_planes_tracks_events_and_the_membrane_age(self) -> None:
        """Owner request, 2026-10-30: no "% of pixels valid"."""
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        # 70 frames from 5: AGE planes for frames 68 to 74; one tip track, one
        # event; the fake age is 20 frames on every valid pixel.
        self.assertEqual(
            self.TotInferenceWidget._result_summary(result),
            "Done — 7 planes (frames 68 to 74); TRACK 1 tip track; BUD 1 event; "
            "AGE mean 20.0 frames along the membrane.",
        )
        result, _, error, _, _ = _run(stages=("SEG", "BUD"))
        self.assertIsNone(error)
        self.assertEqual(
            self.TotInferenceWidget._result_summary(result),
            "Done — 70 planes (frames 5 to 74); BUD 1 event.",
        )

    def test_a_returned_run_without_the_save_box_offers_a_copy_and_writes_nothing(self) -> None:
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        widget = self._loaded()
        widget._auto_save.setChecked(False)
        widget._run_id = result.run_id
        widget._pending_stages = result.stages
        widget._pending_range = widget._frame_range()
        self.assertIsNone(widget._automatic_output)
        captured = {}
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker(captured)):
            widget._on_returned(result)
        self.assertIs(widget._result, result)
        self.assertEqual(captured, {}, "no save worker starts")
        self.assertIsNone(widget._save_worker)
        self.assertFalse(widget._save.isHidden())
        self.assertTrue(widget._save.isEnabled(), "Save output copy... is offered instead")
        self.assertNotIn("saving", widget._controls._status.text().lower())

    def _returning(self, result, *, reserved):
        """A dock whose run ``result`` is about to return; ``reserved`` is the Run-time folder."""
        widget = self._loaded()
        widget._run_id = result.run_id
        widget._pending_stages = result.stages
        widget._pending_range = widget._frame_range()
        widget._automatic_output = None if reserved is None else (result.run_id, reserved)
        return widget

    def test_unticking_the_save_box_during_a_run_writes_nothing(self) -> None:
        """The box stays live in the default view, so its state when the run ends wins."""
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        widget = self._returning(result, reserved=Path(self._directory.name) / "reserved")
        widget._auto_save.setChecked(False)  # ticked at Run, unticked during the run
        captured = {}
        with patch("branch_napari._tot_widget.as_thread_worker", capturing_worker(captured)):
            widget._on_returned(result)
        self.assertEqual(captured, {}, "no save worker starts")
        self.assertTrue(widget._save.isEnabled(), "Save output copy... is offered instead")
        self.assertFalse((Path(self._directory.name) / "reserved").exists())

    def test_ticking_the_save_box_during_a_run_saves_to_a_new_folder(self) -> None:
        result, _, error, _, _ = _run()
        self.assertIsNone(error)
        widget = self._returning(result, reserved=None)  # unticked at Run
        widget._auto_save.setChecked(True)
        outputs = Path(self._directory.name) / "outputs"
        captured = {}
        with patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": str(outputs)}), patch(
            "branch_napari._tot_widget.as_thread_worker", capturing_worker(captured)
        ):
            widget._on_returned(result)
        destination = Path(captured["output_directory"])
        self.assertTrue(str(destination).startswith(str(outputs)), destination)
        self.assertEqual(destination.parent.parent.name, "tot")
        self.assertFalse(destination.exists(), "reserved, not yet published")
        self.assertIn("Automatically saving", widget._saved_note.text())

    # ----------------------------------------------------------- relation

    def test_only_a_clear_training_set_match_alerts_and_nothing_otherwise(self) -> None:
        """Owner request, 2026-10-30: no Unknown, no per-stage statement, no SEG sentence."""
        widget = self._loaded()
        # A catalog movie and a browsed one alike: no clear record, so nothing,
        # neither the alert in the default view nor the box under Advanced.
        for clips in ([SimpleNamespace(path=widget._input_path)], []):
            widget._clips = clips
            widget._refresh_training_relation()
            self.assertTrue(widget._relation_alert.isHidden())
            self.assertTrue(widget._training_relation.isHidden())
            self.assertEqual(widget._relation_alert.text(), "")
            self.assertNotIn("SEG", widget._training_relation.evidence_text())
        # A movie inside the SEG training dataset: the alert, as in the SEG dock.
        inside = training_relation_report(
            TrainingRelation.INSIDE_TRAINING,
            "Selected movie is inside catalog dataset 'membrane_training': case/movie.tif",
        )
        with patch("branch_napari._tot_widget.seg_training_warning_for", return_value=inside):
            widget._refresh_training_relation()
            self.assertFalse(widget._relation_alert.isHidden())
            self.assertIn("INSIDE the training data", widget._relation_alert.text())
            self.assertIn("membrane_training", widget._relation_alert.text())
            self.assertFalse(widget._training_relation.isHidden())
            # SEG's training set matters only when SEG runs.
            for stage in ("TRACK", "AGE", "SEG"):
                self._box(widget, stage).setChecked(False)
            self.assertEqual(widget._stages(), ("BUD",))
            self.assertTrue(widget._relation_alert.isHidden())
            self.assertTrue(widget._training_relation.isHidden())
            self._box(widget, "AGE").setChecked(True)
            self.assertFalse(widget._relation_alert.isHidden(), "AGE brings SEG back")

    # ----------------------------------------------------- real threads

    def _wait(self, condition, timeout=60.0):
        deadline = time.monotonic() + timeout
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()
        return condition()

    def test_a_real_worker_run_finishes_on_failure_and_on_success(self) -> None:
        """superqt swallows a RuntimeError from a generator; TOT must still finish."""
        calls: dict = {}
        widget = self._loaded(frames=97)
        widget._range.setText("0-96")
        self.assertTrue(widget._auto_save.isChecked(), "on by default; this run must save")
        with tempfile.TemporaryDirectory() as outputs, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": outputs}
        ):
            patches = [patch(name, value) for name, value in _fakes(calls, fail="AGE").items()]
            patches.append(patch("branch_napari._tot_widget.as_thread_worker", _superqt_worker))
            for item in patches:
                item.start()
            try:
                widget._on_run()
                self.assertTrue(self._wait(lambda: widget._worker is None), "the run never ended")
            finally:
                for item in patches:
                    item.stop()
            self.assertEqual(
                widget._controls._status.text(), "Failed at AGE — nothing was written."
            )
            self.assertTrue(widget._controls._run.isEnabled())
            self.assertIsNone(widget._result)

            calls.clear()
            patches = [patch(name, value) for name, value in _fakes(calls).items()]
            patches.append(patch("branch_napari._tot_widget.as_thread_worker", _superqt_worker))
            for item in patches:
                item.start()
            try:
                widget._on_run()
                self.assertTrue(self._wait(
                    lambda: widget._worker is None and widget._save_worker is None
                    and widget._last_output_path is not None
                ))
            finally:
                for item in patches:
                    item.stop()
            self.assertIsNotNone(widget._result)
            self.assertEqual(widget._result.composite.shape, (97 - 63,) + SHAPE + (3,))
            self.assertIn("movie — TOT overall dynamics", self.viewer.layers)
            saved = widget._last_output_path
            for name in ("overall_dynamics.tif", "tip_trajectories.npz",
                         "basis_trajectories.npz", "events.json", "run_manifest.json"):
                self.assertTrue((saved / name).is_file(), name)
            self.assertEqual(saved.parent.parent.name, "tot")
            self.assertIn("automatically saved", widget._saved_note.text())
            self.assertFalse(widget._saved_note.isHidden())
            self.assertTrue(widget._summary.text().startswith("Done — 34 planes (frames 63 to 96)"))
            self.assertEqual(widget._controls._status.text(), "Ready for inference.")
            self.assertTrue(widget._postprocessing.isHidden(), "saved: no plane export")
            self.assertTrue(widget._save.isHidden(), "saved: no second copy")

    def test_the_class_source_says_ready_for_inference(self) -> None:
        from branch_napari import _tot_widget

        source = inspect.getsource(_tot_widget.TotInferenceWidget)
        self.assertIn("Ready for inference.", source)
        self.assertNotIn("Default model loaded", source)


if __name__ == "__main__":
    unittest.main()
