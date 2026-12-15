"""Headless Qt checks for startup defaults and visible result masks."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication
except Exception:  # optional plugin dependency
    QApplication = None

from branch_napari._core import AGE_DEFAULT_FRAME_WINDOW, DEFAULT_FRAME_WINDOW


class _Layer:
    def __init__(self, data, name, **kwargs):
        self.data = np.asarray(data)
        self.name = name
        self.visible = kwargs.get("visible", True)
        self.opacity = kwargs.get("opacity", 1.0)
        self.metadata = kwargs.get("metadata", {})
        self.kwargs = kwargs


class _Selection:
    active = None


class _Layers:
    def __init__(self):
        self._items = {}
        self.selection = _Selection()

    def __contains__(self, name):
        return name in self._items

    def __getitem__(self, name):
        return self._items[name]

    def __delitem__(self, name):
        del self._items[name]

    def add(self, layer):
        self._items[layer.name] = layer
        self.selection.active = layer
        return layer


class _Dims:
    def __init__(self):
        self.steps = {}

    def set_current_step(self, axis, value):
        self.steps[int(axis)] = int(value)


class _Viewer:
    def __init__(self):
        self.layers = _Layers()
        self.dims = _Dims()

    def add_image(self, data, name, **kwargs):
        return self.layers.add(_Layer(data, name, **kwargs))

    def add_labels(self, data, name, **kwargs):
        return self.layers.add(_Layer(data, name, **kwargs))

    def add_points(self, data, name, **kwargs):
        return self.layers.add(_Layer(data, name, **kwargs))

    def add_tracks(self, data, name, **kwargs):
        return self.layers.add(_Layer(data, name, **kwargs))


class _Signal:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)


class _IdleWorker:
    def __init__(self):
        self.returned = _Signal()
        self.errored = _Signal()
        self.finished = _Signal()
        self.yielded = _Signal()
        self.aborted = _Signal()
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True

    def quit(self):
        self.stopped = True


def capturing_worker(captured):
    """A ``as_thread_worker`` replacement that records the run keyword arguments."""

    def _factory(function):
        def _build(**kwargs):
            captured.update(kwargs)
            return _IdleWorker()
        return _build

    return _factory


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class WidgetDefaultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._bud_widget import BudInferenceWidget
        from branch_napari._seg_widget import SegInferenceWidget

        self.BudInferenceWidget = BudInferenceWidget
        self.SegInferenceWidget = SegInferenceWidget
        self.viewer = _Viewer()
        self.widgets = []

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()

    def _seg(self):
        widget = self.SegInferenceWidget(self.viewer, autoload_defaults=False)
        self.widgets.append(widget)
        return widget

    def _bud(self):
        widget = self.BudInferenceWidget(self.viewer, autoload_defaults=False)
        self.widgets.append(widget)
        return widget

    def test_widget_defaults_and_the_removal_of_the_frozen_scope_control(self) -> None:
        seg = self._seg()
        bud = self._bud()
        for widget in (seg, bud):
            # The scope combo was frozen on "Full movie" and could never be
            # changed; the frame range below it does the same job for real. It
            # starts on the first 11 frames as a time interval; the entire movie
            # is the other radio button (owner decision 2026-10-30).
            self.assertFalse(hasattr(widget, "_scope"))
            self.assertEqual(widget._range.text(), "0-10")
            self.assertFalse(widget._range.entire_selected())
            self.assertTrue(widget._auto_save.isChecked())
        # SEG's mask and skeleton are not choices (TRACK needs both), so the
        # boxes that could never be unticked are gone; the threshold remains.
        self.assertFalse(hasattr(seg, "_use_threshold"))
        self.assertFalse(hasattr(seg, "_skeletonize"))
        self.assertEqual(seg._threshold.value(), 0.3)

    def test_advanced_sections_are_collapsed_and_every_option_has_help(self) -> None:
        from qtpy.QtWidgets import QLabel

        seg = self._seg()
        bud = self._bud()
        for widget in (seg, bud):
            self.assertFalse(widget._advanced.is_expanded())
            self.assertTrue(widget._advanced.content.isHidden())
            self.assertTrue(widget._advanced.content.isAncestorOf(widget._device))
            widget._advanced.set_expanded(True)
            self.assertFalse(widget._advanced.content.isHidden())
            widget._advanced.set_expanded(False)
            for label in widget.findChildren(QLabel):
                if label.buddy() is not None:
                    self.assertTrue(label.toolTip().strip(), label.text())

        self.assertTrue(seg._advanced.content.isAncestorOf(seg._threshold))
        self.assertTrue(seg._advanced.content.isAncestorOf(seg._profile_note))
        for value in ("256", "40", "5"):
            self.assertIn(value, seg._profile_note.text(), "the fixed profile is stated")
        self.assertFalse(bud._advanced.content.isAncestorOf(bud._min_area))
        self.assertTrue(bud._postprocessing.isAncestorOf(bud._threshold))
        self.assertTrue(bud._postprocessing.isAncestorOf(bud._min_area))
        self.assertTrue(bud._postprocessing.isAncestorOf(bud._recompute))
        self.assertTrue(bud._postprocessing.isHidden())
        self.assertIn("different probability and area thresholds",
                      bud._postprocessing_prompt.text())
        self.assertFalse(hasattr(bud, "_sequence_id"), "sequence_id is derived from the movie")

        options = (
            seg._clip_selector, seg._pick_movie, seg._axis_assertion, seg._pick_checkpoint,
            seg._range, seg._device, seg._threshold,
            seg._controls._run, seg._controls._cancel, seg._recompute,
            seg._auto_save, seg._save, seg._advanced._toggle,
            bud._clip_selector, bud._pick_movie, bud._axis_assertion, bud._pick_checkpoint,
            bud._use_default_model, bud._range,
            bud._device, bud._first_frame, bud._interval, bud._pixel_row,
            bud._pixel_column, bud._threshold, bud._min_area,
            bud._controls._run, bud._controls._cancel, bud._recompute,
            bud._auto_save, bud._save, bud._advanced._toggle,
        )
        for option in options:
            self.assertTrue(option.toolTip().strip(), type(option).__name__)

    def test_the_default_view_is_compact_with_one_model_line(self) -> None:
        """No numbered steps: movie, frames, one model line, run. The rest is below."""
        from qtpy.QtWidgets import QSizePolicy

        seg = self._seg()
        bud = self._bud()
        for widget in (seg, bud):
            for header in ("_movie_header", "_model_header", "_inference_header"):
                self.assertFalse(hasattr(widget, header), header)
            layout = widget.layout()
            # The picker row comes first and holds the catalog combo and Browse.
            row = layout.itemAt(0).layout()
            self.assertIsNotNone(row, "the movie picker is the first row")
            self.assertGreaterEqual(row.indexOf(widget._clip_selector), 0)
            self.assertGreaterEqual(row.indexOf(widget._pick_movie), 0)
            order = [
                widget._input_label, widget._axis_assertion, widget._range_label,
                widget._memory_notice, widget._checkpoint_label, widget._relation_alert,
                widget._controls, widget._advanced, widget._save, widget._errors,
                widget._summary, widget._saved_note,
            ]
            positions = [layout.indexOf(item) for item in order]
            self.assertTrue(all(position >= 0 for position in positions), positions)
            self.assertEqual(positions, sorted(positions), "default-view order")
            self.assertEqual(
                layout.indexOf(widget._memory_notice),
                layout.indexOf(widget._range_label) + 1,
                "the memory estimate sits directly under the range refusal line",
            )
            self.assertTrue(widget._range_label.isHidden(),
                            "the range is restated only when it is refused")
            self.assertEqual(
                layout.indexOf(widget._relation_alert),
                layout.indexOf(widget._checkpoint_label) + 1,
                "the relation alert sits directly under the model line",
            )
            self.assertTrue(widget._relation_alert.isHidden(), "no alert without a warning")
            self.assertEqual(widget._advanced._toggle.text(), "Advanced configuration")
            self.assertIn("Model", widget._checkpoint_label.text())
            self.assertEqual(
                widget._input_label.sizePolicy().horizontalPolicy(),
                QSizePolicy.Ignored,
                "wrapped path/status labels must not impose a wide dock minimum",
            )
            self.assertLessEqual(
                widget.minimumSizeHint().width(), 320,
                "the widget must remain narrowable inside Napari",
            )
        self.assertIn("seg-default", seg._checkpoint_label.text())
        self.assertIn("seg-soma-default", seg._checkpoint_label.text())
        self.assertIn("retry canonical", seg._pick_checkpoint.text().lower())
        self.assertFalse(hasattr(seg, "_track_runtime_label"))
        self.assertEqual(seg._controls._run.text(), "Run SEG + TRACK")
        self.assertIn("TRACK", seg._controls._run.toolTip())
        self.assertTrue(seg._seg_stage_progress.toolTip())
        self.assertTrue(seg._track_stage_progress.toolTip())
        for row in seg._stage_rows():
            self.assertTrue(row.isHidden(), "stage progress appears from the first run on")
        self.assertIn("bud-default", bud._checkpoint_label.text())
        self.assertIn("alternative", bud._pick_checkpoint.text().lower())
        self.assertEqual(bud._use_default_model.text(), "Use default model")

    def test_model_actions_provenance_and_saving_live_under_advanced(self) -> None:
        seg = self._seg()
        bud = self._bud()
        for widget in (seg, bud):
            content = widget._advanced.content
            for name in (
                "_pick_checkpoint", "_banner", "_training_relation",
                "_device", "_auto_save", "_output_label",
            ):
                self.assertTrue(content.isAncestorOf(getattr(widget, name)), name)
            self.assertFalse(widget._advanced.is_expanded())
            inner = content.layout()
            self.assertLess(
                inner.indexOf(widget._banner), inner.indexOf(widget._training_relation),
                "provenance rows before the relation box",
            )
            self.assertLess(
                inner.indexOf(widget._training_relation), inner.indexOf(widget._auto_save),
                "automatic saving is the last Advanced item",
            )
        self.assertTrue(bud._advanced.content.isAncestorOf(bud._use_default_model))
        self.assertFalse(seg._advanced.content.isAncestorOf(seg._recompute))
        self.assertFalse(bud._advanced.content.isAncestorOf(bud._postprocessing))

    def test_the_model_line_never_points_at_the_provenance_rows(self) -> None:
        """The banner stays under Advanced; the model line does not count its warnings.

        Owner request, 2026-10-30: no "N provenance warnings" clause on the SEG or
        BUD model line, even when banner rows warn.
        """
        from types import SimpleNamespace

        from branch_napari._core import ProvenanceStatement
        from branch_napari._examples import DefaultCheckpoint

        seg = self._seg()
        bud = self._bud()
        for widget in (seg, bud):
            self.assertFalse(hasattr(widget, "_provenance_suffix"))
            self.assertFalse(hasattr(widget._banner, "warning_count"))
        warning_rows = [
            ProvenanceStatement("Status", "promoted"),
            ProvenanceStatement("Functional gate", "failed", warning=True),
        ]
        # SEG: a loaded canonical bundle whose banner carries warning rows.
        accepted = SimpleNamespace(accepted=True, reason="")
        membrane = SimpleNamespace(
            path=Path("cache") / "membrane.safetensors", predictor=object(),
            metadata={"threshold": 0.3}, contract=accepted, promotion_record=None,
        )
        soma = SimpleNamespace(
            path=Path("cache") / "soma.safetensors", predictor=object(),
            metadata={}, contract=accepted, promotion_record=None,
        )
        with patch("branch_napari._seg_widget.seg_provenance_statements",
                   return_value=list(warning_rows)):
            seg._on_checkpoint_loaded(
                SimpleNamespace(membrane=membrane, soma=soma), seg._checkpoint_load_id, True
            )
        self.assertIn("seg-default", seg._checkpoint_label.text())
        self.assertNotIn("provenance warning", seg._checkpoint_label.text())
        # BUD: the canonical portable artifact, whose banner also warns.
        postprocessing = SimpleNamespace(probability_threshold=0.5, min_area_px=12)
        payload = SimpleNamespace(
            path=Path("cache") / "bud" / "model.safetensors", predictor=object(),
            payload={}, config=SimpleNamespace(postprocessing=postprocessing),
            model_card=None, runtime_kind="portable_historical",
        )
        with patch("branch_napari._bud_widget.bud_provenance_statements",
                   return_value=list(warning_rows)):
            bud._on_checkpoint_loaded(
                payload, bud._checkpoint_load_id,
                DefaultCheckpoint(True, "bud", Path("bud-default"), source="canonical"),
                True,
            )
        self.assertIn("bud-default", bud._checkpoint_label.text())
        self.assertNotIn("provenance warning", bud._checkpoint_label.text())

    def test_use_default_model_reloads_the_canonical_bud_artifact(self) -> None:
        from branch_napari._worker import BUD_DEFAULT_ALIAS

        captured = {}
        bud = self._bud()
        self.assertTrue(bud._use_default_model.isEnabled())
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker(captured)):
            bud._use_default_model.click()
        self.assertEqual(captured["artifact"], BUD_DEFAULT_ALIAS)
        self.assertFalse(bud._pick_checkpoint.isEnabled(), "no second load while one is pending")
        self.assertFalse(bud._use_default_model.isEnabled())
        self.assertIn(f"loading canonical {BUD_DEFAULT_ALIAS}", bud._checkpoint_label.text())
        bud._on_checkpoint_load_finished(bud._checkpoint_load_id, True, "canonical alias")
        self.assertTrue(bud._pick_checkpoint.isEnabled())
        self.assertTrue(bud._use_default_model.isEnabled())

    def test_seg_saves_with_the_fixed_promoted_profile(self) -> None:
        """The six locked controls are gone; the manifest still records the profile."""
        from branch_napari._worker import SegRunResult

        captured = {}
        seg = self._seg()
        seg._array = np.zeros((3, 8, 8), dtype=np.uint8)
        seg._detected_axes = "TYX"
        seg._input_path = Path("clip") / "movie.tif"
        seg._movie_layer_name = "clip"
        seg._checkpoint_path = Path("membrane.safetensors")
        seg._soma_checkpoint_path = Path("soma.safetensors")
        seg._result = SegRunResult(
            probability=np.full((3, 8, 8), 0.8, dtype=np.float32),
            binary=np.ones((3, 8, 8), dtype=bool),
            skeleton=np.ones((3, 8, 8), dtype=bool),
            input_shape=(3, 8, 8),
            run_id=seg._run_id,
        )
        seg._result_settings = seg._settings_signature()
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker(captured)):
            seg._start_save(Path("destination"), seg._run_id, automatic=False)
        self.assertEqual(captured["patch_size"], (256, 256))
        self.assertEqual(captured["margin"], (40, 40))
        self.assertEqual(captured["coefficient"], (5.0, 5.0))
        self.assertEqual(captured["batch_size"], 5)
        self.assertEqual(captured["threshold"], 0.3)
        self.assertIs(captured["skeletonize"], True)

    def test_default_movie_does_not_show_generated_soma_before_inference(self) -> None:
        import tifffile

        from branch_napari._examples import ExampleMovie

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": str(Path(directory) / "outputs")}
        ):
            movie = Path(directory) / "demo_clip" / "movie.tif"
            movie.parent.mkdir()
            tifffile.imwrite(
                movie,
                np.zeros((3, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"},
                photometric="minisblack",
            )
            soma = movie.parent / "skeleton" / "soma.tif"
            soma.parent.mkdir()
            tifffile.imwrite(
                soma,
                np.full((3, 8, 8), 0.75, dtype=np.float32),
                metadata={"axes": "QYX"},
                photometric="minisblack",
            )
            example = ExampleMovie(True, path=movie, directory=movie.parent.name)
            with patch(
                "branch_napari._seg_widget.resolve_example", return_value=example
            ), patch.object(self.SegInferenceWidget, "_load_default_checkpoint"):
                seg = self.SegInferenceWidget(self.viewer)
                self.widgets.append(seg)
                self.assertIn("demo_clip — membrane signal", self.viewer.layers)
                self.assertNotIn("demo_clip — soma probability", self.viewer.layers)
            with patch(
                "branch_napari._bud_widget.resolve_example", return_value=example
            ), patch.object(self.BudInferenceWidget, "_load_default_checkpoint"):
                bud = self.BudInferenceWidget(self.viewer)
                self.widgets.append(bud)
                self.assertIn("demo_clip — membrane signal", self.viewer.layers)
                self.assertNotIn("demo_clip — soma probability", self.viewer.layers)
            membrane_layer = self.viewer.layers["demo_clip — membrane signal"]
            self.assertTrue(membrane_layer.visible)
            self.assertTrue(membrane_layer.metadata["inference_input"])

    def test_seg_result_mask_is_visible_and_active(self) -> None:
        from branch_napari._worker import SegRunResult

        widget = self._seg()
        result = SegRunResult(
            probability=np.full((2, 8, 8), 0.8, dtype=np.float32),
            binary=np.ones((2, 8, 8), dtype=bool),
            skeleton=None,
            input_shape=(2, 8, 8),
            run_id=1,
        )
        widget._show_result(result)
        mask_name = "movie — SEG mask"
        probability_name = "movie — SEG probability"
        mask = self.viewer.layers[mask_name]
        self.assertTrue(mask.visible)
        self.assertEqual(mask.metadata["branch_role"], "output_mask")
        self.assertIs(self.viewer.layers.selection.active, mask)
        self.assertFalse(self.viewer.layers[probability_name].visible)

    def test_track_outputs_use_clear_layer_names_and_native_track_tables(self) -> None:
        from branch.track import SequenceMetadata
        from branch_napari._worker import SegRunResult

        widget = self._seg()
        seg_result = SegRunResult(
            probability=np.full((3, 8, 8), 0.8, dtype=np.float32),
            binary=np.ones((3, 8, 8), dtype=bool),
            skeleton=np.ones((3, 8, 8), dtype=bool),
            input_shape=(3, 8, 8),
            run_id=1,
            soma_probability=np.ones((3, 8, 8), dtype=np.float32),
            soma_mask=np.ones((3, 8, 8), dtype=bool),
        )
        tables = {
            "tip": np.array([[1.0, 0.0, 2.0, 3.0], [1.0, 1.0, 3.0, 4.0]]),
            "basis": np.array([[2.0, 0.0, 4.0, 5.0]]),
        }
        track_result = SimpleNamespace(
            track_table=lambda kind: tables[kind],
            metadata=SequenceMetadata(
                sequence_id="movie",
                frame_indices=[5, 6, 7],
            ),
        )
        widget._result_range = SimpleNamespace(start=5)
        widget._show_result(seg_result)
        widget._show_track_result(np.ones((3, 8, 8), dtype=np.uint8), track_result)

        semantic = "movie — TRACK semantic skeleton"
        tips = "movie — TRACK tip trajectories"
        bases = "movie — TRACK basis trajectories"
        self.assertEqual(
            {semantic, tips, bases}.issubset(widget._owned_result_layer_names),
            True,
        )
        self.assertEqual(
            self.viewer.layers[semantic].metadata["branch_role"],
            "track_semantic_skeleton",
        )
        expected_tips = tables["tip"].copy()
        expected_tips[:, 1] += 5
        expected_bases = tables["basis"].copy()
        expected_bases[:, 1] += 5
        np.testing.assert_array_equal(self.viewer.layers[tips].data, expected_tips)
        np.testing.assert_array_equal(self.viewer.layers[bases].data, expected_bases)

    def test_track_failure_keeps_a_valid_seg_result_and_layers(self) -> None:
        from branch_napari._worker import SegRunResult, SegTrackStageError

        widget = self._seg()
        result = SegRunResult(
            probability=np.full((3, 8, 8), 0.8, dtype=np.float32),
            binary=np.ones((3, 8, 8), dtype=bool),
            skeleton=np.ones((3, 8, 8), dtype=bool),
            input_shape=(3, 8, 8),
            run_id=1,
            soma_probability=np.ones((3, 8, 8), dtype=np.float32),
            soma_mask=np.ones((3, 8, 8), dtype=bool),
        )
        widget._run_id = 1
        widget._pending_range = widget._frame_range()
        widget._accept_seg_result(result)
        mask_name = widget._result_layer_name("mask")
        widget._on_errored(SegTrackStageError("TRACK", RuntimeError("linking failed")))
        self.assertIs(widget._result, result)
        self.assertIn(mask_name, self.viewer.layers)
        self.assertIn("valid SEG result remains visible", widget._controls._status.text())
        self.assertIn("TRACK failed", widget._errors._text.toPlainText())

    def test_seg_failure_status_explicitly_prevents_track(self) -> None:
        from branch_napari._worker import SegTrackStageError

        widget = self._seg()
        widget._on_errored(SegTrackStageError("SEG", RuntimeError("model failed")))
        self.assertIn("TRACK was not run", widget._controls._status.text())
        self.assertIn("not run because SEG failed", widget._track_stage_status.text())

    def test_seg_cache_signature_covers_source_range_parameters_model_and_preprocessing(self) -> None:
        widget = self._seg()
        widget._array = np.zeros((4, 8, 8), dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = Path("movie.tif")
        widget._predictor = object()
        widget._soma_predictor = object()
        widget._checkpoint_path = Path("membrane.safetensors")
        widget._soma_checkpoint_path = Path("soma.safetensors")
        widget._checkpoint_metadata = {
            "artifact_id": "seg",
            "artifact_sha256": "a" * 64,
            "manifest_sha256": "b" * 64,
            "preprocessing_profile": "divide_255",
        }
        widget._soma_checkpoint_metadata = {
            "artifact_id": "soma",
            "artifact_sha256": "c" * 64,
            "manifest_sha256": "d" * 64,
            "preprocessing_profile": "sample_max",
        }
        widget._range.setText("0-2")
        selected = widget._frame_range()
        baseline = widget._seg_cache_signature(selected)
        self.assertEqual(baseline, widget._seg_cache_signature(selected))

        widget._range.setText("1-3")
        self.assertNotEqual(baseline, widget._seg_cache_signature(widget._frame_range()))
        widget._range.setText("0-2")
        widget._threshold.setValue(0.4)
        self.assertNotEqual(baseline, widget._seg_cache_signature(widget._frame_range()))
        widget._threshold.setValue(0.3)
        widget._predictor = object()
        self.assertNotEqual(baseline, widget._seg_cache_signature(widget._frame_range()))
        widget._predictor = object()
        model_signature = widget._seg_cache_signature(widget._frame_range())
        widget._checkpoint_metadata["preprocessing_profile"] = "changed"
        self.assertNotEqual(model_signature, widget._seg_cache_signature(widget._frame_range()))
        widget._checkpoint_metadata["preprocessing_profile"] = "divide_255"
        widget._array = widget._array.copy()
        self.assertNotEqual(model_signature, widget._seg_cache_signature(widget._frame_range()))

    def test_run_reuses_only_the_matching_seg_signature_and_keeps_frame_range(self) -> None:
        from branch_napari._worker import SegRunResult

        widget = self._seg()
        widget._auto_save.setChecked(False)
        widget._array = np.zeros((4, 8, 8), dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = Path("movie.tif")
        widget._movie_layer_name = "movie"
        widget._predictor = object()
        widget._soma_predictor = object()
        widget._checkpoint_path = Path("membrane.safetensors")
        widget._soma_checkpoint_path = Path("soma.safetensors")
        widget._range.setText("1-3")
        selected = widget._frame_range()
        result = SegRunResult(
            probability=np.ones((3, 8, 8), dtype=np.float32),
            binary=np.ones((3, 8, 8), dtype=bool),
            skeleton=np.ones((3, 8, 8), dtype=bool),
            input_shape=(3, 8, 8),
            run_id=1,
            soma_probability=np.ones((3, 8, 8), dtype=np.float32),
            soma_mask=np.ones((3, 8, 8), dtype=bool),
        )
        widget._result = result
        widget._result_range = selected
        widget._seg_result_signature = widget._seg_cache_signature(selected)
        captured = {}
        with patch(
            "branch_napari._seg_widget.as_thread_worker",
            side_effect=capturing_worker(captured),
        ):
            widget._on_run()
        self.assertIs(captured["reusable_seg"], result)
        self.assertEqual(captured["frame_offset"], 1)
        self.assertEqual(captured["frames_available"], 4)
        self.assertEqual(captured["array"].shape, (3, 8, 8))

        widget._worker = None
        widget._threshold.setValue(0.4)
        captured.clear()
        with patch(
            "branch_napari._seg_widget.as_thread_worker",
            side_effect=capturing_worker(captured),
        ):
            widget._on_run()
        self.assertIsNone(captured["reusable_seg"])

    def test_soma_results_appear_only_after_success_and_rerun_replaces_them(self) -> None:
        from branch_napari._worker import SegRunResult

        widget = self._seg()
        raw_name = widget._result_layer_name("soma probability (raw)")
        mask_name = widget._result_layer_name("soma mask (historical)")
        self.assertNotIn(raw_name, self.viewer.layers)
        self.assertNotIn(mask_name, self.viewer.layers)

        first = SegRunResult(
            probability=np.full((2, 8, 8), 0.8, dtype=np.float32),
            binary=np.ones((2, 8, 8), dtype=bool),
            skeleton=None,
            input_shape=(2, 8, 8),
            run_id=1,
            soma_probability=np.full((2, 8, 8), 0.7, dtype=np.float32),
            soma_mask=np.ones((2, 8, 8), dtype=bool),
        )
        widget._show_result(first)
        self.assertIn(raw_name, self.viewer.layers)
        self.assertIn(mask_name, self.viewer.layers)
        self.assertFalse(self.viewer.layers[raw_name].visible)
        self.assertTrue(self.viewer.layers[mask_name].visible)
        self.assertEqual(
            self.viewer.layers[raw_name].metadata["branch_role"],
            "soma_probability_raw",
        )
        self.assertEqual(
            self.viewer.layers[mask_name].metadata["branch_role"],
            "soma_mask_historical",
        )
        np.testing.assert_array_equal(
            self.viewer.layers[raw_name].data,
            np.full((2, 8, 8), 0.7, dtype=np.float32),
        )

        second = SegRunResult(
            probability=first.probability,
            binary=first.binary,
            skeleton=None,
            input_shape=first.input_shape,
            run_id=2,
            soma_probability=np.full((2, 8, 8), 0.9, dtype=np.float32),
            soma_mask=np.zeros((2, 8, 8), dtype=bool),
        )
        widget._show_result(second)
        np.testing.assert_array_equal(
            self.viewer.layers[raw_name].data,
            np.full((2, 8, 8), 0.9, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            self.viewer.layers[mask_name].data,
            np.zeros((2, 8, 8), dtype=np.uint8),
        )
        self.assertEqual(
            len([name for name in widget._owned_result_layer_names if "soma" in name]),
            2,
        )

    def test_the_soma_mask_is_coloured_apart_from_the_membrane_mask(self) -> None:
        """napari colours labels by value, so the soma uses 2 and the membrane 1.

        Owner request, 2026-10-30: both masks were drawn in the same red.
        """
        from branch_napari._seg_widget import SOMA_LABEL_VALUE
        from branch_napari._worker import SegRunResult

        widget = self._seg()
        soma = np.zeros((2, 8, 8), dtype=bool)
        soma[:, 2:4, 2:4] = True
        widget._show_result(SegRunResult(
            probability=np.full((2, 8, 8), 0.8, dtype=np.float32),
            binary=np.ones((2, 8, 8), dtype=bool),
            skeleton=np.ones((2, 8, 8), dtype=bool),
            input_shape=(2, 8, 8),
            run_id=1,
            soma_probability=np.full((2, 8, 8), 0.7, dtype=np.float32),
            soma_mask=soma,
        ))
        membrane = self.viewer.layers[widget._result_layer_name("mask")].data
        soma_layer = self.viewer.layers[widget._result_layer_name("soma mask (historical)")].data
        self.assertEqual(set(np.unique(membrane)), {1})
        self.assertNotEqual(SOMA_LABEL_VALUE, 1)
        self.assertEqual(set(np.unique(soma_layer)), {0, SOMA_LABEL_VALUE})
        np.testing.assert_array_equal(soma_layer > 0, soma, "the soma pixels are unchanged")

    def test_bud_result_mask_is_visible_active_and_time_aligned(self) -> None:
        widget = self._bud()
        result = SimpleNamespace(
            probability=np.full((2, 8, 8), 0.8, dtype=np.float32),
            event_labels=np.ones((2, 8, 8), dtype=np.uint32),
            events=[],
        )
        widget._show_result(result)
        mask_name = "movie — BUD event labels"
        probability_name = "movie — BUD probability"
        points_name = "movie — BUD event centroids"
        mask = self.viewer.layers[mask_name]
        self.assertTrue(mask.visible)
        self.assertEqual(mask.metadata["branch_role"], "output_mask")
        self.assertIs(self.viewer.layers.selection.active, mask)
        self.assertEqual(self.viewer.dims.steps[0], 1)
        self.assertFalse(self.viewer.layers[probability_name].visible)
        self.assertIn(points_name, self.viewer.layers)
        widget._show_result(result)
        self.assertEqual(
            set(widget._owned_result_layer_names),
            {probability_name, mask_name, points_name},
            "rerunning must replace the three BUD outputs instead of duplicating them",
        )

    def test_successful_results_dispatch_the_reserved_automatic_save(self) -> None:
        from branch_napari._worker import BudRunResult, SegRunResult

        seg = self._seg()
        self.assertTrue(seg._recompute.isHidden())
        self.assertTrue(seg._save.isHidden())
        seg._run_id = 7
        seg_destination = Path("seg-run")
        seg._automatic_output = (7, seg_destination)
        seg_result = SegRunResult(
            probability=np.full((2, 8, 8), 0.8, dtype=np.float32),
            binary=np.ones((2, 8, 8), dtype=bool),
            skeleton=None,
            input_shape=(2, 8, 8),
            run_id=7,
        )
        with patch.object(seg, "_start_save") as start_seg_save:
            seg._on_returned(seg_result)
        start_seg_save.assert_called_once_with(seg_destination, 7, automatic=True)
        self.assertFalse(seg._recompute.isHidden())
        self.assertFalse(seg._save.isHidden())
        # As in TOT (owner requests, 2026-10-30): the summary stays on its own
        # line with the save line under it; the status line is ready again.
        self.assertEqual(seg._summary.text(), "Done — membrane, 2 frames.")
        self.assertEqual(seg._controls._status.text(), "Ready for inference.")
        seg._on_save_returned(seg_destination, 7, True)
        self.assertEqual(
            seg._saved_note.text(),
            f"Analysis and image output automatically saved to {seg_destination}",
        )
        self.assertFalse(seg._summary.isHidden())

        bud = self._bud()
        self.assertTrue(bud._postprocessing.isHidden())
        self.assertTrue(bud._save.isHidden())
        bud._run_id = 9
        bud_destination = Path("bud-run")
        bud._automatic_output = (9, bud_destination)
        bud_result = SimpleNamespace(
            probability=np.full((2, 8, 8), 0.8, dtype=np.float32),
            event_labels=np.ones((2, 8, 8), dtype=np.uint32),
            events=[],
        )
        with patch.object(bud, "_start_save") as start_bud_save:
            bud._on_returned(BudRunResult(bud_result, np.zeros((3, 8, 8)), 9))
        start_bud_save.assert_called_once_with(bud_destination, 9, automatic=True)
        self.assertFalse(bud._postprocessing.isHidden())
        self.assertFalse(bud._save.isHidden())
        self.assertEqual(bud._summary.text(), "Done — 2 transitions, 0 events.")
        self.assertEqual(bud._controls._status.text(), "Ready for inference.")
        bud._on_save_returned(bud_destination, 9, True)
        self.assertEqual(
            bud._saved_note.text(),
            f"Analysis and image output automatically saved to {bud_destination}",
        )
        bud._on_save_error(OSError("disk full"), 9, True)
        self.assertTrue(bud._saved_note.isHidden(), "a failed save names no folder")
        self.assertIn("Automatic save failed", bud._controls._status.text())

        seg._invalidate_result()
        bud._invalidate_result()
        self.assertTrue(seg._recompute.isHidden())
        self.assertTrue(seg._save.isHidden())
        self.assertTrue(bud._postprocessing.isHidden())
        self.assertTrue(bud._save.isHidden())
        for widget in (seg, bud):
            self.assertTrue(widget._summary.isHidden())
            self.assertTrue(widget._saved_note.isHidden())

    def test_bud_training_relation_refreshes_for_movie_and_model_splits(self) -> None:
        import tifffile

        from branch_napari._examples import (
            EXAMPLE_MOVIE_DIRECTORY,
            SplitsRecord,
            acquisition_group_for,
        )

        alternate_group = "23.11.24 221NG overnight 30s Roper_movie-2"
        alternate_directory = f"{alternate_group}_1073"
        self.assertEqual(acquisition_group_for(alternate_directory), alternate_group)
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": str(Path(directory) / "outputs")}
        ):
            first = Path(directory) / EXAMPLE_MOVIE_DIRECTORY / "movie.tif"
            second = Path(directory) / alternate_directory / "movie.tif"
            for movie in (first, second):
                movie.parent.mkdir(parents=True)
                tifffile.imwrite(
                    movie,
                    np.zeros((3, 8, 8), dtype=np.uint8),
                    metadata={"axes": "QYX"},
                    photometric="minisblack",
                )

            widget = self._bud()
            widget._set_input(first)
            self.assertTrue(widget._training_relation.isHidden(),
                            "no model yet, so the question has no answer")
            self.assertTrue(widget._relation_alert.isHidden())

            widget._checkpoint_path = Path("selected-model/model.pth")
            example_group = acquisition_group_for(EXAMPLE_MOVIE_DIRECTORY)
            widget._set_training_splits(SplitsRecord(True, train=(example_group,)))
            self.assertFalse(widget._training_relation.isHidden())
            self.assertIn("INSIDE the training data",
                          widget._training_relation.headline_text())
            self.assertFalse(widget._relation_alert.isHidden(), "inside is an alert")
            self.assertIn("INSIDE the training data", widget._relation_alert.text())

            widget._set_training_splits(
                SplitsRecord(True, validation=(example_group,))
            )
            self.assertIn("INSIDE the model-selection data",
                          widget._training_relation.headline_text())
            self.assertIn("INSIDE the model-selection data", widget._relation_alert.text())

            widget._set_input(second)
            self.assertIn("Outside the training and selection data",
                          widget._training_relation.headline_text())
            self.assertIn(alternate_group, widget._training_relation.evidence_text())
            self.assertTrue(widget._relation_alert.isHidden(),
                            "outside is reported in the Advanced box only")

            widget._set_training_splits(
                SplitsRecord(True, train=(alternate_group,))
            )
            self.assertIn("INSIDE the training data",
                          widget._training_relation.headline_text())

            # Unreadable splits must say so rather than hiding the box: that is
            # exactly the case an operator needs told. BUD states it in the
            # Advanced box only (owner request, 2026-10-30): no alert in the
            # default view for Unknown, and never folded into Outside.
            widget._set_training_splits(None)
            self.assertFalse(widget._training_relation.isHidden())
            self.assertIn("Unknown", widget._training_relation.headline_text())
            self.assertTrue(widget._relation_alert.isHidden(),
                            "BUD's Unknown lives in the Advanced box only")
            self.assertNotIn("Outside", widget._training_relation.headline_text())

            widget._checkpoint_path = None
            widget._refresh_training_relation()
            self.assertTrue(widget._training_relation.isHidden())
            self.assertTrue(widget._relation_alert.isHidden())

    def test_starting_a_new_model_immediately_hides_stale_result_actions(self) -> None:
        from branch_napari._core import TrustDecision
        from branch_napari._examples import DefaultCheckpoint

        trust = TrustDecision(True, "test", "trusted test checkpoint")
        seg = self._seg()
        seg._checkpoint_path = Path("old/model.safetensors")
        seg._result = object()
        seg._set_result_actions_visible(True)
        worker = _IdleWorker()
        with patch(
            "branch_napari._seg_widget.as_thread_worker",
            return_value=lambda **_: worker,
        ):
            seg._start_checkpoint_load(
                automatic=False,
                source="canonical alias seg-default",
            )
        self.assertTrue(worker.started)
        self.assertIsNone(seg._result)
        self.assertTrue(seg._save.isHidden())
        self.assertTrue(seg._recompute.isHidden())
        self.assertIn("loading seg-default", seg._checkpoint_label.text())

        bud = self._bud()
        bud._checkpoint_path = Path("old/model.pth")
        bud._result = object()
        bud._set_result_actions_visible(True)
        bud._training_relation.show()
        worker = _IdleWorker()
        with patch(
            "branch_napari._bud_widget.as_thread_worker",
            return_value=lambda **_: worker,
        ):
            bud._start_checkpoint_load(
                DefaultCheckpoint(
                    True, "bud", Path("new/bud.pth"), source="operator selected"
                ),
                trust,
                automatic=False,
            )
        self.assertTrue(worker.started)
        self.assertIsNone(bud._result)
        self.assertTrue(bud._save.isHidden())
        self.assertIn("Alternative model", bud._checkpoint_label.text())
        self.assertTrue(bud._postprocessing.isHidden())
        self.assertTrue(bud._training_relation.isHidden())

    def test_missing_canonical_seg_model_names_the_zenodo_snapshot_route(self) -> None:
        from branch_napari._worker import (
            GET_MODELS_BUTTON_TEXT, MODEL_INSTALL_COMMAND, MODEL_RECORD_URL,
        )

        widget = self._seg()
        widget._on_checkpoint_load_error(
            RuntimeError("verified cache entry is absent"),
            widget._checkpoint_load_id,
        )
        line = widget._checkpoint_label.text()
        panel = widget._errors._text.toPlainText()
        for alias in ("seg-default", "seg-soma-default"):
            self.assertIn(alias, line)
        self.assertIn(GET_MODELS_BUTTON_TEXT, line)
        self.assertIn(MODEL_RECORD_URL, line)
        self.assertTrue(widget._checkpoint_label.openExternalLinks())
        # The dock offers the button; the panel also gives the route without the plugin.
        self.assertFalse(widget._get_models.isHidden())
        self.assertIn(GET_MODELS_BUTTON_TEXT, panel)
        self.assertIn(MODEL_INSTALL_COMMAND, panel)
        self.assertNotIn("branch.models fetch", line + panel)
        self.assertNotIn("curl", line + panel)
        # The gate names the same route, never the fetch command.
        widget._predictor = None
        widget._refresh_gate()
        self.assertNotIn("branch.models fetch", widget._controls._blocked_reason)

    def test_missing_canonical_bud_model_names_the_zenodo_snapshot_route(self) -> None:
        from branch_napari._worker import (
            GET_MODELS_BUTTON_TEXT, MODEL_INSTALL_COMMAND, MODEL_RECORD_URL,
        )

        widget = self._bud()
        widget._on_artifact_load_error(
            RuntimeError("verified cache entry is absent"),
            widget._checkpoint_load_id,
        )
        line = widget._checkpoint_label.text()
        panel = widget._errors._text.toPlainText()
        self.assertIn("bud-default", line)
        self.assertIn(GET_MODELS_BUTTON_TEXT, line)
        self.assertIn(MODEL_RECORD_URL, line)
        self.assertTrue(widget._checkpoint_label.openExternalLinks())
        # The dock offers the button; the panel also gives the route without the plugin.
        self.assertFalse(widget._get_models.isHidden())
        self.assertIn(GET_MODELS_BUTTON_TEXT, panel)
        self.assertIn(MODEL_INSTALL_COMMAND, panel)
        self.assertNotIn("branch.models fetch", line + panel)
        self.assertNotIn("curl", line + panel)

    def test_selecting_a_new_stack_resets_the_range_to_this_movie(self) -> None:
        import tifffile

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": str(Path(directory) / "outputs")}
        ):
            movie = Path(directory) / "clip" / "movie.tif"
            movie.parent.mkdir()
            tifffile.imwrite(
                movie,
                np.zeros((3, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"},
                photometric="minisblack",
            )
            seg = self._seg()
            bud = self._bud()
            seg._set_input(movie)
            bud._set_input(movie)
            self.assertEqual(seg._array.shape, (3, 8, 8))
            self.assertEqual(bud._frames.shape, (3, 8, 8))
            self.assertEqual(seg._range.text(), "0-2", "3 frames cap the default interval")
            self.assertEqual(bud._range.text(), "0-2")
            # A browsed stack without axis information is not taken as a time series
            # without the person's word (owner decision, 2026-12-14) ...
            for widget in (seg, bud):
                self.assertFalse(widget._axis_assertion.isHidden())
                self.assertFalse(widget._axis_assertion.isChecked())
                self.assertIn("third axis is time", widget._controls._blocked_reason)
            # ... while a movie of the catalog is a known time series.
            seg._set_input(movie, time_axis_known=True)
            bud._set_input(movie, time_axis_known=True)
            self.assertTrue(seg._axis_assertion.isChecked())
            self.assertTrue(bud._axis_assertion.isChecked())
            self.assertIn("clip — membrane signal", self.viewer.layers)
            self.assertEqual(bud._sequence_identifier, "clip")
            self.assertEqual(bud._build_metadata().sequence_id, "clip")
            self.assertIn(str(Path(directory) / "outputs" / "napari" / "seg" / "clip"),
                          seg._output_label.text())
            self.assertIn(str(Path(directory) / "outputs" / "napari" / "bud" / "clip"),
                          bud._output_label.text())

    def test_user_selected_named_channels_do_not_change_inference_input(self) -> None:
        import tifffile

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": str(Path(directory) / "outputs")}
        ):
            movie = Path(directory) / "user_movie" / "channels.ome.tif"
            movie.parent.mkdir()
            source = np.empty((4, 2, 8, 8), dtype=np.uint16)
            source[:, 0] = 211  # semantically named soma, deliberately first
            source[:, 1] = 37   # semantically named membrane, deliberately second
            tifffile.imwrite(
                movie,
                source,
                ome=True,
                metadata={
                    "axes": "TCYX",
                    "Channel": {"Name": ["soma signal", "membrane signal"]},
                },
            )

            seg = self._seg()
            seg._set_input(movie)
            np.testing.assert_array_equal(seg._array, source[:, 1])
            self.assertEqual(seg._detected_axes, "TYX")
            seg._range.setText("1-2")
            np.testing.assert_array_equal(
                seg._selected_array(seg._frame_range()), source[1:3, 1]
            )
            np.testing.assert_array_equal(
                self.viewer.layers["channels.ome — soma signal"].data, source[:, 0]
            )
            self.assertFalse(
                self.viewer.layers["channels.ome — soma signal"].metadata["inference_input"]
            )

            bud = self._bud()
            bud._set_input(movie)
            np.testing.assert_array_equal(bud._frames, source[:, 1])
            self.assertEqual(bud._detected_axes, "TYX")
            self.assertEqual(bud._sequence_identifier, "channels.ome")

    def test_switching_movies_removes_the_previous_raw_soma_channel(self) -> None:
        import tifffile

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": str(Path(directory) / "outputs")}
        ):
            first = Path(directory) / "first" / "movie.ome.tif"
            first.parent.mkdir()
            tifffile.imwrite(
                first,
                np.zeros((3, 2, 8, 8), dtype=np.uint8),
                ome=True,
                metadata={
                    "axes": "TCYX",
                    "Channel": {"Name": ["membrane signal", "soma signal"]},
                },
            )
            second = Path(directory) / "second" / "movie.tif"
            second.parent.mkdir()
            tifffile.imwrite(
                second,
                np.zeros((4, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"},
                photometric="minisblack",
            )

            seg = self._seg()
            seg._set_input(first)
            old_names = tuple(seg._input_layer_names)
            self.assertEqual(len(old_names), 2)
            self.assertTrue(all(name in self.viewer.layers for name in old_names))

            seg._set_input(second)
            self.assertEqual(len(seg._input_layer_names), 1)
            self.assertTrue(all(name not in self.viewer.layers for name in old_names))
            self.assertEqual(seg._array.shape, (4, 8, 8))


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class MovieSelectorTests(unittest.TestCase):
    """SEG's picker must offer the catalog the same way AGE's does."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._seg_widget import SegInferenceWidget

        self.SegInferenceWidget = SegInferenceWidget
        self.viewer = _Viewer()
        self.widgets = []

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()

    def _seg(self):
        widget = self.SegInferenceWidget(self.viewer, autoload_defaults=False)
        self.widgets.append(widget)
        return widget

    def _clips(self, directory):
        """A packaged-style clip plus two full-length movies, all on disk."""
        import tifffile

        from branch_napari._examples import ClipRecord, SplitRelation

        records = []
        for name, frames in (("demo_clip", 3), ("full_movie_a", 5), ("full_movie_b", 4)):
            movie = Path(directory) / name / "movie.tif"
            movie.parent.mkdir(parents=True)
            tifffile.imwrite(
                movie,
                np.zeros((frames, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"},
                photometric="minisblack",
            )
            records.append(ClipRecord(
                name, movie, None, SplitRelation.UNKNOWN, f"note for {name}"
            ))
        return records

    def test_the_selector_lists_every_catalog_movie_with_its_frame_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            clips = self._clips(directory)
            widget = self._seg()
            with patch(
                "branch_napari._seg_widget.list_seg_example_clips", return_value=clips
            ):
                widget._populate_clip_selector()
            self.assertEqual(widget._clip_selector.count(), 3)
            self.assertTrue(widget._clip_selector.isEnabled())
            self.assertEqual(widget._clip_selector.currentIndex(), 0,
                             "the packaged default must be the initial selection")
            self.assertIn("demo_clip", widget._clip_selector.itemText(0))
            self.assertIn("3 frames", widget._clip_selector.itemText(0))
            self.assertIn("5 frames", widget._clip_selector.itemText(1))
            for index, clip in enumerate(clips):
                self.assertEqual(
                    widget._clip_selector.itemData(index, _tooltip_role()), clip.note,
                    "each entry carries its provenance note as a tooltip",
                )

    def test_choosing_an_entry_loads_that_movie(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": str(Path(directory) / "outputs")}
        ):
            clips = self._clips(directory)
            widget = self._seg()
            with patch(
                "branch_napari._seg_widget.list_seg_example_clips", return_value=clips
            ):
                widget._populate_clip_selector()
                widget._clip_selector.setCurrentIndex(1)
            self.assertEqual(widget._input_path, clips[1].path)
            self.assertEqual(widget._array.shape, (5, 8, 8))
            self.assertIn("full_movie_a — membrane signal", self.viewer.layers)


    def test_an_unprovisioned_catalog_disables_the_selector(self) -> None:
        widget = self._seg()
        with patch("branch_napari._seg_widget.list_seg_example_clips", return_value=[]):
            widget._populate_clip_selector()
        self.assertFalse(widget._clip_selector.isEnabled())
        self.assertEqual(widget._clip_selector.count(), 1)

    def test_the_seg_catalog_offers_the_same_movies_as_the_age_catalog(self) -> None:
        """The lists must not drift apart: SEG offers its default plus AGE's corpus."""
        from branch_napari._examples import (
            AGE_EXAMPLE_MOVIE_FILENAME,
            EXAMPLE_MOVIE_DIRECTORY,
            list_age_example_clips,
            list_seg_example_clips,
        )

        seg = list_seg_example_clips()
        age = list_age_example_clips()
        if not seg or not age:
            self.skipTest("example datasets are not provisioned on this machine")
        self.assertEqual(seg[0].directory, EXAMPLE_MOVIE_DIRECTORY)
        self.assertEqual(
            [clip.directory for clip in seg[1:]],
            [clip.directory for clip in age],
        )
        for clip in seg[1:]:
            self.assertEqual(Path(clip.path).name, AGE_EXAMPLE_MOVIE_FILENAME)


def _tooltip_role():
    from qtpy.QtCore import Qt

    return Qt.ToolTipRole


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class FrameRangeWidgetTests(unittest.TestCase):
    """The temporal-range field, on the two widgets that share this harness."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        import tifffile

        from branch_napari._bud_widget import BudInferenceWidget
        from branch_napari._seg_widget import SegInferenceWidget

        self.BudInferenceWidget = BudInferenceWidget
        self.SegInferenceWidget = SegInferenceWidget
        self.viewer = _Viewer()
        self.widgets = []
        # A real file on disk: metadata construction hashes the input, so a
        # fabricated path would fail for a reason unrelated to frame ranges.
        self._directory = tempfile.TemporaryDirectory()
        self.movie = Path(self._directory.name) / "clip" / "movie.tif"
        self.movie.parent.mkdir(parents=True)
        tifffile.imwrite(
            self.movie, np.zeros((40, 8, 8), dtype=np.uint8),
            metadata={"axes": "QYX"}, photometric="minisblack",
        )

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()
        self._directory.cleanup()

    def _seg(self, frames=40):
        widget = self.SegInferenceWidget(self.viewer, autoload_defaults=False)
        self.widgets.append(widget)
        widget._array = np.zeros((frames, 8, 8), dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = self.movie
        widget._movie_layer_name = "movie"
        widget._predictor = object()
        widget._soma_predictor = object()
        widget._refresh_range()
        return widget

    def _bud(self, frames=40):
        widget = self.BudInferenceWidget(self.viewer, autoload_defaults=False)
        self.widgets.append(widget)
        widget._frames = np.zeros((frames, 8, 8), dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = self.movie
        widget._movie_layer_name = "movie"
        widget._predictor = object()
        widget._refresh_range()
        return widget

    def test_the_default_is_a_short_interval_and_the_entire_movie_is_a_choice(self) -> None:
        from branch_napari._core import FRAME_RANGE_ENTIRE_TEXT

        for widget in (self._seg(), self._bud()):
            self.assertEqual(widget._range.text(), "0-10")
            self.assertFalse(widget._range.entire_selected())
            selected = widget._frame_range()
            self.assertTrue(selected.accepted)
            self.assertFalse(selected.entire)
            self.assertEqual(selected.count, 11)
            widget._range.set_entire(True)
            self.assertEqual(widget._range.text(), FRAME_RANGE_ENTIRE_TEXT)
            self.assertFalse(widget._range._field.isEnabled(),
                             "the span is inert while Entire movie is selected")
            selected = widget._frame_range()
            self.assertTrue(selected.entire)
            self.assertEqual(selected.count, 40)
            self.assertEqual((selected.start, selected.stop), (0, 39))
            self.assertTrue(widget._range_label.isHidden(), "an accepted range is not restated")
            widget._range.set_entire(False)
            self.assertEqual(widget._range.text(), "0-10",
                             "the span is kept for when the interval is chosen again")
            self.assertTrue(widget._range._field.isEnabled())

    def test_the_range_is_resolved_before_inference_without_a_restating_line(self) -> None:
        """The resolved frames drive the run; no "Will process" line restates them.

        Owner request, 2026-10-30: the line under the range selector appears only
        when the range is refused.
        """
        seg = self._seg()
        selected = seg._frame_range()
        self.assertEqual((selected.start, selected.stop, selected.count), (0, 10, 11))
        seg._range.setText("10-20")
        selected = seg._frame_range()
        self.assertEqual((selected.start, selected.stop, selected.count), (10, 20, 11))
        self.assertTrue(seg._range_label.isHidden())
        self.assertNotIn("Will process", seg._range_label.text())

        bud = self._bud()
        bud._range.setText("10-20")
        selected = bud._frame_range()
        self.assertEqual(selected.count - 1, 10, "11 frames give 10 transition planes")
        onsets = list(bud._build_metadata(selected).frame_indices)[1:]
        self.assertEqual((onsets[0], onsets[-1]), (11, 20))
        self.assertTrue(bud._range_label.isHidden())
        self.assertNotIn("Will process", bud._range_label.text())

    def test_a_bad_range_blocks_the_run_with_its_reason(self) -> None:
        for widget in (self._seg(), self._bud()):
            with self.subTest(widget=type(widget).__name__):
                widget._range.setText("30-10")
                self.assertIn("reversed", widget._controls._blocked_reason)
                self.assertFalse(widget._controls._run.isEnabled())
                self.assertFalse(widget._range_label.isHidden(), "a refusal is shown")
                self.assertIn("reversed", widget._range_label.text())
                widget._range.setText("0-500")
                self.assertIn("0-39", widget._controls._blocked_reason)
                widget._range.setText("-1")
                self.assertEqual(widget._controls._blocked_reason, "")
                self.assertTrue(widget._controls._run.isEnabled())
                self.assertTrue(widget._range_label.isHidden(), "an accepted range is not")

    def test_the_memory_envelope_shrinks_with_the_range(self) -> None:
        """A range is how a movie too large to run whole becomes runnable."""
        seg = self._seg(frames=400)
        # Frames large enough for the two estimates to differ at 0.01 GiB.
        seg._array = np.zeros((400, 256, 256), dtype=np.uint8)
        seg._range.set_entire(True)
        seg._refresh_range()
        whole = seg._memory.required_bytes
        # Shown only above 20% of the available RAM (owner request, 2026-10-30);
        # its text follows the range either way.
        from branch_napari._core import memory_alert_needed

        self.assertEqual(seg._memory_notice.isHidden(), not memory_alert_needed(seg._memory))
        before = seg._memory_notice.text()
        self.assertIn("GiB", before)
        self.assertEqual(before, seg._memory.message)
        seg._range.setText("0-39")
        self.assertEqual(seg._memory.required_bytes * 10, whole)
        self.assertEqual(seg._memory_notice.text(), seg._memory.message)
        self.assertNotEqual(seg._memory_notice.text(), before, "the shown estimate follows the range")

    def test_only_the_selected_frames_reach_the_seg_pipeline(self) -> None:
        captured = {}
        seg = self._seg()
        seg._range.setText("10-20")
        for row in seg._stage_rows():
            self.assertTrue(row.isHidden(), "no stage progress before the first run")
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker(captured)):
            seg._on_run()
        for row in seg._stage_rows():
            self.assertFalse(row.isHidden(), "stage progress is shown once a run starts")
        self.assertEqual(captured["array"].shape, (11, 8, 8))
        self.assertEqual(captured["frame_offset"], 10)
        self.assertEqual(captured["soma_history"].shape, (10, 8, 8))
        np.testing.assert_array_equal(captured["soma_history"], seg._array[:10])
        self.assertIs(captured["predictor"], seg._predictor)
        self.assertIs(captured["soma_predictor"], seg._soma_predictor)
        self.assertEqual(captured["device"], seg._device.device())
        self.assertEqual(captured["threshold"], 0.3)
        self.assertNotIn("margin", captured)

    def test_only_the_selected_frames_reach_the_bud_pipeline(self) -> None:
        from branch.bud.config import BudConfig

        captured = {}
        bud = self._bud()
        bud._checkpoint_config = BudConfig()
        bud._range.setText("10-20")
        with patch("branch_napari._bud_widget.as_thread_worker", capturing_worker(captured)):
            bud._on_run()
        self.assertEqual(captured["frames"].shape, (11, 8, 8))

    def test_bud_output_keeps_the_original_frame_indices(self) -> None:
        bud = self._bud()
        bud._range.setText("10-20")
        metadata = bud._build_metadata(bud._frame_range())
        self.assertEqual(list(metadata.frame_indices), list(range(10, 21)))

        # An explicit first-frame index composes with the range instead of
        # replacing it: stack frame 10 of a movie starting at 1000 is 1010.
        bud._first_frame.setValue(1000)
        metadata = bud._build_metadata(bud._frame_range())
        self.assertEqual(list(metadata.frame_indices), list(range(1010, 1021)))

    def test_result_layers_are_shifted_onto_the_processed_frames(self) -> None:
        bud = self._bud()
        bud._range.setText("10-20")
        bud._result_range = bud._frame_range()
        result = SimpleNamespace(
            probability=np.full((10, 8, 8), 0.8, dtype=np.float32),
            event_labels=np.ones((10, 8, 8), dtype=np.uint32),
            events=[],
        )
        bud._show_result(result)
        labels = self.viewer.layers["movie — BUD event labels"]
        self.assertEqual(tuple(labels.kwargs["translate"]), (11.0, 0.0, 0.0))
        points = self.viewer.layers["movie — BUD event centroids"]
        self.assertEqual(tuple(points.kwargs["translate"]), (10.0, 0.0, 0.0))
        self.assertEqual(self.viewer.dims.steps[0], 11)

    def test_seg_result_layers_are_shifted_onto_the_processed_frames(self) -> None:
        from branch_napari._worker import SegRunResult

        seg = self._seg()
        seg._range.setText("10-20")
        seg._result_range = seg._frame_range()
        seg._show_result(SegRunResult(
            probability=np.full((11, 8, 8), 0.8, dtype=np.float32),
            binary=np.ones((11, 8, 8), dtype=bool),
            skeleton=None, input_shape=(11, 8, 8), run_id=1,
        ))
        mask = self.viewer.layers["movie — SEG mask"]
        self.assertEqual(tuple(mask.kwargs["translate"]), (10.0, 0.0, 0.0))
        self.assertEqual(self.viewer.dims.steps[0], 10)

    def test_a_single_plane_is_never_sliced(self) -> None:
        """A grayscale ``YX`` image is one unit, not a sequence of rows."""
        seg = self.SegInferenceWidget(self.viewer, autoload_defaults=False)
        self.widgets.append(seg)
        seg._array = np.zeros((8, 8), dtype=np.uint8)
        seg._detected_axes = "YX"
        seg._reset_frame_range()  # what a real load does: the span is capped to the plane
        seg._refresh_range()
        selected = seg._frame_range()
        self.assertTrue(selected.accepted, selected.reason)
        self.assertEqual(seg._selected_array(selected).shape, (8, 8))
        self.assertFalse(seg._range.isEnabled(), "a single plane has no frames to choose")
        self.assertTrue(seg._range_label.isHidden(), "nothing is refused, so nothing is restated")

    def test_selecting_a_new_movie_resets_the_range(self) -> None:
        import tifffile

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"VALIDATION_OUTPUT_ROOT": str(Path(directory) / "outputs")}
        ):
            movie = Path(directory) / "clip" / "movie.tif"
            movie.parent.mkdir()
            tifffile.imwrite(
                movie, np.zeros((6, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"}, photometric="minisblack",
            )
            for widget in (self._seg(), self._bud()):
                widget._range.setText("2-3")
                widget._set_input(movie)
                self.assertEqual(widget._range.text(), "0-5",
                                 "the default interval is capped to the 6-frame movie")
                selected = widget._frame_range()
                self.assertEqual((selected.start, selected.stop, selected.frame_count), (0, 5, 6))
                # The description names the shape, not the file (owner request,
                # 2026-10-30); the file is in the tooltip.
                self.assertFalse(widget._input_label.text().startswith("movie.tif"))
                self.assertIn("(6, 8, 8)", widget._input_label.text())
                self.assertEqual(widget._input_label.toolTip(), str(movie))


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class FrameRangeRefreshTests(unittest.TestCase):
    """The frame range must describe the movie that is loaded, always.

    Investigation found no state bug here: SEG, BUD, and AGE all recomputed
    correctly through both ``_set_input`` and the picker. What made SEG *look*
    broken was that the old default was ``-1`` for every movie, so the field text
    never changed and there was nothing visible to update -- while AGE's 360-frame
    demo movie made its resolved label read like a 360-frame default.

    Now that the default is a computed span, a stale value would be visible, so
    these pin the refresh for all three widgets and both directions of length
    change.
    """

    #: The default interval each module starts a movie on (owner decision
    #: 2026-10-30): the first 11 frames for SEG and BUD, the first 129 for AGE,
    #: capped to the movie, and always a time interval.
    WINDOWS = {
        "SEG": DEFAULT_FRAME_WINDOW,
        "BUD": DEFAULT_FRAME_WINDOW,
        "AGE": AGE_DEFAULT_FRAME_WINDOW,
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _default(self, module, frames):
        """The span text and frame count a movie of ``frames`` starts on."""
        count = min(self.WINDOWS[module], frames)
        return f"0-{count - 1}", count

    def setUp(self) -> None:
        import tifffile

        from branch_napari._age_widget import AgeInferenceWidget
        from branch_napari._bud_widget import BudInferenceWidget
        from branch_napari._seg_widget import SegInferenceWidget

        self.factories = {
            "SEG": SegInferenceWidget,
            "BUD": BudInferenceWidget,
            "AGE": AgeInferenceWidget,
        }
        self.viewer = _Viewer()
        self.widgets = []
        self._directory = tempfile.TemporaryDirectory()
        self.movies = {}
        for name, frames in (("long", 400), ("short", 90), ("huge", 661)):
            path = Path(self._directory.name) / name / "movie.tif"
            path.parent.mkdir(parents=True)
            tifffile.imwrite(
                path, np.zeros((frames, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"}, photometric="minisblack",
            )
            self.movies[name] = path

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()
        self._directory.cleanup()

    def _widget(self, module):
        widget = self.factories[module](self.viewer, autoload_defaults=False)
        self.widgets.append(widget)
        return widget

    @staticmethod
    def _frames(widget):
        array = getattr(widget, "_array", None)
        return getattr(widget, "_frames", None) if array is None else array

    def _load(self, widget, name):
        widget._set_input(self.movies[name])
        # These stacks carry no axis information: the person confirms that the third axis is time.
        widget._axis_assertion.setChecked(True)
        self.app.processEvents()

    def test_long_then_short_recomputes_the_default(self) -> None:
        """Regression 1: a 400-frame movie, then a 90-frame one."""
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                self._load(widget, "long")
                text, count = self._default(module, 400)
                self.assertEqual(widget._range.text(), text)
                self.assertFalse(widget._range.entire_selected())
                self.assertEqual(widget._frame_range().count, count)

                self._load(widget, "short")
                text, count = self._default(module, 90)
                self.assertEqual(widget._range.text(), text,
                                 "the default interval is capped to the 90-frame movie")
                self.assertEqual(widget._frame_range().count, count)
                self.assertEqual(widget._frame_range().frame_count, 90)

    def test_short_then_long_recomputes_the_default(self) -> None:
        """Regression 2: the other direction, which caps rather than widens."""
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                self._load(widget, "short")
                self.assertEqual(widget._range.text(), self._default(module, 90)[0])

                self._load(widget, "long")
                text, count = self._default(module, 400)
                self.assertEqual(widget._range.text(), text)
                selected = widget._frame_range()
                self.assertEqual(selected.count, count)
                self.assertEqual(selected.frame_count, 400)
                self.assertFalse(selected.entire)

    def test_reloading_the_same_movie_restores_the_default(self) -> None:
        """Regression 3: a reload is a real request, not a no-op."""
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                self._load(widget, "long")
                widget._range.setText("100-200")
                self.app.processEvents()
                self.assertEqual(widget._frame_range().count, 101)
                widget._range.set_entire(True)
                self.app.processEvents()
                self.assertTrue(widget._frame_range().entire)

                self._load(widget, "long")
                self.assertEqual(widget._range.text(), self._default(module, 400)[0],
                                 "reloading must restore this movie's default")
                self.assertFalse(widget._range.entire_selected(),
                                 "Entire movie does not survive a reload either")

    def test_a_custom_range_does_not_survive_a_movie_change(self) -> None:
        """Regression 4: a span valid for one movie is meaningless for another."""
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                self._load(widget, "long")
                widget._range.setText("300-399")
                self.app.processEvents()
                self.assertTrue(widget._frame_range().accepted)

                # 300-399 is entirely past the end of a 90-frame movie. Carrying it
                # over would leave Run blocked with a confusing reason.
                self._load(widget, "short")
                self.assertEqual(widget._range.text(), self._default(module, 90)[0])
                self.assertTrue(widget._frame_range().accepted)
                # No checkpoint here, so the gate names that instead -- but it must
                # no longer be complaining about the range.
                self.assertNotIn("past its end", widget._controls._blocked_reason)
                self.assertNotIn("frames 0-", widget._controls._blocked_reason)

    def test_validation_and_inference_use_the_refreshed_range(self) -> None:
        """Regression 5: the gate and the sliced array follow the new movie."""
        captured = {}
        seg = self._widget("SEG")
        seg._predictor = object()
        seg._soma_predictor = object()
        self._load(seg, "long")
        self.assertEqual(seg._controls._blocked_reason, "")

        self._load(seg, "short")
        seg._range.set_entire(True)
        self.app.processEvents()
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker(captured)):
            seg._on_run()
        self.assertEqual(captured["array"].shape, (90, 8, 8),
                         "inference must receive the new movie's frames, not 11 of them")
        self.assertEqual(captured["frame_offset"], 0)

        captured.clear()
        self._load(seg, "long")
        with patch("branch_napari._seg_widget.as_thread_worker", capturing_worker(captured)):
            seg._on_run()
        self.assertEqual(captured["array"].shape, (DEFAULT_FRAME_WINDOW, 8, 8),
                         "a reload restores the default interval, not Entire movie")

    def test_no_stale_frame_metadata_survives_a_movie_change(self) -> None:
        """Regression 6: nothing anywhere still describes the previous movie."""
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                self._load(widget, "huge")
                self.assertEqual(widget._frame_range().frame_count, 661)
                self.assertIn("661", widget._input_label.text())
                widget._range.set_entire(True)
                self.app.processEvents()
                first_memory = widget._memory.required_bytes

                self._load(widget, "short")
                self.assertEqual(int(self._frames(widget).shape[0]), 90)
                self.assertEqual(widget._frame_range().frame_count, 90)
                self.assertTrue(widget._range_label.isHidden())
                self.assertNotIn("661", widget._range_label.text())
                self.assertNotIn("661", widget._input_label.text())
                self.assertLess(widget._memory.required_bytes, first_memory)
                self.assertEqual(widget._input_path, self.movies["short"])

    def test_age_keeps_its_existing_behaviour(self) -> None:
        """Regression 7: AGE's window arithmetic and floor are unchanged."""
        from branch_napari._core import AGE_TEMPORAL_HISTORY, age_output_planes

        widget = self._widget("AGE")
        self._load(widget, "long")
        self.assertEqual(widget._range.text(), "0-128")
        selected = widget._frame_range()
        # 129 frames give 129-63 = 66 planes, the first describing frame 63.
        self.assertEqual(age_output_planes(selected.count), 66)
        self.assertEqual(selected.start + AGE_TEMPORAL_HISTORY - 1, 63)
        widget._range.set_entire(True)
        self.app.processEvents()
        # All 400 frames give 337 planes.
        self.assertEqual(age_output_planes(widget._frame_range().count), 337)

        # The 64-frame floor still refuses a short span.
        widget._range.setText("10-20")
        self.app.processEvents()
        self.assertIn("64", widget._controls._blocked_reason)

        # And a movie shorter than one window is still refused outright.
        widget._range.setText("-1")
        self.app.processEvents()
        widget._frames = np.zeros((11, 8, 8), dtype=np.uint8)
        widget._refresh_range()
        self.assertIn("64", widget._controls._blocked_reason)

    def test_bud_refreshes_correctly_too(self) -> None:
        """Regression 8: BUD was checked before being changed, and behaves.

        BUD did not have the reported bug -- it refreshed correctly through
        ``_set_input`` before this work, exactly as SEG and AGE did. It is included
        here because it now shares the default-window logic, and its transition
        arithmetic must follow the new movie as well.
        """
        widget = self._widget("BUD")
        self._load(widget, "long")
        selected = widget._frame_range()
        self.assertEqual(selected.count - 1, 10, "11 frames give 10 transition planes")
        self.assertEqual(selected.frame_count, 400)
        onsets = list(widget._build_metadata(selected).frame_indices)[1:]
        self.assertEqual((onsets[0], onsets[-1]), (1, 10))

        self._load(widget, "short")
        selected = widget._frame_range()
        self.assertEqual(selected.count - 1, 10)
        self.assertEqual(selected.frame_count, 90)
        widget._range.set_entire(True)
        self.app.processEvents()
        selected = widget._frame_range()
        self.assertEqual(selected.count - 1, 89)
        onsets = list(widget._build_metadata(selected).frame_indices)[1:]
        self.assertEqual((onsets[0], onsets[-1]), (1, 89))
        self.assertEqual(
            list(widget._build_metadata(widget._frame_range()).frame_indices),
            list(range(90)),
        )


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class RelationAlertTests(unittest.TestCase):
    """The default view warns only; every verdict lives in the Advanced box."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_only_a_warning_verdict_is_shown(self) -> None:
        from branch_napari._core import TrainingRelation, training_relation_report
        from branch_napari._qt import RelationAlert

        alert = RelationAlert()
        self.assertTrue(alert.isHidden())
        outside = training_relation_report(TrainingRelation.OUTSIDE, "records show it was not used")
        self.assertFalse(outside.warning)
        alert.set_report(outside)
        self.assertTrue(alert.isHidden(), "outside is not an alert")
        self.assertEqual(alert.text(), "")
        for verdict in (
            TrainingRelation.INSIDE_TRAINING,
            TrainingRelation.INSIDE_SELECTION,
            TrainingRelation.UNKNOWN,
        ):
            with self.subTest(verdict=verdict):
                report = training_relation_report(verdict, "evidence line")
                self.assertTrue(report.warning)
                alert.set_report(report)
                self.assertFalse(alert.isHidden())
                self.assertIn(report.headline, alert.text())
                self.assertIn("evidence line", alert.text())
        alert.set_report(None)
        self.assertTrue(alert.isHidden())
        self.assertEqual(alert.text(), "")
        self.assertIn("#b35c00", alert.styleSheet(), "the shared warning colour")
        self.assertTrue(alert.toolTip())


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class MemoryNoticeTests(unittest.TestCase):
    """The RAM line is an alert only: above 20% of the available RAM (owner, 2026-10-30)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_the_ram_line_shows_only_above_a_fifth_of_the_available_ram(self) -> None:
        from branch_napari._core import MEMORY_ALERT_FRACTION, memory_preflight
        from branch_napari._qt import MemoryNotice

        self.assertEqual(MEMORY_ALERT_FRACTION, 0.20)
        notice = MemoryNotice()
        self.assertTrue(notice.isHidden())
        shape = (1456, 863)
        required = memory_preflight("tot", 97, shape, available_bytes=10 ** 15).required_bytes
        cases = (
            # (share of the available RAM, shown, colour)
            (0.10, False, None),
            (0.19, False, None),
            (0.22, True, "#b35c00"),   # still PROCEED, but above a fifth: orange
            (0.40, True, "#b35c00"),   # WARN
            (0.90, True, "#b00020"),   # REFUSE
        )
        for share, shown, colour in cases:
            with self.subTest(share=share):
                estimate = memory_preflight("tot", 97, shape, available_bytes=int(required / share))
                notice.set_estimate(estimate)
                self.assertEqual(notice.isHidden(), not shown)
                self.assertEqual(notice.text(), estimate.message, "the text is kept up to date")
                self.assertIn("GiB of RAM", notice.text())
                if colour:
                    self.assertIn(colour, notice.styleSheet())
        with patch("branch_napari._core.available_host_bytes", return_value=None):
            unknown = memory_preflight("tot", 97, shape)
        notice.set_estimate(unknown)
        self.assertFalse(notice.isHidden(), "an unmeasurable RAM is said")
        self.assertIn("#b35c00", notice.styleSheet())
        notice.set_estimate(None)
        self.assertTrue(notice.isHidden())


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class TrainingRelationBoxTests(unittest.TestCase):
    """One box, under Advanced configuration, and one alert above Run, in all three widgets."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._age_widget import AgeInferenceWidget
        from branch_napari._bud_widget import BudInferenceWidget
        from branch_napari._seg_widget import SegInferenceWidget

        self.factories = {
            "SEG": SegInferenceWidget,
            "BUD": BudInferenceWidget,
            "AGE": AgeInferenceWidget,
        }
        self.widgets = []

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()

    def _widget(self, module):
        widget = self.factories[module](None, autoload_defaults=False)
        self.widgets.append(widget)
        return widget

    def test_the_box_lives_under_advanced_and_the_alert_above_run_everywhere(self) -> None:
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                layout = widget.layout()
                content = widget._advanced.content
                self.assertTrue(content.isAncestorOf(widget._training_relation))
                if module == "AGE":
                    # No provenance rows in AGE (owner request, 2026-10-30).
                    self.assertFalse(hasattr(widget, "_banner"))
                else:
                    self.assertTrue(content.isAncestorOf(widget._banner))
                    inner = content.layout()
                    self.assertLess(inner.indexOf(widget._banner),
                                    inner.indexOf(widget._training_relation),
                                    "the box follows the provenance rows")
                self.assertEqual(layout.indexOf(widget._training_relation), -1,
                                 "the box is not in the default view")
                alert = layout.indexOf(widget._relation_alert)
                self.assertEqual(alert, layout.indexOf(widget._checkpoint_label) + 1,
                                 "the alert sits directly under the model line")
                self.assertLess(alert, layout.indexOf(widget._controls))
                self.assertTrue(widget._relation_alert.isHidden())

    def test_the_box_title_is_shared_by_seg_and_bud_and_absent_in_age(self) -> None:
        from branch_napari._core import TRAINING_RELATION_TITLE

        titles = {
            module: self._widget(module)._training_relation.title()
            for module in self.factories
        }
        self.assertEqual(titles["SEG"], TRAINING_RELATION_TITLE)
        self.assertEqual(titles["BUD"], TRAINING_RELATION_TITLE)
        # AGE's caption overlapped the verdict line in the napari theme (owner
        # request, 2026-10-30); the tooltip still states the question.
        self.assertEqual(titles["AGE"], "")
        self.assertTrue(self._widget("AGE")._training_relation.toolTip())

    def test_the_old_section_one_messages_are_gone(self) -> None:
        """The answer must appear in exactly one place."""
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                self.assertFalse(hasattr(widget, "_corpus_note"))
                self.assertFalse(hasattr(widget, "_provenance_label"))

    def test_the_box_is_hidden_without_applicable_relation_evidence(self) -> None:
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                self.assertTrue(widget._training_relation.isHidden())
                widget._input_path = Path("clip") / "movie.tif"
                widget._refresh_training_relation()
                self.assertTrue(widget._training_relation.isHidden())

    def test_seg_warns_only_for_a_path_inside_the_training_root(self) -> None:
        widget = self._widget("SEG")
        with tempfile.TemporaryDirectory() as directory:
            training_root = Path(directory) / "training"
            widget._input_path = training_root / "case" / "movie.tif"
            with patch("branch.shared.paths.resolve_dataset", return_value=training_root):
                widget._refresh_training_relation()
                self.assertFalse(widget._training_relation.isHidden())
                self.assertIn("INSIDE the training data", widget._training_relation.headline_text())
                self.assertFalse(widget._relation_alert.isHidden())
                self.assertIn("INSIDE the training data", widget._relation_alert.text())

                widget._input_path = Path(directory) / "validation" / "movie.tif"
                widget._refresh_training_relation()
                self.assertTrue(widget._training_relation.isHidden())
                self.assertTrue(widget._relation_alert.isHidden())

    def test_age_reports_outside_with_the_measured_metric_as_evidence(self) -> None:
        """The verbose disjointness sentence is replaced by a recorded number."""
        from branch_napari._examples import AgeMetric, ClipRecord, SplitRelation

        widget = self._widget("AGE")
        clip = ClipRecord("acq", Path("acq") / "movie.tif", None,
                          SplitRelation.ABSENT, "note")
        widget._clips = [clip]
        widget._input_path = clip.path
        widget._checkpoint_path = Path("model.pth")
        widget._metric = AgeMetric(True, 12.02820932497465, "locked synthetic test")
        widget._refresh_training_relation()
        evidence = widget._training_relation.evidence_text()
        self.assertIn("Outside", widget._training_relation.headline_text())
        self.assertFalse(widget._training_relation.isHidden(),
                         "the Advanced box states that the movie is outside")
        self.assertTrue(widget._relation_alert.isHidden(), "outside raises no alert")
        self.assertIn("age_category_mae 12.028 frames", evidence)
        self.assertIn("locked synthetic test", evidence)
        self.assertNotIn("no real acquisition appears among them", evidence)
        self.assertNotIn("hash-verified", evidence)

    def test_a_checkpoint_with_no_readable_metric_says_so(self) -> None:
        from branch_napari._examples import AgeMetric, ClipRecord, SplitRelation

        widget = self._widget("AGE")
        clip = ClipRecord("acq", Path("acq") / "movie.tif", None,
                          SplitRelation.ABSENT, "note")
        widget._clips = [clip]
        widget._input_path = clip.path
        widget._checkpoint_path = Path("model.pth")
        widget._metric = AgeMetric(False, reason="absent")
        widget._refresh_training_relation()
        self.assertIn("Outside", widget._training_relation.headline_text())
        self.assertIn("No recorded age_category_mae",
                      widget._training_relation.evidence_text())

    def test_a_movie_outside_the_catalog_is_unknown_not_outside(self) -> None:
        """AGE's disjointness argument covers the catalog, not an arbitrary file."""
        widget = self._widget("AGE")
        widget._clips = []
        widget._input_path = Path("elsewhere") / "mystery.tif"
        widget._checkpoint_path = Path("model.pth")
        widget._refresh_training_relation()
        self.assertIn("Unknown", widget._training_relation.headline_text())
        self.assertFalse(widget._relation_alert.isHidden(), "unknown is an alert")
        self.assertIn("Unknown", widget._relation_alert.text())

    def test_the_box_updates_when_the_model_changes(self) -> None:
        from branch_napari._examples import SplitsRecord, acquisition_group_for

        widget = self._widget("BUD")
        directory = "23.12.07 221NG overnight 30s-cut_1_355"
        group = acquisition_group_for(directory)
        widget._input_path = Path(directory) / "movie.tif"
        widget._checkpoint_path = Path("model.pth")

        widget._set_training_splits(SplitsRecord(True, train=(group,)))
        self.assertIn("INSIDE the training data",
                      widget._training_relation.headline_text())
        self.assertFalse(widget._relation_alert.isHidden())

        widget._set_training_splits(SplitsRecord(True, train=("someone else",)))
        self.assertIn("Outside", widget._training_relation.headline_text())
        self.assertTrue(widget._relation_alert.isHidden())


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class ReadinessLineTests(unittest.TestCase):
    """The status line sits above Run, and never promises full-movie inference."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._age_widget import AgeInferenceWidget
        from branch_napari._bud_widget import BudInferenceWidget
        from branch_napari._seg_widget import SegInferenceWidget
        from branch_napari._tot_widget import TotInferenceWidget

        self.factories = {
            "SEG": SegInferenceWidget,
            "BUD": BudInferenceWidget,
            "AGE": AgeInferenceWidget,
        }
        # TOT shares the run controls and the wording; its model loading is
        # covered in test_tot_widget.py.
        self.all_factories = dict(self.factories, TOT=TotInferenceWidget)
        self.widgets = []

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()

    def _widget(self, module):
        widget = self.all_factories[module](None, autoload_defaults=False)
        self.widgets.append(widget)
        return widget

    def test_the_status_line_is_above_the_run_button(self) -> None:
        for module in self.all_factories:
            with self.subTest(module=module):
                controls = self._widget(module)._controls
                layout = controls.layout()
                status = layout.indexOf(controls._status)
                self.assertGreaterEqual(status, 0, "status must be in the layout")
                # The buttons live in a nested row, so compare against geometry
                # rather than layout index alone.
                controls.resize(320, 120)
                controls.show()
                self.app.processEvents()
                self.assertLess(
                    controls._status.y(), controls._run.y(),
                    "the readiness line must be read before the button is pressed",
                )
                self.assertEqual(status, 0, "status is the first row of RunControls")

    def test_no_readiness_message_promises_full_movie_inference(self) -> None:
        for module in self.all_factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                widget._controls.set_status("Default model loaded: x. Ready for inference.")
                self.assertNotIn("full-movie", widget._controls._status.text())
                self.assertIn("Ready for inference.", widget._controls._status.text())

    def test_the_readiness_message_is_worded_identically_everywhere(self) -> None:
        """One wording, produced by the same code path in all four widgets."""
        import inspect

        from branch_napari import _age_widget, _bud_widget, _seg_widget, _tot_widget

        sources = {
            module.__name__: inspect.getsource(module.__dict__[name])
            for module, name in (
                (_seg_widget, "SegInferenceWidget"),
                (_bud_widget, "BudInferenceWidget"),
                (_age_widget, "AgeInferenceWidget"),
                (_tot_widget, "TotInferenceWidget"),
            )
        }
        for name, source in sources.items():
            with self.subTest(widget=name):
                self.assertIn("Ready for inference.", source)
                self.assertNotIn("Ready for full-movie inference", source)

    def test_the_readiness_message_updates_when_the_model_changes(self) -> None:
        for module in self.factories:
            with self.subTest(module=module):
                widget = self._widget(module)
                widget._predictor = object()
                if module == "SEG":
                    widget._soma_predictor = object()
                widget._on_checkpoint_load_finished(
                    widget._checkpoint_load_id, True, "configured model key"
                )
                first = widget._controls._status.text()
                # The canonical model is named on the model line, so the status
                # says only that the dock is ready (owner request, 2026-10-30).
                self.assertEqual(first, "Ready for inference.")
                self.assertNotIn("configured model key", first)
                self.assertNotIn("Default model loaded", first)

                widget._on_checkpoint_load_finished(
                    widget._checkpoint_load_id, False, "operator selected"
                )
                second = widget._controls._status.text()
                self.assertNotEqual(first, second)
                self.assertIn("Model loaded", second)
                self.assertIn("operator selected", second)

    def test_a_stale_checkpoint_load_never_overwrites_the_status(self) -> None:
        widget = self._widget("SEG")
        widget._predictor = object()
        widget._checkpoint_load_id = 5
        widget._controls.set_status("current")
        widget._on_checkpoint_load_finished(4, True, "stale source")
        self.assertEqual(widget._controls._status.text(), "current")


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class ParameterVisibilityTests(unittest.TestCase):
    """Advanced parameter names must stay readable in a narrowed dock.

    The regression this guards against is specific: form labels used to take
    ``QSizePolicy.Ignored``, which lets a narrow dock squeeze them to zero width,
    so the parameter *names* disappeared while their spin boxes remained.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _widgets(self):
        from branch_napari._age_widget import AgeInferenceWidget
        from branch_napari._bud_widget import BudInferenceWidget
        from branch_napari._seg_widget import SegInferenceWidget
        from branch_napari._tot_widget import TotInferenceWidget

        return [
            factory(None, autoload_defaults=False)
            for factory in (
                SegInferenceWidget, BudInferenceWidget, AgeInferenceWidget, TotInferenceWidget,
            )
        ]

    def test_no_parameter_name_is_clipped_at_a_narrow_dock_width(self) -> None:
        from qtpy.QtWidgets import QLabel

        for widget in self._widgets():
            try:
                widget._advanced.set_expanded(True)
                for width in (240, 280, 360, 400):
                    widget.resize(width, 1400)
                    widget.show()
                    self.app.processEvents()
                    for label in widget.findChildren(QLabel):
                        if label.buddy() is None or not label.text():
                            continue
                        with self.subTest(widget=type(widget).__name__,
                                          width=width, label=label.text()):
                            self.assertGreaterEqual(
                                label.width() + 1, label.sizeHint().width(),
                                f"{label.text()!r} is clipped at {width}px",
                            )
            finally:
                widget.close()

    def test_every_parameter_name_and_control_shares_one_definition(self) -> None:
        from qtpy.QtWidgets import QAbstractSpinBox, QCheckBox, QComboBox, QLabel, QLineEdit

        calibration = {
            "First frame index", "Frame interval (s)",
            "Pixel size row (µm)", "Pixel size column (µm)",
        }
        expected = {
            "SegInferenceWidget": {"Movie", "Frame range", "Inference device", "Mask threshold"},
            "BudInferenceWidget": {
                "Movie", "Frame range", "Inference device",
                "Probability threshold", "Minimum area (px)",
            } | calibration,
            "AgeInferenceWidget": {
                "Movie", "Frame range", "Inference device", "Reverse survival field",
                "Stability field", "Tile size (px)", "Tile overlap (px)", "Tile batch size",
            } | calibration,
            # TOT has one frame base for every stage, so no "First frame index".
            "TotInferenceWidget": {
                "Movie", "Stages", "Frame range", "Inference device",
            } | (calibration - {"First frame index"}),
        }
        for widget in self._widgets():
            try:
                names = set()
                for label in widget.findChildren(QLabel):
                    buddy = label.buddy()
                    if buddy is None or not label.text():
                        continue
                    names.add(label.text())
                    with self.subTest(widget=type(widget).__name__, label=label.text()):
                        self.assertTrue(label.toolTip().strip(), "label has no definition")
                        self.assertEqual(
                            label.toolTip(), buddy.toolTip(),
                            "the name and its control must show the same definition",
                        )
                # The exact set, so a parameter can neither vanish nor appear
                # unnoticed; SEG's fixed profile is a note, not four controls.
                self.assertEqual(names, expected[type(widget).__name__])
                for control in widget._advanced.content.findChildren(
                    (QAbstractSpinBox, QCheckBox, QComboBox, QLineEdit)
                ):
                    # Spin boxes own an internal QLineEdit that carries no
                    # tooltip of its own and inherits the parent's on hover.
                    if isinstance(control.parent(), QAbstractSpinBox):
                        continue
                    with self.subTest(widget=type(widget).__name__,
                                      control=type(control).__name__):
                        self.assertTrue(control.toolTip().strip())
            finally:
                widget.close()

    def test_the_dock_still_narrows_inside_napari(self) -> None:
        for widget in self._widgets():
            try:
                with self.subTest(widget=type(widget).__name__):
                    self.assertLessEqual(widget.minimumSizeHint().width(), 320)
            finally:
                widget.close()

    def test_a_parameter_without_a_definition_is_a_build_error(self) -> None:
        """The tooltip is required, so a new parameter cannot ship undocumented."""
        from qtpy.QtWidgets import QSpinBox

        from branch_napari import _qt

        form = _qt.compact_form_layout()
        with self.assertRaises(ValueError):
            _qt.add_form_row(form, "Undocumented", QSpinBox(), "   ")


if __name__ == "__main__":
    unittest.main()
