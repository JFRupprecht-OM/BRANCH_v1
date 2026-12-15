"""Headless Qt checks for the AGE widget: gating, layers, alignment, consent.

Reuses the fake viewer from ``test_widgets`` rather than defining a second one,
so the AGE layer assertions are made against the same harness the SEG and BUD
assertions use.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from qtpy.QtWidgets import QApplication, QLabel
except Exception:  # optional plugin dependency
    QApplication = None
    QLabel = None

from branch_napari._core import (
    AGE_DEFAULT_FRAME_WINDOW,
    AGE_TEMPORAL_HISTORY,
    FRAME_RANGE_ENTIRE_TEXT,
)
from tests.napari.test_widgets import _IdleWorker, _Viewer, capturing_worker


def _age_result(planes=2, shape=(8, 8), first_source=63, *, reverse=False, stability=False):
    """Build a contract-valid AgeResult without running a model."""
    from branch.age.contracts import AgeField, AgeResult, AgeSequenceMetadata

    frame_count = first_source + planes
    rows, columns = shape
    values = np.zeros((planes, rows, columns), dtype=np.float32)
    validity = np.zeros((planes, rows, columns), dtype=bool)
    validity[:, 2:6, 2:6] = True
    values[validity] = 5.0
    confidence = np.zeros_like(values)
    confidence[validity] = 0.8
    capped = np.zeros_like(validity)
    birth = np.full(values.shape, np.nan, dtype=np.float32)
    for plane in range(planes):
        birth[plane][validity[plane]] = float(first_source + plane) - 5.0
    metadata = AgeSequenceMetadata(
        sequence_id="fixture",
        frame_indices=list(range(frame_count)),
        storage_axes="TYX",
        registration_state="unknown",
    )
    forward = AgeField(
        values=values, validity_mask=validity, confidence_map=confidence,
        capped_mask=capped, source_frame_indices=list(range(first_source, first_source + planes)),
        kind="forward_age", birth_frame_map=birth,
    )
    reverse_field = None
    if reverse:
        reverse_field = AgeField(
            values=values.copy(), validity_mask=validity.copy(),
            confidence_map=confidence.copy(), capped_mask=capped.copy(),
            source_frame_indices=list(range(planes)), kind="reverse_survival",
        )
    stability_field = None
    if stability:
        # The contract fixes the stability domain to frame_indices[63 : T-63], so
        # it is only non-empty once T >= 127. Deriving it here rather than
        # hardcoding a plane count is what keeps the fixture contract-valid.
        # frame_indices[63 : T-63], so the count is T-126, not T-127.
        indices = list(range(first_source, frame_count - (AGE_TEMPORAL_HISTORY - 1)))
        if not indices:
            raise AssertionError(
                f"stability needs at least {2 * AGE_TEMPORAL_HISTORY - 1} frames; "
                f"this fixture has {frame_count}"
            )
        count = len(indices)
        stability_field = AgeField(
            values=values[:count].copy(), validity_mask=validity[:count].copy(),
            confidence_map=confidence[:count].copy(), capped_mask=capped[:count].copy(),
            source_frame_indices=indices, kind="stability",
        )
    return AgeResult(
        forward=forward, metadata=metadata,
        reverse_survival=reverse_field, stability=stability_field,
    )


def _stub_display(result):
    """A membrane display for ``result`` without running seg-default (mask: a centre square)."""
    from branch.age.visualization import compose_age_membrane_planes
    from branch_napari._worker import AgeMembraneDisplay

    planes, rows, columns = result.age_frames.shape
    masks = np.zeros((planes, rows, columns), dtype=bool)
    masks[:, 3:5, 3:5] = True
    frames = np.full((planes, rows, columns), 100, dtype=np.uint8)
    composite = compose_age_membrane_planes(
        frames, (0.0, 255.0), result.age_frames, result.validity_mask, result.confidence_map, masks
    )
    return AgeMembraneDisplay(
        masks, composite, (0.0, 255.0), {"schema": "branch_napari.age.membrane-display/v1"}
    )


@unittest.skipUnless(QApplication is not None, "qtpy/Qt is not installed")
class AgeWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        from branch_napari._age_widget import AgeInferenceWidget

        self.AgeInferenceWidget = AgeInferenceWidget
        self.viewer = _Viewer()
        self.widgets = []

    def tearDown(self) -> None:
        for widget in self.widgets:
            widget.close()
        self.app.processEvents()

    def _age(self, viewer=None):
        widget = self.AgeInferenceWidget(
            self.viewer if viewer is None else viewer, autoload_defaults=False
        )
        self.widgets.append(widget)
        return widget

    def _loaded(self, frames=70, shape=(8, 8)):
        """A widget with a movie and a stub predictor in place, ready to gate."""
        from branch_napari._core import validate_age_input

        widget = self._age()
        widget._frames = np.zeros((frames,) + shape, dtype=np.uint8)
        widget._detected_axes = "TYX"
        widget._input_path = Path("movie_dt60s_ij_sift.tif")
        widget._movie_layer_name = "movie"
        widget._axis_assertion.setChecked(True)
        # What a real load does: the default interval is capped to this movie.
        widget._reset_frame_range(validate_age_input(widget._frames.shape, "TYX"))
        return widget

    # ------------------------------------------------------------- layout

    def test_the_default_view_is_compact_with_one_model_line(self) -> None:
        """No numbered steps: movie, frames, one model line, run. The rest is below."""
        widget = self._age()
        for header in ("_movie_header", "_model_header", "_inference_header"):
            self.assertFalse(hasattr(widget, header), header)
        layout = widget.layout()
        row = layout.itemAt(0).layout()
        self.assertIsNotNone(row, "the movie picker is the first row")
        self.assertGreaterEqual(row.indexOf(widget._clip_selector), 0)
        self.assertGreaterEqual(row.indexOf(widget._pick_movie), 0)
        order = [
            widget._input_label, widget._axis_assertion, widget._range_label,
            widget._memory_notice, widget._checkpoint_label, widget._relation_alert,
            widget._controls, widget._advanced, widget._postprocessing, widget._save,
            widget._errors, widget._summary, widget._saved_note,
        ]
        positions = [layout.indexOf(item) for item in order]
        self.assertTrue(all(position >= 0 for position in positions), positions)
        self.assertEqual(positions, sorted(positions), "default-view order")
        self.assertEqual(layout.indexOf(widget._memory_notice),
                         layout.indexOf(widget._range_label) + 1)
        self.assertTrue(widget._range_label.isHidden(),
                        "the range is restated only when it is refused")
        self.assertEqual(layout.indexOf(widget._relation_alert),
                         layout.indexOf(widget._checkpoint_label) + 1)
        self.assertTrue(widget._relation_alert.isHidden())
        self.assertIn("Model", widget._checkpoint_label.text())
        self.assertIn("age-default", widget._checkpoint_label.text())
        self.assertEqual(widget._advanced._toggle.text(), "Advanced configuration")
        content = widget._advanced.content
        for name in (
            "_pick_checkpoint", "_use_default_model", "_training_relation",
            "_device", "_reverse", "_stability", "_tile_size", "_auto_save", "_output_label",
        ):
            self.assertTrue(content.isAncestorOf(getattr(widget, name)), name)
        # AGE shows no provenance rows (owner request, 2026-10-30): the model
        # actions row is followed directly by the relation box.
        self.assertFalse(hasattr(widget, "_banner"))
        self.assertEqual(content.layout().indexOf(widget._training_relation), 1)
        self.assertFalse(content.isAncestorOf(widget._hide_invalid))
        # The three-line "no post-hoc recompute" paragraph became the tooltip of
        # the one control it explained.
        self.assertFalse(hasattr(widget, "_postprocessing_prompt"))
        self.assertIn("no post-hoc recompute", widget._hide_invalid.toolTip())
        self.assertLessEqual(widget.minimumSizeHint().width(), 320)

    def test_use_default_model_reloads_the_canonical_age_artifact(self) -> None:
        from branch_napari._worker import AGE_DEFAULT_ALIAS

        captured = {}
        widget = self._age()
        self.assertTrue(widget._use_default_model.isEnabled())
        with patch("branch_napari._age_widget.as_thread_worker", capturing_worker(captured)):
            widget._use_default_model.click()
        self.assertEqual(captured["artifact"], AGE_DEFAULT_ALIAS)
        self.assertFalse(widget._pick_checkpoint.isEnabled(), "no second load while one is pending")
        self.assertFalse(widget._use_default_model.isEnabled())
        self.assertIn(f"loading verified cache alias {AGE_DEFAULT_ALIAS}",
                      widget._checkpoint_label.text())
        widget._on_checkpoint_load_finished(widget._checkpoint_load_id, True, "canonical alias")
        self.assertTrue(widget._pick_checkpoint.isEnabled())
        self.assertTrue(widget._use_default_model.isEnabled())

    def test_defaults_match_the_other_widgets(self) -> None:
        widget = self._age()
        self.assertFalse(hasattr(widget, "_scope"),
                         "the frozen scope combo is gone; the frame range replaces it")
        # AGE starts on its first 129 frames as a time interval (owner decision
        # 2026-10-30); the entire movie is the other radio button.
        self.assertEqual(widget._range.text(), f"0-{AGE_DEFAULT_FRAME_WINDOW - 1}")
        self.assertFalse(widget._range.entire_selected())
        self.assertTrue(widget._auto_save.isChecked())
        self.assertFalse(widget._advanced.is_expanded())
        self.assertTrue(widget._hide_invalid.isChecked())

    def test_post_processing_is_hidden_until_a_result_exists(self) -> None:
        widget = self._age()
        self.assertFalse(widget._postprocessing.isVisible())
        self.assertFalse(widget._save.isVisible())

    def test_no_threshold_control_is_offered(self) -> None:
        """AGE has no post-hoc recompute; a threshold would be a control that lies."""
        widget = self._age()
        for absent in ("_threshold", "_min_area", "_recompute"):
            self.assertFalse(hasattr(widget, absent), absent)

    def test_every_labelled_control_has_a_tooltip(self) -> None:
        widget = self._age()
        missing = []
        for label in widget.findChildren(QLabel):
            buddy = label.buddy()
            if buddy is not None and not label.toolTip():
                missing.append(label.text())
        self.assertEqual(missing, [])

    def test_advanced_controls_carry_tooltips(self) -> None:
        widget = self._age()
        for control in (
            widget._clip_selector, widget._pick_movie, widget._axis_assertion,
            widget._pick_checkpoint, widget._use_default_model, widget._range,
            widget._device, widget._reverse,
            widget._stability, widget._tile_size, widget._overlap, widget._tile_batch,
            widget._first_frame, widget._interval, widget._pixel_row, widget._pixel_column,
            widget._auto_save, widget._hide_invalid, widget._export_overlay, widget._save,
        ):
            with self.subTest(control=control.objectName() or type(control).__name__):
                self.assertTrue(control.toolTip())

    # --------------------------------------------------------------- gate

    def test_run_is_blocked_without_a_movie(self) -> None:
        widget = self._age()
        self.assertIn(str(AGE_TEMPORAL_HISTORY), widget._controls._blocked_reason)

    def test_a_movie_shorter_than_one_window_names_the_frame_requirement(self) -> None:
        widget = self._age()
        widget._frames = np.zeros((11, 8, 8), dtype=np.uint8)
        widget._detected_axes = "QYX"
        widget._refresh_gate()
        reason = widget._controls._blocked_reason
        self.assertIn("64", reason)
        self.assertFalse(widget._controls._run.isEnabled())

    def test_an_unasserted_time_axis_blocks_the_run(self) -> None:
        widget = self._loaded()
        widget._detected_axes = "ZYX"
        widget._axis_assertion.setChecked(False)
        widget._refresh_gate()
        self.assertIn("third axis is time", widget._controls._blocked_reason)

    def test_a_missing_checkpoint_blocks_the_run(self) -> None:
        widget = self._loaded()
        widget._refresh_gate()
        from branch_napari._worker import GET_MODELS_BUTTON_TEXT

        self.assertIn(GET_MODELS_BUTTON_TEXT, widget._controls._blocked_reason)
        self.assertIn("BRANCH record on Zenodo", widget._controls._blocked_reason)
        self.assertNotIn("branch.models fetch", widget._controls._blocked_reason)
        self.assertIn("trusted provisional checkpoint", widget._controls._blocked_reason)

    def test_user_selected_named_channels_display_soma_but_infer_from_membrane(self) -> None:
        import tifffile

        with tempfile.TemporaryDirectory() as directory:
            movie = Path(directory) / "age_channels.ome.tif"
            source = np.empty((70, 2, 8, 8), dtype=np.uint16)
            source[:, 0] = 801  # soma is first to rule out numeric selection
            source[:, 1] = 93   # membrane is second
            tifffile.imwrite(
                movie,
                source,
                ome=True,
                metadata={
                    "axes": "TCYX",
                    "Channel": {"Name": ["soma fluorescence", "membrane"]},
                },
            )
            widget = self._age()
            widget._set_input(movie)

        np.testing.assert_array_equal(widget._frames, source[:, 1])
        self.assertEqual(widget._detected_axes, "TYX")
        self.assertEqual(widget._sequence_identifier, "age_channels.ome")
        np.testing.assert_array_equal(
            self.viewer.layers["age_channels.ome — membrane signal"].data,
            source[:, 1],
        )
        np.testing.assert_array_equal(
            self.viewer.layers["age_channels.ome — soma signal"].data,
            source[:, 0],
        )
        self.assertFalse(
            self.viewer.layers["age_channels.ome — soma signal"].metadata["inference_input"]
        )
        widget._range.setText("5-68")
        selected = widget._frame_range()
        np.testing.assert_array_equal(
            widget._frames[selected.as_slice()], source[5:69, 1]
        )

    def test_stability_is_disabled_below_its_real_domain(self) -> None:
        widget = self._age()
        widget._frames = np.zeros((100, 8, 8), dtype=np.uint8)
        widget._refresh_stability_availability()
        self.assertFalse(widget._stability.isEnabled())
        self.assertFalse(widget._stability.isChecked())
        self.assertIn("127", widget._stability.toolTip())

        widget._frames = np.zeros((127, 8, 8), dtype=np.uint8)
        widget._refresh_stability_availability()
        self.assertTrue(widget._stability.isEnabled())

    def test_stability_implies_reverse(self) -> None:
        widget = self._age()
        widget._frames = np.zeros((200, 8, 8), dtype=np.uint8)
        widget._refresh_stability_availability()
        widget._stability.setChecked(True)
        self.assertTrue(widget._reverse.isChecked())

    # -------------------------------------------------------------- layers

    def test_result_layers_are_named_and_only_the_age_on_membrane_picture_is_visible(self) -> None:
        widget = self._loaded()
        result = _age_result()
        widget._show_result(result, _stub_display(result))
        names = set(self.viewer.layers._items)
        for name in ("on membrane", "age map", "membrane mask", "confidence", "validity", "capped",
                     "birth frame"):
            self.assertIn(f"movie — AGE {name}", names)
        self.assertTrue(self.viewer.layers["movie — AGE on membrane"].visible)
        for hidden in ("age map", "membrane mask", "confidence", "validity", "capped", "birth frame"):
            self.assertFalse(self.viewer.layers[f"movie — AGE {hidden}"].visible, hidden)

    def test_the_age_map_is_translated_by_the_whole_window(self) -> None:
        """Plane 0 describes source frame 63; omitting the offset is a silent error."""
        widget = self._loaded()
        widget._show_result(_age_result())
        layer = self.viewer.layers["movie — AGE age map"]
        self.assertEqual(tuple(layer.kwargs["translate"]), (63.0, 0.0, 0.0))
        self.assertEqual(self.viewer.dims.steps[0], 63)

    def test_the_reverse_field_is_not_translated(self) -> None:
        """Reverse survival starts at frame 0, so it must not carry the offset."""
        widget = self._loaded()
        widget._show_result(_age_result(reverse=True))
        layer = self.viewer.layers["movie — AGE reverse survival"]
        self.assertEqual(tuple(layer.kwargs["translate"]), (0.0, 0.0, 0.0))

    def test_contrast_limits_span_the_whole_class_axis(self) -> None:
        widget = self._loaded()
        widget._show_result(_age_result())
        layer = self.viewer.layers["movie — AGE age map"]
        self.assertEqual(tuple(layer.kwargs["contrast_limits"]), (0.0, 63.0))

    def test_the_numeric_age_layer_uses_viridis(self) -> None:
        """Owner decisions D65 and D66: viridis only, passed to napari by name."""
        widget = self._loaded()
        widget._show_result(_age_result(reverse=True))
        self.assertEqual(self.viewer.layers["movie — AGE age map"].kwargs["colormap"], "viridis")
        self.assertEqual(
            self.viewer.layers["movie — AGE reverse survival"].kwargs["colormap"], "viridis"
        )

    def test_invalid_pixels_render_as_nan_by_default(self) -> None:
        widget = self._loaded()
        result = _age_result()
        widget._show_result(result)
        shown = self.viewer.layers["movie — AGE age map"].data
        self.assertTrue(np.isnan(shown[~result.validity_mask]).all())
        np.testing.assert_allclose(shown[result.validity_mask], 5.0)

    def test_unhiding_invalid_pixels_redraws_without_rerunning(self) -> None:
        widget = self._loaded()
        result = _age_result()
        widget._result = result
        widget._show_result(result)
        widget._hide_invalid.setChecked(False)
        shown = self.viewer.layers["movie — AGE age map"].data
        self.assertFalse(np.isnan(shown).any())
        np.testing.assert_array_equal(shown[~result.validity_mask], 0.0)

    def test_rerunning_replaces_result_layers_instead_of_duplicating(self) -> None:
        widget = self._loaded()
        widget._show_result(_age_result())
        first = len(self.viewer.layers._items)
        widget._show_result(_age_result())
        self.assertEqual(len(self.viewer.layers._items), first)

    def test_stability_and_reverse_layers_appear_only_when_present(self) -> None:
        widget = self._loaded()
        widget._show_result(_age_result())
        self.assertNotIn("movie — AGE stability", self.viewer.layers._items)
        # 65 planes means 128 frames, the shortest movie with a stability domain.
        widget._show_result(_age_result(planes=65, reverse=True, stability=True))
        self.assertIn("movie — AGE stability", self.viewer.layers._items)
        self.assertIn("movie — AGE reverse survival", self.viewer.layers._items)
        self.assertEqual(
            self.viewer.layers["movie — AGE stability"].data.shape[0],
            128 - 2 * (AGE_TEMPORAL_HISTORY - 1),
        )

    def test_the_age_layer_records_its_units_and_censoring(self) -> None:
        widget = self._loaded()
        widget._show_result(_age_result())
        metadata = self.viewer.layers["movie — AGE age map"].metadata
        self.assertEqual(metadata["units"], "frames")
        self.assertTrue(metadata["terminal_class_is_right_censored"])

    # ------------------------------------------------------------- consent

    def test_the_automatic_default_uses_the_canonical_registry_alias(self) -> None:
        widget = self._age()
        captured = {}

        def _capture(function):
            def _factory(**kwargs):
                captured.update(kwargs)
                return _IdleWorker()
            return _factory

        with patch("branch_napari._age_widget.as_thread_worker", _capture):
            with patch("branch_napari._age_widget._qt.confirm", return_value=False) as dialog:
                widget._start_artifact_load()
        self.assertEqual(captured.get("artifact"), "age-default")
        self.assertNotIn("allow_provisional", captured)
        dialog.assert_not_called()

    def test_missing_canonical_model_names_the_zenodo_snapshot_route(self) -> None:
        from branch_napari._worker import GET_MODELS_BUTTON_TEXT, MODEL_RECORD_URL

        widget = self._age()
        widget._checkpoint_load_id = 4
        widget._on_artifact_load_error(RuntimeError("not cached"), 4)
        text = widget._checkpoint_label.text()
        self.assertIn("age-default", text)
        self.assertIn(GET_MODELS_BUTTON_TEXT, text)
        self.assertIn(MODEL_RECORD_URL, text)
        self.assertTrue(widget._checkpoint_label.openExternalLinks())
        self.assertFalse(widget._get_models.isHidden())
        self.assertIn(GET_MODELS_BUTTON_TEXT, widget._controls._status.text())
        self.assertNotIn("branch.models fetch", text + widget._controls._status.text())
        self.assertIsNone(widget._predictor)

    def test_loaded_canonical_model_shows_qualified_promotion_without_campaign_lookup(self) -> None:
        from branch.age.portable import historical_age_config
        from branch_napari._worker import AgeCheckpointLoad

        widget = self._age()
        widget._checkpoint_load_id = 8
        config = historical_age_config()
        payload = AgeCheckpointLoad(
            path=Path("cache/model.safetensors"),
            predictor=SimpleNamespace(config=config),
            payload={
                "artifact_id": "mep_20260727_age_weighted_resnet50_v1",
                "provisional": False,
                "promoted": True,
                "runtime_contract_kind": "new_stabilized_runtime_not_historical_reproduction",
                "historical_numerical_equivalence": False,
                "historical_reference_valid_case_count": 31,
                "historical_reference_expected_case_count": 33,
                "target_base": "unknown",
                "support_rule": "none",
                "calibration": {"scope": "adapter_default_not_source_claim"},
            },
            config=config,
            model_card=None,
        )
        with patch("branch_napari._age_widget.read_age_campaign_splits") as splits, \
             patch("branch_napari._age_widget.read_age_metric") as metric:
            widget._on_checkpoint_loaded(payload, 8, True)
        splits.assert_not_called()
        metric.assert_not_called()
        self.assertIn("not historical numerical parity", widget._checkpoint_label.text())
        self.assertIn("31/33", widget._checkpoint_label.text())
        self.assertNotIn("provenance warning", widget._checkpoint_label.text(),
                         "AGE's model line carries no pointer (owner request, 2026-10-30)")

    def test_declining_provisional_use_blocks_a_picked_checkpoint(self) -> None:
        widget = self._age()
        started = []
        with patch("branch_napari._age_widget._qt.pick_file", return_value="picked.pth"), \
             patch("branch_napari._age_widget.classify_checkpoint_trust") as trust, \
             patch("branch_napari._age_widget._qt.confirm", return_value=False), \
             patch.object(widget, "_start_checkpoint_load", lambda *a, **k: started.append(1)):
            trust.return_value = __import__(
                "branch_napari._core", fromlist=["TrustDecision"]
            ).TrustDecision(True, "configured_model_root")
            widget._on_pick_checkpoint()
        self.assertEqual(started, [])
        self.assertIn("provisional", widget._controls._status.text())

    # ------------------------------------------------------------- outputs

    def test_the_output_label_names_the_age_workflow_directory(self) -> None:
        widget = self._age()
        widget._input_path = Path("clip") / "movie_dt60s_ij_sift.tif"
        widget._movie_layer_name = "clip"
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": directory}, clear=False):
                widget._update_output_label()
        text = widget._output_label.text().replace("\\", "/")
        self.assertIn("napari/age/clip", text)

    def test_changing_inference_options_warns_that_a_rerun_is_needed(self) -> None:
        widget = self._loaded()
        widget._result = _age_result()
        widget._result_settings = widget._settings_signature()
        widget._tile_batch.setValue(widget._tile_batch.value() + 1)
        self.assertIn("rerun", widget._controls._status.text())

    def test_the_result_summary_states_the_source_frames_and_the_membrane_age(self) -> None:
        """Owner request, 2026-10-30: no "% of pixels valid", as in TOT."""
        summary = self.AgeInferenceWidget._result_summary
        result = _age_result(planes=3)
        self.assertEqual(summary(result), "Done — 3 age planes (frames 63 to 65).")
        # Row 2 of every plane: age 5 on its four valid pixels, 0 on the four
        # invalid ones, which are no age and must not pull the mean down.
        masks = np.zeros(np.shape(result.age_frames), dtype=bool)
        masks[:, 2, :] = True
        self.assertEqual(
            summary(result, SimpleNamespace(masks=masks)),
            "Done — 3 age planes (frames 63 to 65); mean age 5.0 frames along the membrane.",
        )
        self.assertEqual(
            summary(result, SimpleNamespace(masks=np.zeros_like(masks))),
            "Done — 3 age planes (frames 63 to 65); no age on the membrane.",
        )
        self.assertEqual(summary(_age_result(planes=1)), "Done — 1 age plane (frame 63).")

    def test_a_saved_run_keeps_its_summary_above_the_save_line(self) -> None:
        """Owner requests, 2026-10-30: as in TOT."""
        from branch_napari._worker import AgeRunResult

        widget = self._loaded()
        result = _age_result()
        widget._run_id = 4
        destination = Path("age-run")
        widget._automatic_output = (4, destination)
        payload = AgeRunResult(result, np.zeros((65, 8, 8)), 4, display=_stub_display(result))
        with patch.object(widget, "_start_save") as start_save:
            widget._on_returned(payload)
        start_save.assert_called_once_with(destination, 4, automatic=True)
        self.assertEqual(
            widget._summary.text(),
            "Done — 2 age planes (frames 63 to 64); mean age 5.0 frames along the membrane.",
        )
        self.assertEqual(widget._controls._status.text(), "Ready for inference.")
        widget._on_save_returned(destination, 4, True)
        self.assertEqual(
            widget._saved_note.text(),
            f"Analysis and image output automatically saved to {destination}",
        )
        self.assertFalse(widget._summary.isHidden())
        widget._invalidate_result()
        self.assertTrue(widget._summary.isHidden())
        self.assertTrue(widget._saved_note.isHidden())

    # -------------------------------------------------------- frame range

    def test_the_range_defaults_to_the_first_129_frames(self) -> None:
        widget = self._loaded(frames=200)
        widget._refresh_range()
        self.assertEqual(widget._range.text(), "0-128")
        from branch_napari._core import age_output_planes

        selected = widget._frame_range()
        self.assertTrue(selected.accepted)
        self.assertEqual(selected.count, AGE_DEFAULT_FRAME_WINDOW)
        self.assertFalse(selected.entire)
        self.assertEqual(age_output_planes(selected.count), 66)
        widget._range.set_entire(True)
        self.assertEqual(widget._range.text(), FRAME_RANGE_ENTIRE_TEXT)
        self.assertEqual(widget._frame_range().count, 200)
        self.assertEqual(age_output_planes(widget._frame_range().count), 137)

    def test_the_resolved_range_gives_the_planes_and_their_source_frames(self) -> None:
        """The arithmetic the run uses; no "Will process" line restates it (2026-10-30)."""
        from branch_napari._core import age_output_planes

        widget = self._loaded(frames=200)
        widget._range.setText("10-100")
        selected = widget._frame_range()
        self.assertEqual((selected.start, selected.stop, selected.count), (10, 100, 91))
        # 91 frames give 91-63 = 28 planes, the first describing frame 10+63.
        self.assertEqual(age_output_planes(selected.count), 28)
        self.assertEqual(selected.start + AGE_TEMPORAL_HISTORY - 1, 73)
        self.assertTrue(widget._range_label.isHidden())
        self.assertNotIn("Will process", widget._range_label.text())

    def test_a_range_shorter_than_one_window_is_refused(self) -> None:
        """``10-20`` is the most likely mistake here and cannot yield a plane."""
        from branch.age.config import AgeConfig

        widget = self._loaded(frames=200)
        widget._predictor = SimpleNamespace(config=AgeConfig())
        widget._range.setText("10-20")
        reason = widget._controls._blocked_reason
        self.assertIn("64", reason)
        self.assertFalse(widget._controls._run.isEnabled())
        self.assertIn("64", widget._range_label.text())

    def test_only_the_selected_frames_reach_the_pipeline(self) -> None:
        from branch.age.config import AgeConfig

        from tests.napari.test_widgets import capturing_worker

        captured = {}
        widget = self._loaded(frames=200)
        widget._input_path = self._real_movie(200)
        widget._predictor = SimpleNamespace(config=AgeConfig())
        widget._checkpoint_config = AgeConfig()
        widget._range.setText("10-100")
        widget._auto_save.setChecked(False)
        with patch("branch_napari._age_widget.as_thread_worker", capturing_worker(captured)):
            widget._on_run()
        self.assertEqual(captured["frames"].shape, (91, 8, 8))
        # frame_indices stay absolute, so source_frame_indices remain aligned.
        self.assertEqual(list(captured["metadata"].frame_indices), list(range(10, 101)))

    def test_a_first_frame_index_composes_with_the_range(self) -> None:
        widget = self._loaded(frames=200)
        widget._input_path = self._real_movie(200)
        widget._range.setText("10-100")
        widget._first_frame.setValue(1000)
        metadata = widget._build_metadata(widget._frame_range())
        self.assertEqual(list(metadata.frame_indices), list(range(1010, 1101)))

    def test_result_layers_shift_onto_the_processed_frames(self) -> None:
        widget = self._loaded(frames=200)
        widget._range.setText("10-100")
        widget._result_range = widget._frame_range()
        widget._show_result(_age_result(reverse=True))
        age = self.viewer.layers["movie — AGE age map"]
        self.assertEqual(tuple(age.kwargs["translate"]), (73.0, 0.0, 0.0))
        reverse = self.viewer.layers["movie — AGE reverse survival"]
        self.assertEqual(tuple(reverse.kwargs["translate"]), (10.0, 0.0, 0.0),
                         "reverse survival starts at the range's first frame")
        self.assertEqual(self.viewer.dims.steps[0], 73)

    def test_stability_follows_the_selected_frames_not_the_movie(self) -> None:
        widget = self._loaded(frames=200)
        widget._refresh_range()
        self.assertTrue(widget._stability.isEnabled())
        widget._range.setText("0-99")
        self.assertFalse(widget._stability.isEnabled(),
                         "100 selected frames have no stability domain")
        self.assertFalse(widget._stability.isChecked())
        widget._range.setText("0-126")
        self.assertTrue(widget._stability.isEnabled())

    def test_the_memory_envelope_shrinks_with_the_range(self) -> None:
        widget = self._loaded(frames=200)
        widget._refresh_range()
        whole = widget._memory.required_bytes
        widget._range.setText("0-127")
        self.assertLess(widget._memory.required_bytes, whole)

    def _real_movie(self, frames):
        """A movie on disk, because metadata construction hashes the input."""
        import tifffile

        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory, True)
        movie = Path(directory) / "clip" / "movie_dt60s_ij_sift.tif"
        movie.parent.mkdir(parents=True)
        tifffile.imwrite(
            movie, np.zeros((frames, 8, 8), dtype=np.uint8),
            metadata={"axes": "ZYX"}, photometric="minisblack",
        )
        return movie


if __name__ == "__main__":
    unittest.main()
