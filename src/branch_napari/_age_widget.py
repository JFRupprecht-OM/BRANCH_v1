"""BRANCH.AGE dock widget: full-movie local-age inference.

AGE consumes raw movie frames only. It needs a whole 64-frame temporal window per
output plane, so ``T`` frames yield ``T-63`` planes and forward plane *i*
describes source frame *i+63* -- the endpoint of its window, never its start.

Three things make this widget differ from SEG and BUD rather than copy them:

* **The shared 11-frame demo clip is unusable.** It is shorter than one window.
  This widget opens the same acquisition at full length from a different catalog
  key, and offers the whole ten-movie real corpus.
* **The canonical AGE model runs its promoted historical runtime.** It is loaded
  only from the shared verified cache. Since release record V2 (2026-10-28)
  age-default runs ``historical_train_bn_b1_v1``: it reproduces the stored
  historical outputs at class R, not bitwise, and runs forward age only, so the
  dock locks the reverse, stability and tiling controls while that model is
  loaded, and Run stays disabled while a run or its inference thread is alive.
  Operator-selected legacy checkpoints remain provisional and require explicit
  consent.
* **There is no post-hoc numeric recompute.** No logits are retained and the
  scalar head's conversion is fixed, so the post-processing section is display
  and export only. Offering a threshold here would imply a control that does
  nothing.
* **AGE is shown on the membrane** (owner decisions D60-D67). After AGE, the same
  worker runs the promoted seg-default model on every AGE source frame
  (probability above the release threshold 0.3, not skeletonized) and draws
  "AGE on membrane": viridis at up to 32 % opacity, scaled by confidence, only on
  valid membrane pixels, over the grey membrane -- the picture of the
  supplementary movies S7, S8 and S10. The numeric age map (viridis) and the mask
  stay available as hidden layers; without a mask the AGE result is kept.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import _qt
from ._core import register_models_listener
from ._core import (
    AGE_COLORMAP_NAME,
    AGE_DEFAULT_FRAME_WINDOW,
    AGE_TEMPORAL_HISTORY,
    AxisAssertion,
    FrameRange,
    TrainingRelation,
    MemoryEstimate,
    MemoryVerdict,
    ProgressRecord,
    TrustDecision,
    age_output_planes,
    age_sequence_metadata,
    age_translate,
    available_devices,
    classify_checkpoint_trust,
    configured_model_roots,
    default_frame_range_text,
    default_output_dir,
    default_output_root,
    layer_scale,
    membrane_mean_age,
    memory_preflight,
    movie_name_for_path,
    parse_frame_range,
    percentile_contrast_limits,
    plane_translate,
    sha256_file,
    training_relation_report,
    validate_age_input,
)
from ._examples import (
    AGE_EXAMPLE_MOVIE_DIRECTORY,
    DefaultCheckpoint,
    list_age_example_clips,
    read_age_campaign_splits,
    read_age_metric,
    resolve_age_example,
    training_relation_for,
)
from ._movie import add_movie_channel_layers, load_movie_channels
from ._worker import (
    AGE_DEFAULT_ALIAS,
    MODEL_INSTALL_INSTRUCTION,
    MODEL_INSTALL_INSTRUCTION_HTML,
    MODEL_INSTALL_STEPS,
    SEG_DEFAULT_ALIAS,
    AgeCheckpointLoad,
    AgeRunResult,
    CancellationToken,
    age_display_inference_steps,
    as_thread_worker,
    worker_error,
    load_age_artifact_for_plugin,
    load_age_checkpoint_for_plugin,
    load_seg_artifact_for_plugin,
    save_age_run,
)

#: Stability needs a forward and a reverse window to overlap, which first happens
#: at ``2 * 64 - 1`` frames. Below this the field is empty and the control lies.
STABILITY_MINIMUM_FRAMES = 2 * AGE_TEMPORAL_HISTORY - 1

#: Highest exact age. Class 63 means "63 frames or older", so the display range
#: is the whole class axis even though the top class is right-censored.
MAX_AGE_FRAMES = AGE_TEMPORAL_HISTORY - 1

#: One definition, shown on both the range label and the range selector. AGE's floor
#: is the whole temporal window, which makes a short range the most likely
#: mistake here -- ``10-20`` is a perfectly reasonable thing to type and cannot
#: produce a single age plane.
AGE_RANGE_TOOLTIP = (
    "Frames to process. Time interval processes the inclusive zero-based span typed "
    "beside it, such as 0-200; Entire movie processes every frame. At least "
    f"{AGE_TEMPORAL_HISTORY} frames are needed to fill one temporal window, and the first "
    f"{AGE_TEMPORAL_HISTORY - 1} frames of the range fill it rather than producing planes. "
    f"A newly loaded movie starts on its first {AGE_DEFAULT_FRAME_WINDOW} frames "
    f"(0-{AGE_DEFAULT_FRAME_WINDOW - 1}), or all of them if it is shorter."
)


class AgeInferenceWidget(_qt.QWidget):
    """Run AGE over a movie, with progress, cancellation, and provenance."""

    def __init__(self, napari_viewer: Any = None, *, autoload_defaults: bool = True) -> None:
        super().__init__()
        self._viewer = napari_viewer
        self._token = CancellationToken()
        self._worker: Optional[Any] = None
        self._checkpoint_worker: Optional[Any] = None
        self._save_worker: Optional[Any] = None
        self._checkpoint_load_id = 0
        self._run_id = 0
        self._frames: Optional[np.ndarray] = None
        self._detected_axes: Optional[str] = None
        self._input_path: Optional[Path] = None
        self._movie_layer_name: Optional[str] = None
        self._sequence_identifier: Optional[str] = None
        self._input_layer_names: set[str] = set()
        self._owned_result_layer_names: set[str] = set()
        self._clips: List[Any] = []
        self._result_range: Optional[FrameRange] = None
        self._pending_range: Optional[FrameRange] = None
        self._predictor: Optional[Any] = None
        # The device the model was loaded on, how to load it again on another one, the
        # device of the run in flight, and a run that waits for a reload (CPU retry).
        self._loaded_device: Optional[str] = None
        self._reload_model: Optional[Any] = None
        self._pending_device: Optional[str] = None
        self._run_after_load = False
        self._checkpoint_path: Optional[Path] = None
        self._checkpoint_payload: Dict[str, Any] = {}
        self._checkpoint_config: Optional[Any] = None
        self._splits: Optional[Any] = None
        self._metric: Optional[Any] = None
        self._result: Optional[Any] = None
        self._result_settings: Optional[Tuple[Any, ...]] = None
        self._memory: Optional[MemoryEstimate] = None
        self._automatic_output: Optional[Tuple[int, Path]] = None
        self._last_output_path: Optional[Path] = None
        self._runtime_locked = False
        self._unlocked_tooltips: Dict[Any, str] = {}
        # The membrane display of the visible result (D60-D67), the seg-default
        # predictor kept for later runs on the same device, and its loader.
        self._display: Optional[Any] = None
        self._display_error: Optional[str] = None
        self._seg_load: Optional[Any] = None
        self._seg_loader = load_seg_artifact_for_plugin
        self._build()
        if autoload_defaults:
            # Add the default movie layer before the dock constructor returns;
            # model hashing/loading remains asynchronous.
            self._load_default_example()
            _qt.QTimer.singleShot(0, self._load_default_checkpoint)

    # ---------------------------------------------------------------- build

    def _build(self) -> None:
        layout = _qt.QVBoxLayout()
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(5)

        # Movie: the catalog picker and a file browser on one row, then what
        # was loaded. There are no numbered steps: the order of the dock is
        # the order of the work.
        self._clip_selector = _qt.QComboBox()
        self._clip_selector.currentIndexChanged.connect(self._on_clip_selected)
        self._pick_movie = _qt.QPushButton("Browse…")
        self._pick_movie.setToolTip(
            f"Load another grayscale movie TIFF with at least {AGE_TEMPORAL_HISTORY} frames for "
            "AGE inference."
        )
        self._pick_movie.clicked.connect(self._on_pick_movie)
        layout.addLayout(_qt.movie_picker_row(
            self._clip_selector,
            self._pick_movie,
            "Real AGE movies available in the catalog. All are outside the synthetic training "
            "and selection data, and all are part of the real-movie evaluation set of record. "
            "Browse… opens any other movie TIFF.",
        ))
        self._input_label = _qt.note_label("No movie loaded.")
        layout.addWidget(self._input_label)

        self._axis_assertion = _qt.QCheckBox("The third axis is time (not Z)")
        self._axis_assertion.setToolTip(
            "Confirm that the stack's first axis is time; TIFF shape alone cannot distinguish it "
            "from depth, and every packaged AGE movie declares ZYX."
        )
        self._axis_assertion.stateChanged.connect(lambda _: self._refresh_gate())
        layout.addWidget(self._axis_assertion)

        # Frames: the range, what it resolves to, and the memory it needs.
        standard_form = _qt.compact_form_layout()
        self._range = _qt.FrameRangeSelector(
            default_frame_range_text(0, AGE_TEMPORAL_HISTORY, window=AGE_DEFAULT_FRAME_WINDOW),
            AGE_RANGE_TOOLTIP,
        )
        self._range.changed.connect(self._on_range_changed)
        _qt.add_form_row(standard_form, "Frame range", self._range, AGE_RANGE_TOOLTIP)
        layout.addLayout(standard_form)
        # Shown only when the range is refused, with the reason.
        self._range_label = _qt.wrapped_label()
        self._range_label.setToolTip("Why the frame range above cannot be processed.")
        self._range_label.hide()
        layout.addWidget(self._range_label)
        self._memory_notice = _qt.MemoryNotice()
        layout.addWidget(self._memory_notice)

        # Model: one line. The canonical model loads itself from the verified
        # cache; choosing another and the relation to the training data live
        # under Advanced configuration, and the alert below the line appears
        # only when that relation warns. AGE shows no provenance rows and no
        # warning pointer (owner request, 2026-10-30); the checkpoint's fields
        # stay in the load payload.
        self._checkpoint_label = _qt.model_line_label(
            f"<b>Model:</b> canonical AGE model {AGE_DEFAULT_ALIAS}, loaded automatically "
            "from the verified cache."
        )
        layout.addWidget(self._checkpoint_label)
        self._relation_alert = _qt.RelationAlert()
        layout.addWidget(self._relation_alert)
        # The device and its check live under Advanced; its sentence comes up
        # here only when it is a warning.
        self._device = _qt.device_selector(available_devices())
        self._device.resolved.connect(self._on_device_resolved)
        self._device.cpu_retry_requested.connect(self._on_cpu_retry)
        layout.addWidget(self._device.alert)
        layout.addWidget(self._device.copy_line_button)

        self._controls = _qt.RunControls()
        self._controls.run_requested.connect(self._on_run)
        self._controls.cancel_requested.connect(self._on_cancel)
        # Hidden until a model is found missing; any dock's dialog reloads every open dock.
        self._get_models = _qt.get_models_button(self)
        layout.addWidget(self._get_models)
        register_models_listener(self._on_models_installed)
        layout.addWidget(self._controls)

        # Advanced configuration: the model actions, the relation to the
        # training data, the device, the optional fields and tiling, frame
        # metadata and calibration, and automatic saving.
        self._pick_checkpoint = _qt.QPushButton("Choose alternative AGE model...")
        self._pick_checkpoint.setToolTip(
            "Replace the canonical AGE model with another trusted AGE model.pth; a provisional "
            "checkpoint asks for explicit consent."
        )
        self._pick_checkpoint.clicked.connect(self._on_pick_checkpoint)
        self._use_default_model = _qt.QPushButton("Use default model")
        self._use_default_model.setToolTip(
            f"Reload the canonical {AGE_DEFAULT_ALIAS} artifact from the verified cache, "
            "replacing an alternative model."
        )
        self._use_default_model.clicked.connect(self._on_use_default_model)
        model_row = _qt.QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(6)
        model_row.addWidget(self._pick_checkpoint)
        model_row.addWidget(self._use_default_model)
        # No caption: in the napari theme it overlapped the verdict line (owner
        # request, 2026-10-30). The box keeps its tooltip and its frame.
        self._training_relation = _qt.TrainingRelationBox(title="")

        advanced_form = _qt.compact_form_layout()
        _qt.add_form_row(
            advanced_form,
            "Inference device",
            self._device,
            "Automatic uses the graphics card when it computes with a PyTorch build BRANCH was "
            "measured with, and the CPU otherwise. CPU and GPU force one or the other. "
            "Changing the device reloads the AGE model.",
        )
        advanced_form.addRow(self._device.note)  # directly under the choice it explains
        self._reverse = _qt.QCheckBox()
        self._reverse.setToolTip(
            "Also run the model on time-reversed frames to produce a reverse-survival field. "
            "This doubles the runtime."
        )
        self._reverse.stateChanged.connect(lambda _: self._on_inference_option_changed())
        _qt.add_form_row(
            advanced_form,
            "Reverse survival field",
            self._reverse,
            "Also run the model on time-reversed frames; doubles the runtime.",
        )
        self._stability = _qt.QCheckBox()
        self._stability.stateChanged.connect(lambda _: self._on_inference_option_changed())
        _qt.add_form_row(
            advanced_form,
            "Stability field",
            self._stability,
            f"Aligned forward/reverse mean. Needs at least {STABILITY_MINIMUM_FRAMES} frames "
            "and implies the reverse field.",
        )
        self._tile_size = _qt.QSpinBox()
        self._tile_size.setRange(16, 4096)
        self._tile_size.setSingleStep(16)
        self._tile_size.setValue(256)
        self._tile_size.valueChanged.connect(lambda _: self._on_inference_option_changed())
        _qt.add_form_row(
            advanced_form,
            "Tile size (px)",
            self._tile_size,
            "Square tile edge used to cover each frame; 256 is the recorded legacy geometry.",
        )
        self._overlap = _qt.QSpinBox()
        self._overlap.setRange(1, 4095)
        self._overlap.setValue(100)
        self._overlap.valueChanged.connect(lambda _: self._on_inference_option_changed())
        _qt.add_form_row(
            advanced_form,
            "Tile overlap (px)",
            self._overlap,
            "Overlap blended between neighbouring tiles; must be smaller than the tile size.",
        )
        self._tile_batch = _qt.QSpinBox()
        self._tile_batch.setRange(1, 256)
        self._tile_batch.setValue(1)
        self._tile_batch.valueChanged.connect(lambda _: self._on_inference_option_changed())
        _qt.add_form_row(
            advanced_form,
            "Tile batch size",
            self._tile_batch,
            "Tiles evaluated per model call. Raising it trades memory for speed and changes "
            "results only within float32 accumulation tolerance.",
        )
        self._first_frame = _qt.QSpinBox()
        self._first_frame.setRange(0, 10_000_000)
        self._first_frame.setValue(0)
        self._first_frame.valueChanged.connect(lambda _: self._refresh_range())
        _qt.add_form_row(
            advanced_form,
            "First frame index",
            self._first_frame,
            "Absolute index assigned to the first input frame; it changes exported source-frame "
            "and birth-frame values, not local display coordinates.",
        )
        self._interval = _qt.QDoubleSpinBox()
        self._interval.setRange(0.0, 100000.0)
        self._interval.setDecimals(3)
        self._interval.setValue(0.0)
        _qt.add_form_row(
            advanced_form,
            "Frame interval (s)",
            self._interval,
            "Seconds between frames for physical-time metadata; zero records the interval as unknown.",
        )
        self._pixel_row = _qt.QDoubleSpinBox()
        self._pixel_row.setRange(0.0, 1000.0)
        self._pixel_row.setDecimals(4)
        _qt.add_form_row(
            advanced_form,
            "Pixel size row (µm)",
            self._pixel_row,
            "Physical row-axis pixel size in micrometres; zero leaves spatial calibration unknown.",
        )
        self._pixel_column = _qt.QDoubleSpinBox()
        self._pixel_column.setRange(0.0, 1000.0)
        self._pixel_column.setDecimals(4)
        _qt.add_form_row(
            advanced_form,
            "Pixel size column (µm)",
            self._pixel_column,
            "Physical column-axis pixel size in micrometres; zero leaves spatial calibration unknown.",
        )

        self._auto_save = _qt.QCheckBox("Save runs automatically")
        self._auto_save.setToolTip(
            "Publish each successful result to the dedicated folder named after the movie layer."
        )
        self._auto_save.setChecked(True)
        self._output_label = _qt.note_label("Automatic output: waiting for a movie.")
        self._output_label.setToolTip(
            "The movie-derived parent folder where successful automatic runs are published."
        )

        advanced_layout = _qt.QVBoxLayout()
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        advanced_layout.setSpacing(5)
        advanced_layout.addLayout(model_row)
        advanced_layout.addWidget(self._training_relation)
        advanced_layout.addLayout(advanced_form)
        advanced_layout.addWidget(self._auto_save)
        advanced_layout.addWidget(self._output_label)
        self._change_output = _qt.change_results_button()
        self._change_output.clicked.connect(self._on_change_output)
        advanced_layout.addWidget(self._change_output)
        advanced_layout.addWidget(self._device.diagnostics_button)
        self._advanced = _qt.CollapsibleSection(
            "Advanced configuration",
            "Model choice, inference device, optional fields and tiling, "
            "frame metadata and calibration, and automatic saving.",
        )
        self._advanced.set_content_layout(advanced_layout)
        layout.addWidget(self._advanced)

        # Display and export, offered only once a result exists. AGE has no
        # post-hoc numeric recompute: no logits are retained and the scalar
        # head's conversion is fixed, so nothing here changes the prediction.
        self._postprocessing = _qt.QWidget()
        postprocessing_layout = _qt.QVBoxLayout()
        postprocessing_layout.setContentsMargins(0, 4, 0, 0)
        postprocessing_layout.setSpacing(4)
        self._hide_invalid = _qt.QCheckBox(
            "Show numeric ages only on valid membrane pixels (NaN elsewhere)"
        )
        self._hide_invalid.setToolTip(
            "Applies to the hidden numeric 'AGE age map' layer only, never to the AGE on membrane "
            "picture, and never to the prediction: AGE has no post-hoc recompute, so a different "
            "prediction needs a new run. Age is exactly 0 wherever validity is false, so zero is "
            "ambiguous; NaN outside the valid membrane pixels stops background reading as newborn "
            "structure. Unchecked shows the raw AGE values everywhere."
        )
        self._hide_invalid.setChecked(True)
        self._hide_invalid.stateChanged.connect(lambda _: self._on_display_changed())
        self._export_overlay = _qt.QPushButton("Export overlay for the current plane...")
        self._export_overlay.setToolTip(
            "Write the AGE on membrane picture of the plane currently shown in the viewer as an "
            "RGB TIFF, identical to the layer and to a supplementary-movie frame. Refused when the "
            "membrane mask is unavailable."
        )
        self._export_overlay.clicked.connect(self._on_export_overlay)
        postprocessing_layout.addWidget(self._hide_invalid)
        postprocessing_layout.addWidget(self._export_overlay)
        self._postprocessing.setLayout(postprocessing_layout)
        self._postprocessing.hide()
        layout.addWidget(self._postprocessing)

        self._save = _qt.QPushButton("Save output copy...")
        self._save.setToolTip(
            "Choose a parent directory and publish another complete copy of the visible result."
        )
        self._save.setEnabled(False)
        self._save.hide()
        self._save.clicked.connect(self._on_save)
        layout.addWidget(self._save)

        for control in (
            self._axis_assertion,
            self._pick_checkpoint,
            self._use_default_model,
            self._auto_save,
            self._hide_invalid,
            self._export_overlay,
            self._save,
        ):
            _qt.allow_horizontal_shrink(control)

        self._errors = _qt.ErrorPanel()
        layout.addWidget(self._errors)
        layout.addWidget(self._device.retry_button)
        # The run's summary, then where it was saved: the last lines of the dock,
        # as in TOT (owner requests, 2026-10-30).
        self._summary = _qt.summary_label()
        layout.addWidget(self._summary)
        self._saved_note = _qt.saved_note_label()
        # Above the saved line, which stays the dock's last line.
        self._open_results = _qt.OpenResultsButton(self._saved_note)
        layout.addWidget(self._open_results)
        layout.addWidget(self._saved_note)
        layout.addStretch(1)
        self.setLayout(layout)
        # Compute the gate before anything is loaded. RunControls starts with an
        # empty blocked reason, so without this a freshly constructed widget
        # offers an enabled Run button with no movie and no model behind it.
        self._refresh_gate()

    def _set_relation(self, report: Optional[Any]) -> None:
        """One report, two places: the alert above Run, the box under Advanced."""
        self._training_relation.set_report(report)
        self._relation_alert.set_report(report)

    def _set_model_actions_enabled(self, enabled: bool) -> None:
        """Both model actions wait while any model load is in flight."""
        self._pick_checkpoint.setEnabled(bool(enabled))
        self._use_default_model.setEnabled(bool(enabled))

    def _on_models_installed(self) -> None:
        """Some dock's Get models dialog installed models: load the default here if none is loaded."""
        if self._checkpoint_worker is None and self._predictor is None:
            self._on_use_default_model()

    def _on_use_default_model(self) -> None:
        """Return to the canonical artifact after an alternative checkpoint."""
        self._errors.clear()
        self._start_artifact_load()

    # ------------------------------------------------------------ examples

    def _populate_clip_selector(self) -> None:
        """List the real AGE movies through the shared picker builder.

        ``current`` keeps the operator's movie selected. This method runs again
        whenever a checkpoint finishes loading, to relabel entries against the new
        splits; without it the combo snapped back to the demo acquisition while the
        loaded movie stayed put, so the picker named a movie that was not in the
        viewer.
        """
        self._clips = list_age_example_clips(self._splits)
        _qt.populate_clip_selector(
            self._clip_selector,
            self._clips,
            AGE_TEMPORAL_HISTORY,
            current=self._input_path,
            default_directory=AGE_EXAMPLE_MOVIE_DIRECTORY.split("/")[-1],
        )

    def _load_default_example(self) -> None:
        example = resolve_age_example()
        self._populate_clip_selector()
        if not example.available:
            # No example data is the normal state of a fresh install, not an error.
            self._controls.set_status("Choose a movie with Browse...")
            self._controls._status.setToolTip(f"No example movie is installed: {example.reason}")
            self._refresh_gate()
            return
        try:
            self._set_input(Path(example.path), time_axis_known=True)
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)

    def _on_clip_selected(self, index: int) -> None:
        """Load the chosen movie, reloading even if it is the one already open."""
        if index < 0 or index >= len(self._clips):
            return
        chosen = self._clips[index].path
        self._errors.clear()
        try:
            self._set_input(Path(chosen), time_axis_known=True)
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)

    def _load_default_checkpoint(self) -> None:
        # The model loads on the device, so it waits for the check of the card
        # (a few seconds, once per napari session, off the interface thread).
        self._device.when_known(self._start_artifact_load)
        self._refresh_gate()

    # --------------------------------------------------------------- input

    def _set_input(self, path: Path, *, time_axis_known: bool = False) -> None:
        channels = load_movie_channels(path)
        array = channels.membrane
        self._detected_axes = channels.membrane_axes
        movie_name = movie_name_for_path(path)
        verdict = validate_age_input(array.shape, self._detected_axes)
        planes = age_output_planes(verdict.frame_count if verdict.accepted else array.shape[0])
        # The movie's name is already the selected picker entry, so the line
        # states only what the picker cannot: shape, axes, planes and channels.
        # The file itself is in the tooltip (owner request, 2026-10-30).
        self._input_label.setText(
            f"shape {tuple(int(v) for v in array.shape)}, "
            f"axes {self._detected_axes}"
            + (f", {planes} age planes" if verdict.accepted else "")
            + f"; {channels.summary}"
        )
        self._input_label.setToolTip(str(path))
        if not verdict.accepted:
            # Follow BUD, not SEG: refuse and tear the state down rather than
            # holding an array the pipeline can never consume.
            self._clear_input_layers()
            self._frames = None
            self._input_path = None
            self._movie_layer_name = None
            self._sequence_identifier = None
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._run_id += 1
            self._clear_result_layers()
            self._invalidate_result()
            self._refresh_training_relation()
            self._update_output_label()
            self._errors.show_message(verdict.reason)
            self._refresh_range()
            return
        self._clear_result_layers()
        self._clear_input_layers()
        self._frames = array
        self._input_path = path
        self._movie_layer_name = movie_name
        self._sequence_identifier = movie_name
        self._run_id += 1
        # Recompute the default from the movie just assigned above, discarding a
        # custom range typed for the previous movie.
        self._reset_frame_range(verdict)
        self._axis_assertion.setVisible(verdict.requires_axis_assertion)
        self._axis_assertion.setChecked(time_axis_known or not verdict.requires_axis_assertion)
        self._input_layer_names = set(
            add_movie_channel_layers(
                self._add_image_layer,
                movie_name,
                channels,
                percentile_contrast_limits,
            )
        )
        self._invalidate_result()
        self._refresh_training_relation()
        self._update_output_label()
        self._refresh_range()

    def _on_pick_movie(self) -> None:
        chosen = _qt.pick_file(self, "Choose a movie TIFF", "TIFF (*.tif *.tiff)")
        if not chosen:
            return
        self._errors.clear()
        try:
            self._set_input(Path(chosen))
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)

    # ------------------------------------------------------------- range

    def _reset_frame_range(self, verdict: Optional[Any] = None) -> None:
        """Put the field back to this movie's default, sized to this movie.

        Signals are blocked so the intermediate text cannot drive a refresh
        against half-updated state; every caller ends with ``_refresh_range()``.
        """
        frames = verdict.frame_count if verdict is not None and verdict.accepted else 0
        self._range.blockSignals(True)
        self._range.setText(
            default_frame_range_text(frames, AGE_TEMPORAL_HISTORY, window=AGE_DEFAULT_FRAME_WINDOW)
        )
        self._range.blockSignals(False)

    def _frame_range(self) -> FrameRange:
        """Resolve the typed range against the loaded stack.

        The floor is the whole temporal window: a range shorter than 64 frames
        produces no plane at all, so it is refused here rather than in the
        library.
        """
        frames = 0 if self._frames is None else int(self._frames.shape[0])
        return parse_frame_range(
            self._range.text(), frames, AGE_TEMPORAL_HISTORY, "AGE"
        )

    def _selected_frame_count(self) -> int:
        selected = self._frame_range()
        if selected.accepted:
            return selected.count
        return 0 if self._frames is None else int(self._frames.shape[0])

    def _refresh_range(self) -> None:
        """Size the memory envelope to the range, then gate.

        The memory preflight measures the *selected* frames. That matters more
        here than for SEG or BUD: AGE holds 14 bytes per output pixel, so a range
        is the mechanism that makes a long movie runnable at all on a machine
        where the whole thing would be refused.

        ``_range_label`` appears only when the range is refused, with the reason;
        an accepted range is not restated under the selector (owner request,
        2026-10-30).
        """
        selected = self._frame_range()
        self._refresh_stability_availability()
        if self._frames is None:
            self._range_label.clear()
            self._range_label.hide()
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._refresh_gate()
            return
        if not selected.accepted:
            self._range_label.setText(f"<b>Frame range:</b> {selected.reason}")
            self._range_label.show()
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._refresh_gate()
            return
        verdict = validate_age_input(self._frames.shape, self._detected_axes)
        self._range_label.clear()
        self._range_label.hide()
        self._memory = (
            memory_preflight("age", selected.count, verdict.frame_shape)
            if verdict.accepted else None
        )
        self._memory_notice.set_estimate(self._memory)
        self._refresh_gate()

    def _on_range_changed(self) -> None:
        self._refresh_range()
        if self._result is not None and self._result_range is not None:
            if self._frame_range().to_dict() != self._result_range.to_dict():
                self._controls.set_status(
                    "Frame range changed — rerun to apply. The visible result still describes "
                    f"frames {self._result_range.start}–{self._result_range.stop}."
                )

    def _refresh_stability_availability(self) -> None:
        """Disable stability below its real domain instead of letting it be empty.

        Measured against the *selected* frames: a 200-frame movie run over a
        100-frame range has no stability domain, and offering the control would
        promise an empty field.
        """
        if self._runtime_locked:
            # The promoted historical runtime is forward-only; its lock owns this control.
            self._stability.setChecked(False)
            self._stability.setEnabled(False)
            return
        frames = self._selected_frame_count()
        possible = frames >= STABILITY_MINIMUM_FRAMES
        self._stability.setEnabled(possible)
        if not possible:
            self._stability.setChecked(False)
            self._stability.setToolTip(
                f"Needs at least {STABILITY_MINIMUM_FRAMES} frames; this movie has {frames}."
            )
        else:
            self._stability.setToolTip(
                f"Aligned forward/reverse mean over {max(frames - 2 * (AGE_TEMPORAL_HISTORY - 1), 0)} "
                "planes. Implies the reverse field."
            )

    def _refresh_training_relation(self) -> None:
        """Answer "did this model see this movie?" only once both are known.

        A movie chosen outside the catalog is ``UNKNOWN`` rather than ``OUTSIDE``:
        AGE's disjointness argument rests on the movie belonging to the known real
        corpus, and it does not carry over to an arbitrary file.
        """
        if self._input_path is None or self._checkpoint_path is None:
            self._set_relation(None)
            return
        matched = next(
            (clip for clip in self._clips if Path(clip.path) == self._input_path), None
        )
        if matched is None:
            self._set_relation(training_relation_report(
                TrainingRelation.UNKNOWN,
                "This movie is not one of the catalog acquisitions, so AGE's "
                "synthetic-corpus disjointness argument does not cover it.",
            ))
            return
        self._set_relation(
            training_relation_for("age", matched, self._splits, metric=self._metric)
        )

    def _on_change_output(self) -> None:
        if _qt.change_results_folder(self, self._errors):
            self._update_output_label()

    def _update_output_label(self) -> None:
        if self._input_path is None:
            self._output_label.setText("Automatic output: waiting for a movie.")
            return
        try:
            movie_name = self._movie_layer_name or movie_name_for_path(self._input_path)
            root = default_output_root("age", movie_name)
        except Exception as exc:
            self._output_label.setText(f"Automatic output unavailable: {exc}")
            return
        self._output_label.setText(f"Automatic output for movie {movie_name!r}: {root}")

    # ---------------------------------------------------------- checkpoint

    def _on_pick_checkpoint(self) -> None:
        chosen = _qt.pick_file(self, "Choose a Branch.Age checkpoint", "Checkpoint (*.pth)")
        if not chosen:
            return
        self._errors.clear()
        target = Path(chosen).expanduser().resolve()
        trust = classify_checkpoint_trust(target, configured_model_roots())
        if not trust.trusted and not _qt.confirm_trust(self, trust.message):
            self._controls.set_status("Checkpoint not loaded: trust was declined.")
            return
        # Decision 1, second half: an operator-picked checkpoint is not a known,
        # hashed artifact, so its provisional status needs explicit consent. The
        # automatic default is consented by its pinned hash; this is not.
        consented = _qt.confirm(
            self,
            "Provisional AGE model",
            "AGE checkpoints record whether they are provisional. A provisional model is "
            "experimental: it is not promoted, its target base may be unresolved, and its "
            "results are not comparable to published values.\n\n"
            "Load it anyway?",
        )
        if not consented:
            self._controls.set_status("Checkpoint not loaded: provisional use was declined.")
            return
        self._start_checkpoint_load(
            DefaultCheckpoint(True, "age", target, source="operator selected"),
            trust,
            automatic=False,
            allow_provisional=True,
        )

    def _start_artifact_load(self) -> None:
        if self._checkpoint_worker is not None:
            self._controls.set_status("A model is already loading.")
            return
        self._get_models.hide()
        self._checkpoint_load_id += 1
        load_id = self._checkpoint_load_id
        self._run_id += 1
        self._predictor = None
        self._checkpoint_path = None
        self._checkpoint_payload = {}
        self._checkpoint_config = None
        self._splits = None
        self._metric = None
        self._clear_result_layers()
        self._invalidate_result()
        self._set_model_actions_enabled(False)
        self._checkpoint_label.setText(
            f"<b>Model:</b> loading verified cache alias {AGE_DEFAULT_ALIAS}..."
        )
        self._checkpoint_label.setToolTip(
            f"To install a missing model, {MODEL_INSTALL_INSTRUCTION}."
        )
        self._loaded_device = self._device.load_device()
        self._reload_model = self._start_artifact_load
        worker = as_thread_worker(load_age_artifact_for_plugin)(
            artifact=AGE_DEFAULT_ALIAS,
            device=self._loaded_device,
        )
        self._checkpoint_worker = worker
        worker.returned.connect(
            lambda payload, current=load_id: self._on_checkpoint_loaded(
                payload, current, True
            )
        )
        worker.errored.connect(
            lambda exc, current=load_id: self._on_artifact_load_error(exc, current)
        )
        worker.finished.connect(
            lambda current=load_id: self._on_checkpoint_load_finished(
                current, True, f"verified cache alias {AGE_DEFAULT_ALIAS}"
            )
        )
        self._refresh_gate()
        worker.start()

    def _start_checkpoint_load(
        self,
        default: DefaultCheckpoint,
        trust: TrustDecision,
        *,
        automatic: bool,
        allow_provisional: bool,
    ) -> None:
        if default.path is None:
            return
        if self._checkpoint_worker is not None:
            self._controls.set_status("A checkpoint is already loading.")
            return
        self._checkpoint_load_id += 1
        load_id = self._checkpoint_load_id
        self._run_id += 1
        self._predictor = None
        self._checkpoint_path = None
        self._checkpoint_payload = {}
        self._checkpoint_config = None
        self._splits = None
        self._metric = None
        self._clear_result_layers()
        self._invalidate_result()
        self._set_model_actions_enabled(False)
        choice = "Recommended demo model" if automatic else "Alternative model"
        self._checkpoint_label.setText(f"<b>{choice}:</b> loading {default.path.name}...")
        self._checkpoint_label.setToolTip(str(default.path))
        self._loaded_device = self._device.load_device()
        self._reload_model = lambda: self._start_checkpoint_load(
            default, trust, automatic=automatic, allow_provisional=allow_provisional
        )
        worker = as_thread_worker(load_age_checkpoint_for_plugin)(
            path=default.path,
            device=self._loaded_device,
            expected_sha256=default.expected_sha256,
            allow_provisional=allow_provisional,
        )
        self._checkpoint_worker = worker
        worker.returned.connect(
            lambda payload, current=load_id: self._on_checkpoint_loaded(
                payload, current, automatic
            )
        )
        worker.errored.connect(
            lambda exc, current=load_id: self._on_checkpoint_load_error(exc, current)
        )
        worker.finished.connect(
            lambda current=load_id: self._on_checkpoint_load_finished(
                current, automatic, default.source
            )
        )
        self._refresh_gate()
        worker.start()

    def _on_checkpoint_loaded(
        self,
        payload: AgeCheckpointLoad,
        load_id: int,
        automatic: bool,
    ) -> None:
        if load_id != self._checkpoint_load_id:
            return
        from branch.age.config import HISTORICAL_RUNTIME_PROFILE

        self._predictor = payload.predictor
        self._checkpoint_path = payload.path
        self._checkpoint_payload = dict(payload.payload)
        self._checkpoint_config = payload.config
        if payload.payload.get("promoted"):
            self._splits = None
            self._metric = None
        else:
            # Legacy checkpoints embed only a hash of their split manifest, so
            # the groups are located by campaign layout and verified against it.
            self._splits = read_age_campaign_splits(
                payload.path, payload.payload.get("split_manifest_sha256")
            )
            self._metric = read_age_metric(payload.path, payload.payload)
        self._tile_size.setValue(int(payload.config.tiling.tile_size))
        self._overlap.setValue(int(payload.config.tiling.overlap))
        self._tile_batch.setValue(int(payload.config.tiling.batch_size))
        if payload.payload.get("promoted"):
            valid = payload.payload.get("historical_reference_valid_case_count", "unknown")
            expected = payload.payload.get(
                "historical_reference_expected_case_count", "unknown"
            )
            artifact = payload.payload.get("artifact_id", payload.path.name)
            if payload.payload.get("default_runtime_profile") == HISTORICAL_RUNTIME_PROFILE:
                # The class-R / not-bitwise clause and the provenance pointer
                # left this line on the owner's request (2026-10-30).
                text = (
                    f"<b>Model:</b> {artifact} (canonical; promoted historical runtime "
                    f"{HISTORICAL_RUNTIME_PROFILE}; forward age only; references "
                    f"{valid}/{expected})"
                )
            else:
                text = (
                    f"<b>Model:</b> {artifact} (canonical; safe stabilized runtime; not "
                    f"historical numerical parity; references {valid}/{expected})"
                )
        else:
            choice = "Recommended demo model" if automatic else "Alternative model"
            metric = payload.payload.get("metrics") or {}
            metric_text = ""
            if isinstance(metric, dict) and metric.get("age_category_mae") is not None:
                metric_text = f", age_category_mae {float(metric['age_category_mae']):.3f}"
            text = (
                f"<b>{choice}:</b> {payload.path.parent.parent.name}/{payload.path.name}"
                f"{metric_text} (provisional, selected on artificial data)"
            )
        self._checkpoint_label.setText(text)
        self._checkpoint_label.setToolTip(str(payload.path))
        self._populate_clip_selector()
        self._refresh_training_relation()
        self._run_id += 1
        self._clear_result_layers()
        self._invalidate_result()
        self._apply_runtime_lock()

    def _apply_runtime_lock(self) -> None:
        """Lock the controls the promoted historical runtime does not take (owner answer OQ2 (a)).

        Decided from the load payload alone (``default_runtime_profile``; absent means
        the safe runtime): while the loaded model's default runtime is
        ``historical_train_bn_b1_v1``, the stability and reverse boxes are cleared and
        disabled and the tiling spin boxes hold the runtime's locked 256/100/1, disabled,
        each with a tooltip naming the runtime. Any other model gets the controls back.
        """
        from branch.age.config import HISTORICAL_RUNTIME_PROFILE

        controls = (self._reverse, self._stability, self._tile_size, self._overlap, self._tile_batch)
        locked = self._checkpoint_payload.get("default_runtime_profile") == HISTORICAL_RUNTIME_PROFILE
        if locked:
            if not self._runtime_locked:
                self._unlocked_tooltips = {control: control.toolTip() for control in controls}
            self._runtime_locked = True
            self._stability.setChecked(False)
            self._reverse.setChecked(False)
            self._tile_size.setValue(256)
            self._overlap.setValue(100)
            self._tile_batch.setValue(1)
            tooltip = (
                f"Fixed by the promoted historical runtime {HISTORICAL_RUNTIME_PROFILE} "
                "(forward age only)"
            )
            for control in controls:
                control.setEnabled(False)
                control.setToolTip(tooltip)
        elif self._runtime_locked:
            self._runtime_locked = False
            for control in controls:
                control.setEnabled(True)
                control.setToolTip(self._unlocked_tooltips.get(control, control.toolTip()))
            self._unlocked_tooltips = {}
            self._refresh_stability_availability()
        self._refresh_gate()

    def _on_checkpoint_load_error(self, exc: BaseException, load_id: int) -> None:
        if load_id != self._checkpoint_load_id:
            return
        self._predictor = None
        self._checkpoint_path = None
        self._checkpoint_payload = {}
        self._checkpoint_config = None
        self._splits = None
        self._metric = None
        self._errors.show_exception(exc)

    def _on_artifact_load_error(self, exc: BaseException, load_id: int) -> None:
        self._on_checkpoint_load_error(exc, load_id)
        if load_id != self._checkpoint_load_id:
            return
        self._checkpoint_label.setText(
            f"<b>Model unavailable:</b> {AGE_DEFAULT_ALIAS} is not installed. To install it, "
            f"{MODEL_INSTALL_INSTRUCTION_HTML}."
        )
        self._get_models.show()
        self._checkpoint_label.setToolTip(MODEL_INSTALL_INSTRUCTION)
        self._errors.show_message(f"{exc}\n\n{MODEL_INSTALL_STEPS}")
        self._controls.set_status(
            f"AGE model unavailable. To install it, {MODEL_INSTALL_INSTRUCTION}."
        )

    def _on_checkpoint_load_finished(
        self,
        load_id: int,
        automatic: bool,
        source: str,
    ) -> None:
        if load_id != self._checkpoint_load_id:
            return
        self._checkpoint_worker = None
        self._set_model_actions_enabled(True)
        self._refresh_gate()
        if self._predictor is not None:
            # The model line already names the canonical model, so the status
            # does not repeat it (owner request, 2026-10-30).
            self._controls.set_status(
                "Ready for inference."
                if automatic
                else f"Model loaded: {source}. Ready for inference."
            )
        run_now, self._run_after_load = self._run_after_load, False
        if run_now and self._predictor is not None:
            self._on_run()  # the CPU retry that waited for this reload

    # ---------------------------------------------------------------- gate

    def _refresh_device_lock(self) -> None:
        """The device is read once per run and per load, so it cannot change under either."""
        self._device.setEnabled(self._worker is None and self._checkpoint_worker is None)

    def _on_device_resolved(self) -> None:
        """Another device was chosen, or the check of the card ended: the model follows the device."""
        self._refresh_gate()
        choice = self._device.choice_if_known()
        if choice is None or choice.device is None:
            return
        if (
            self._predictor is not None
            and self._loaded_device is not None
            and choice.device != self._loaded_device
            and self._checkpoint_worker is None
            and self._worker is None
            and self._reload_model is not None
        ):
            self._reload_model()

    def _on_cpu_retry(self) -> None:
        """The device is now the CPU and the model reloads there: run once it is loaded."""
        if self._checkpoint_worker is not None:
            self._run_after_load = True
        else:
            self._on_run()

    def _refresh_gate(self) -> None:
        self._refresh_device_lock()
        reason = ""
        if self._worker is not None:
            # One loaded model must never run two inferences at once (owner decision D58).
            reason = "AGE inference is running."
        elif self._frames is None:
            reason = (
                f"Load a grayscale TYX movie with at least {AGE_TEMPORAL_HISTORY} frames."
            )
        else:
            verdict = validate_age_input(self._frames.shape, self._detected_axes)
            if not verdict.accepted:
                reason = verdict.reason
            elif verdict.requires_axis_assertion and not self._axis_assertion.isChecked():
                reason = "Confirm that the third axis is time before running."
            elif not self._frame_range().accepted:
                reason = self._frame_range().reason
            elif self._device.blocked_reason():
                reason = self._device.blocked_reason()
            elif self._checkpoint_worker is not None:
                reason = "Loading the AGE checkpoint in the background..."
            elif self._predictor is None:
                reason = (
                    f"Canonical AGE model {AGE_DEFAULT_ALIAS} is not installed; "
                    f"{MODEL_INSTALL_INSTRUCTION}, or choose a trusted provisional checkpoint "
                    "explicitly."
                )
            elif self._overlap.value() >= self._tile_size.value():
                reason = "Tile overlap must be smaller than the tile size."
            elif self._tile_size.value() % (2 ** self._predictor.config.model.depth):
                stride = 2 ** self._predictor.config.model.depth
                reason = f"Tile size must be divisible by the model stride {stride}."
            elif self._memory is not None and self._memory.verdict is MemoryVerdict.REFUSE:
                reason = self._memory.message
        self._controls.set_blocked(reason)

    # ------------------------------------------------------------ metadata

    def _build_metadata(self, selected: Optional[FrameRange] = None) -> Any:
        """Describe the frames that will actually be processed.

        ``frame_indices`` is what keeps a partial run's output aligned to the
        source movie: ``source_frame_indices`` is derived from it as
        ``frame_indices[63:]``, so offsetting the first index by the selected
        start is what makes every reported source frame and birth frame absolute
        rather than renumbered from zero.
        """
        start = 0 if selected is None else int(selected.start)
        count = int(self._frames.shape[0]) if selected is None else int(selected.count)
        interval = float(self._interval.value()) or None
        pixel = None
        if self._pixel_row.value() > 0 and self._pixel_column.value() > 0:
            pixel = (float(self._pixel_row.value()), float(self._pixel_column.value()))
        return age_sequence_metadata(
            sequence_id=(
                self._sequence_identifier
                or self._movie_layer_name
                or movie_name_for_path(self._input_path)
            ),
            first_frame=int(self._first_frame.value()) + start,
            count=count,
            storage_axes=self._detected_axes or "TYX",
            source_path=self._input_path,
            input_sha256=sha256_file(self._input_path),
            frame_interval_s=interval,
            pixel_size_um=pixel,
            axis_assertion=AxisAssertion(
                bool(self._axis_assertion.isChecked()), self._detected_axes, count
            ),
        )

    def _operating_config(self) -> Any:
        """Derive the run config from the checkpoint's own, changing only what is safe.

        ``estimate_age_movie`` refuses a config whose model signature or
        preprocessing differs from the checkpoint's, so only ``inference`` and
        ``tiling`` may be touched here.
        """
        from branch.age.config import AgeConfig

        payload = self._checkpoint_config.to_dict()
        stability = bool(self._stability.isChecked()) and self._stability.isEnabled()
        payload["inference"]["include_reverse"] = bool(self._reverse.isChecked()) or stability
        payload["inference"]["include_stability"] = stability
        payload["tiling"]["tile_size"] = int(self._tile_size.value())
        payload["tiling"]["overlap"] = int(self._overlap.value())
        payload["tiling"]["batch_size"] = int(self._tile_batch.value())
        return AgeConfig.from_dict(payload)

    def _settings_signature(self) -> Tuple[Any, ...]:
        return (
            bool(self._reverse.isChecked()),
            bool(self._stability.isChecked()) and self._stability.isEnabled(),
            int(self._tile_size.value()),
            int(self._overlap.value()),
            int(self._tile_batch.value()),
        )

    def _set_result_actions_visible(self, visible: bool) -> None:
        self._postprocessing.setVisible(bool(visible))
        self._save.setVisible(bool(visible))

    def _invalidate_result(self) -> None:
        self._result = None
        self._display = None
        self._display_error = None
        self._result_range = None
        self._result_settings = None
        self._save.setEnabled(False)
        self._set_result_actions_visible(False)
        _qt.set_line(self._summary, None)
        _qt.set_line(self._saved_note, None)

    def _on_inference_option_changed(self) -> None:
        """Inference options need a rerun; they cannot be applied to a finished result."""
        if self._stability.isChecked() and not self._reverse.isChecked():
            self._reverse.setChecked(True)
        self._refresh_gate()
        if self._result is not None and self._settings_signature() != self._result_settings:
            self._controls.set_status(
                "AGE settings changed — rerun to apply. The visible result and any save still "
                "describe the settings that produced it."
            )

    # ----------------------------------------------------------------- run

    def _on_run(self) -> None:
        if self._worker is not None:
            return  # one loaded model never runs two inferences at once (D58)
        if self._frames is None or self._predictor is None:
            return
        selected = self._frame_range()
        if not selected.accepted:
            self._errors.show_message(selected.reason)
            return
        if self._memory is not None and self._memory.verdict is MemoryVerdict.WARN:
            if not _qt.confirm(self, "Large run", self._memory.message):
                return
        self._errors.clear()
        self._device.withdraw_cpu_retry()
        choice = self._device.choice()
        if choice.device is None:
            self._errors.show_message(choice.reason)
            return
        try:
            metadata = self._build_metadata(selected)
            config = self._operating_config()
        except (ValueError, OSError) as exc:
            self._errors.show_exception(exc)
            return
        automatic_output: Optional[Path] = None
        if self._auto_save.isChecked() and self._input_path is not None:
            try:
                automatic_output = default_output_dir(
                    "age",
                    self._movie_layer_name or movie_name_for_path(self._input_path),
                )
            except Exception as exc:
                self._errors.show_exception(exc)
                return
        self._token = CancellationToken()
        self._run_id += 1
        self._pending_range = selected
        self._automatic_output = (
            (self._run_id, automatic_output) if automatic_output is not None else None
        )
        _qt.set_line(self._summary, None)  # the previous run's summary and save line
        _qt.set_line(self._saved_note, None)
        self._controls.set_running(True)
        # The model computes where it was loaded; that is the device of this run.
        self._pending_device = self._loaded_device or choice.device
        self._device.setEnabled(False)
        # Only the selected frames reach the pipeline, so the window count, the
        # tile-batch total the progress bar shows, and the result arrays all size
        # themselves to the range. No AGE code changes: every window is still a
        # contiguous 64-frame block of the original movie, and normalization is
        # window-local (``legacy_window_max`` reduces over the window alone), so a
        # plane computed inside a range is bit-identical to the same source
        # frame's plane in a whole-movie run -- verified against the pinned
        # provisional checkpoint. The membrane display (D60-D67) runs in the same
        # worker after AGE: seg-default on every AGE source frame of the slice,
        # with the grey contrast taken over every frame of the loaded movie, on
        # the AGE model's device; Run stays disabled until the worker ends (D58).
        worker = as_thread_worker(age_display_inference_steps)(
            frames=self._frames[selected.as_slice()],
            predictor=self._predictor,
            metadata=metadata,
            config=config,
            run_id=self._run_id,
            token=self._token,
            contrast_frames=self._frames,
            seg_load=self._seg_load,
            seg_loader=self._seg_loader,
            seg_device=str(getattr(self._predictor, "device", self._pending_device)),
        )
        self._worker = worker
        worker.yielded.connect(self._on_progress)
        worker.returned.connect(self._on_returned)
        worker.errored.connect(self._on_errored)
        worker.aborted.connect(self._on_aborted)
        worker.finished.connect(self._on_finished)
        worker.start()

    def _on_cancel(self) -> None:
        self._token.cancel()
        if self._worker is not None:
            self._worker.quit()

    def _on_progress(self, record: ProgressRecord) -> None:
        self._controls.set_progress(record.completed, record.total, record.message)

    def _on_returned(self, payload: AgeRunResult) -> None:
        if payload.run_id != self._run_id:
            return  # stale worker
        self._result = payload.result
        self._result_range = self._pending_range
        self._result_settings = self._settings_signature()
        self._display = payload.display
        self._display_error = payload.display_error
        if payload.seg_load is not None:
            self._seg_load = payload.seg_load
        self._show_result(payload.result, payload.display)
        self._set_result_actions_visible(True)
        self._save.setEnabled(False)
        if payload.display_error:
            # Owner's answer OQ3 (a): the AGE result is kept and saved as before.
            self._errors.show_message(
                f"Membrane mask unavailable: {payload.display_error}. The AGE result is kept. "
                f"If {SEG_DEFAULT_ALIAS} is not installed, {MODEL_INSTALL_INSTRUCTION}."
            )
        # The summary and the save line are the dock's last two lines, as in TOT.
        _qt.set_line(self._summary, self._result_summary(payload.result, payload.display))
        self._controls.set_status("Ready for inference.")
        if self._automatic_output is not None and self._automatic_output[0] == payload.run_id:
            self._start_save(self._automatic_output[1], payload.run_id, automatic=True)
        else:
            self._save.setEnabled(True)
        if payload.display is None:
            self._controls.set_status(
                "Membrane mask unavailable: no AGE on membrane picture; the AGE result is kept in "
                "the hidden numeric layer (see the error panel)."
            )

    @staticmethod
    def _result_summary(result: Any, display: Optional[Any] = None) -> str:
        """``Done — 34 age planes (frames 63 to 96); mean age 21.4 frames along the membrane.``

        The mean is over the valid pixels of the membrane mask, the pixels the
        AGE on membrane picture colours, as in TOT; without a membrane mask
        there is none (owner request, 2026-10-30: no "% of pixels valid").
        """
        planes = int(result.age_frames.shape[0])
        sources = [int(frame) for frame in result.source_frame_indices]
        if planes == 1:
            summary = f"Done — 1 age plane (frame {sources[0]})"
        else:
            summary = f"Done — {planes} age planes (frames {sources[0]} to {sources[-1]})"
        if display is not None:
            # The masks are those of the AGE source frames, one per age plane.
            mean = membrane_mean_age(
                result.age_frames, result.validity_mask, sources, display.masks, sources
            )
            summary += (
                "; no age on the membrane" if mean is None
                else f"; mean age {mean:.1f} frames along the membrane"
            )
        return summary + "."

    def _on_errored(self, exc: BaseException) -> None:
        from branch.age.inference import AgeInferenceCancelled

        exc = worker_error(exc)
        if isinstance(exc, AgeInferenceCancelled) or self._token.cancelled:
            self._on_aborted()
            return
        self._errors.show_exception(exc)
        self._controls.reset("Failed.")
        if self._pending_device == "cuda":
            self._device.offer_cpu_retry()

    def _on_aborted(self) -> None:
        self._worker = None
        self._controls.reset("Cancelled — nothing was written.")
        self._refresh_gate()

    def _on_finished(self) -> None:
        self._controls.set_running(False)
        self._worker = None
        self._refresh_gate()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # unreferenced blocks only
        except Exception:
            pass

    # -------------------------------------------------------------- layers

    def _clear_input_layers(self) -> None:
        if self._viewer is not None:
            for name in set(self._input_layer_names):
                if name in self._viewer.layers:
                    del self._viewer.layers[name]
        self._input_layer_names.clear()

    def _add_image_layer(self, name: str, array: np.ndarray, **kwargs: Any) -> Any:
        if self._viewer is None:
            return None
        if name in self._viewer.layers:
            del self._viewer.layers[name]
        return self._viewer.add_image(array, name=name, **kwargs)

    def _add_labels_layer(self, name: str, array: np.ndarray, role: str, **kwargs: Any) -> Any:
        if self._viewer is None:
            return None
        if name in self._viewer.layers:
            del self._viewer.layers[name]
        return self._viewer.add_labels(
            array.astype(np.uint8), name=name, opacity=0.75,
            metadata={
                "branch_role": role,
                "source_movie": self._movie_layer_name or "movie",
            },
            **kwargs,
        )

    def _clear_result_layers(self) -> None:
        if self._viewer is not None:
            for name in set(self._owned_result_layer_names):
                if name in self._viewer.layers:
                    del self._viewer.layers[name]
        self._owned_result_layer_names.clear()

    def _result_layer_name(self, result_name: str) -> str:
        movie_name = self._movie_layer_name or "movie"
        return f"{movie_name} — AGE {result_name}"

    @staticmethod
    def _age_colormap() -> str:
        """The colormap of the numeric AGE layers: napari's stock ``viridis`` (D65, D66).

        Passed by name, which keeps this module free of a napari import. The AGE on
        membrane picture uses its own uint8 lookup of the same table
        (``branch.age.visualization.VIRIDIS_RGB_U8``, nearest entry), so the two agree
        to about 1.8/255 per channel, not bitwise.
        """
        return AGE_COLORMAP_NAME

    def _activate_output_mask(self, layer: Any) -> None:
        if self._viewer is None or layer is None:
            return
        layer.visible = True
        try:
            self._viewer.layers.selection.active = layer
        except (AttributeError, RuntimeError):
            pass
        try:
            # The first age plane describes source frame 63, so step there rather
            # than to frame 0 where the age layer does not exist. A partial run
            # starts one window after the range's first frame.
            self._viewer.dims.set_current_step(
                0, self._result_offset() + AGE_TEMPORAL_HISTORY - 1
            )
        except (AttributeError, IndexError, RuntimeError, ValueError):
            pass

    def _result_offset(self) -> int:
        """First selected frame the visible result was computed from."""
        return 0 if self._result_range is None else int(self._result_range.start)

    def _selected_frames(self) -> np.ndarray:
        """The exact frame stack the visible result was computed from."""
        if self._frames is None or self._result_range is None:
            return self._frames
        return self._frames[self._result_range.as_slice()]

    def _current_scale(self) -> Tuple[float, float, float]:
        pixel = None
        if self._pixel_row.value() > 0 and self._pixel_column.value() > 0:
            pixel = (float(self._pixel_row.value()), float(self._pixel_column.value()))
        return layer_scale(pixel, float(self._interval.value()) or None)

    def _display_age(self, result: Any) -> np.ndarray:
        """Numeric age values for display (owner's answer OQ4 (a)).

        Checked (the default): NaN outside the valid membrane pixels when a
        membrane display exists, NaN outside validity otherwise. Age is exactly
        ``0`` outside validity, which renders identically to genuine newborn
        structure, and NaN is the only value that reads as "no answer" in a
        napari image layer. Unchecked: the raw AGE values everywhere. The AGE on
        membrane picture never changes here.
        """
        values = np.asarray(result.age_frames, dtype=np.float32)
        if not self._hide_invalid.isChecked():
            return values
        keep = np.asarray(result.validity_mask, dtype=bool)
        if self._display is not None:
            keep = keep & np.asarray(self._display.masks, dtype=bool)
        masked = values.copy()
        masked[~keep] = np.nan
        return masked

    def _numeric_masking(self) -> str:
        if not self._hide_invalid.isChecked():
            return "none (raw AGE values everywhere)"
        if self._display is not None:
            return "valid membrane pixels"
        return "valid pixels (no membrane mask)"

    def _show_result(self, result: Any, display: Optional[Any] = None) -> None:
        self._display = display
        if self._viewer is None:
            return
        scale = self._current_scale()
        offset = self._result_offset()
        translate = age_translate(scale, offset)
        self._clear_result_layers()
        common = {"scale": scale, "translate": translate}

        first_layer = None
        if display is not None:
            # The visible picture: AGE drawn over the membrane exactly as the
            # supplementary movies draw it (D62, D65-D67).
            composite_name = self._result_layer_name("on membrane")
            first_layer = self._add_image_layer(
                composite_name,
                display.composite,
                rgb=True,
                visible=True,
                opacity=1.0,
                contrast_limits=(0, 255),
                metadata={
                    "branch_role": "age_membrane_composite",
                    "source_movie": self._movie_layer_name or "movie",
                    "display_record": display.record,
                },
                **common,
            )
            self._owned_result_layer_names.add(composite_name)

        age_metadata = {
            "branch_role": "age_map",
            "source_movie": self._movie_layer_name or "movie",
            "units": "frames",
            "age_range": [0, MAX_AGE_FRAMES],
            "terminal_class_is_right_censored": True,
            "masked_to": self._numeric_masking(),
        }
        if display is None:
            age_metadata["membrane_mask"] = (
                f"unavailable: {self._display_error}" if self._display_error
                else "unavailable: no membrane mask was computed for this result"
            )
        age_name = self._result_layer_name("age map")
        age_layer = self._add_image_layer(
            age_name,
            self._display_age(result),
            colormap=self._age_colormap(),
            contrast_limits=(0.0, float(MAX_AGE_FRAMES)),
            visible=False,
            metadata=age_metadata,
            **common,
        )
        self._owned_result_layer_names.add(age_name)
        if first_layer is None:
            first_layer = age_layer

        if display is not None:
            mask_name = self._result_layer_name("membrane mask")
            self._add_labels_layer(
                mask_name, display.masks, "membrane_mask", visible=False, **common
            )
            self._owned_result_layer_names.add(mask_name)

        confidence_name = self._result_layer_name("confidence")
        self._add_image_layer(
            confidence_name, result.confidence_map, colormap="magma",
            contrast_limits=(0.0, 1.0), visible=False,
            metadata={
                "branch_role": "confidence_map",
                "source_movie": self._movie_layer_name or "movie",
            },
            **common,
        )
        self._owned_result_layer_names.add(confidence_name)

        validity_name = self._result_layer_name("validity")
        self._add_labels_layer(
            validity_name, result.validity_mask, "validity_mask", visible=False, **common
        )
        self._owned_result_layer_names.add(validity_name)

        capped_name = self._result_layer_name("capped")
        self._add_labels_layer(
            capped_name, result.capped_mask, "capped_mask", visible=False, **common
        )
        self._owned_result_layer_names.add(capped_name)

        if result.birth_frame_map is not None:
            birth_name = self._result_layer_name("birth frame")
            self._add_image_layer(
                birth_name, np.asarray(result.birth_frame_map, dtype=np.float32),
                colormap="viridis", visible=False,
                metadata={
                    "branch_role": "birth_frame_map",
                    "source_movie": self._movie_layer_name or "movie",
                    "units": "absolute source frame index",
                    "nan_where": "invalid or right-censored",
                },
                **common,
            )
            self._owned_result_layer_names.add(birth_name)

        if result.reverse_survival is not None:
            reverse_name = self._result_layer_name("reverse survival")
            self._add_image_layer(
                reverse_name, np.asarray(result.reverse_survival.values, dtype=np.float32),
                colormap=self._age_colormap(),
                contrast_limits=(0.0, float(MAX_AGE_FRAMES)), visible=False,
                # Reverse survival starts at the first *processed* frame, so it
                # carries the range offset but not the 63-frame window offset.
                scale=scale, translate=plane_translate(scale, offset),
                metadata={
                    "branch_role": "reverse_survival",
                    "source_movie": self._movie_layer_name or "movie",
                    "note": (
                        "survival to the end of the processed range, not age; starts at "
                        "the range's first frame"
                    ),
                },
            )
            self._owned_result_layer_names.add(reverse_name)

        if result.stability is not None:
            stability_name = self._result_layer_name("stability")
            self._add_image_layer(
                stability_name, np.asarray(result.stability.values, dtype=np.float32),
                colormap=self._age_colormap(),
                contrast_limits=(0.0, float(MAX_AGE_FRAMES)), visible=False,
                metadata={
                    "branch_role": "stability",
                    "source_movie": self._movie_layer_name or "movie",
                },
                **common,
            )
            self._owned_result_layer_names.add(stability_name)

        # The viewer steps to the first AGE plane (offset + 63) with the first AGE
        # layer (AM-AD-2). Without a membrane display there is no picture, and the
        # numeric layer stays hidden (owner's answer OQ3 (a)).
        self._activate_output_mask(first_layer)
        if display is None and age_layer is not None:
            age_layer.visible = False

    # ------------------------------------------------------- post-processing

    def _on_display_changed(self) -> None:
        """Redraw the numeric age layer only; the AGE on membrane picture never changes.

        Nothing here re-derives a prediction.
        """
        if self._result is None or self._viewer is None:
            return
        name = self._result_layer_name("age map")
        if name not in self._viewer.layers:
            return
        layer = self._viewer.layers[name]
        layer.data = self._display_age(self._result)
        try:
            layer.metadata["masked_to"] = self._numeric_masking()
        except (AttributeError, TypeError):
            pass
        self._controls.set_status(
            f"Numeric age layer shown on {self._numeric_masking()}; the AGE on membrane picture is unchanged."
            if self._hide_invalid.isChecked()
            else "Numeric ages shown everywhere — 0 outside validity is ambiguous with newborn "
            "structure; the AGE on membrane picture is unchanged."
        )

    def _on_export_overlay(self) -> None:
        """Write the AGE on membrane picture of the visible plane as an RGB TIFF (OQ6 (a))."""
        if self._result is None or self._frames is None:
            return
        self._errors.clear()
        if self._display is None:
            self._errors.show_message(
                "Export refused: the membrane mask is unavailable for this result "
                f"({self._display_error or 'not computed'}), so there is no AGE on membrane picture. "
                f"If {SEG_DEFAULT_ALIAS} is not installed, {MODEL_INSTALL_INSTRUCTION}."
            )
            return
        index = 0
        if self._viewer is not None:
            try:
                # Viewer step is a source-frame index; the overlay wants a plane.
                step = int(self._viewer.dims.current_step[0])
                plane = step - (AGE_TEMPORAL_HISTORY - 1) - self._result_offset()
                index = max(0, min(plane, int(self._result.age_frames.shape[0]) - 1))
            except (AttributeError, IndexError, TypeError, ValueError):
                index = 0
        chosen = _qt.pick_directory(self, "Choose a folder for the AGE on membrane image")
        if not chosen:
            return
        source_frame = int(self._result.source_frame_indices[index])
        target = Path(chosen).expanduser().resolve() / (
            f"{self._movie_layer_name or 'movie'}__age_on_membrane_frame_{source_frame}.tif"
        )
        try:
            import tifffile

            # The plane of the visible "AGE on membrane" layer, bitwise: the same
            # uint8 RGB array the layer shows and a supplementary-movie frame holds.
            tifffile.imwrite(
                str(target), np.ascontiguousarray(self._display.composite[index]), photometric="rgb"
            )
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)
            return
        self._controls.set_status(
            f"AGE on membrane for source frame {source_frame} written to {target}"
        )

    # ---------------------------------------------------------------- save

    def _on_save(self) -> None:
        if self._result is None or self._input_path is None:
            return
        self._errors.clear()
        try:
            suggested = default_output_dir(
                "age",
                self._movie_layer_name or movie_name_for_path(self._input_path),
            )
        except Exception as exc:
            self._errors.show_exception(exc)
            return
        chosen = _qt.pick_directory(self, "Choose a parent folder for another saved copy")
        if not chosen:
            return
        destination = Path(chosen).expanduser().resolve() / suggested.name
        suffix = 2
        while destination.exists():
            destination = Path(chosen).expanduser().resolve() / f"{suggested.name}-{suffix:02d}"
            suffix += 1
        self._start_save(destination, self._run_id, automatic=False)

    def _start_save(self, destination: Path, run_id: int, *, automatic: bool) -> None:
        if self._result is None:
            return
        if self._save_worker is not None:
            self._controls.set_status("A save is already in progress.")
            return
        worker = as_thread_worker(save_age_run)(
            result=self._result,
            output_directory=destination,
            overwrite=False,
            display=self._display,
            include_composite=False,
        )
        self._save_worker = worker
        self._save.setEnabled(False)
        action = "Automatically saving" if automatic else "Saving"
        _qt.set_line(self._saved_note, f"{action} to {destination}...")
        worker.returned.connect(
            lambda written, current=run_id: self._on_save_returned(written, current, automatic)
        )
        worker.errored.connect(
            lambda exc, current=run_id: self._on_save_error(exc, current, automatic)
        )
        worker.finished.connect(lambda current=run_id: self._on_save_finished(current))
        worker.start()

    def _on_save_returned(self, written: Path, run_id: int, automatic: bool) -> None:
        self._last_output_path = Path(written)
        if run_id != self._run_id:
            return
        prefix = "Analysis and image output automatically saved" if automatic else "Saved"
        _qt.set_line(self._saved_note, f"{prefix} to {written}")
        self._open_results.set_folder(written)

    def _on_save_error(self, exc: BaseException, run_id: int, automatic: bool) -> None:
        self._errors.show_exception(exc)
        if run_id == self._run_id:
            prefix = "Automatic save failed" if automatic else "Save failed"
            _qt.set_line(self._saved_note, None)
            self._controls.set_status(f"{prefix}; the inference result remains visible.")

    def _on_save_finished(self, run_id: int) -> None:
        self._save_worker = None
        if run_id == self._run_id and self._result is not None:
            self._save.setEnabled(True)

    # --------------------------------------------------------------- close

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        self._on_cancel()
        for worker in (self._checkpoint_worker, self._save_worker):
            if worker is not None:
                worker.quit()
        super().closeEvent(event)
