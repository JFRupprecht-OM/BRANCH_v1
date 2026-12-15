"""BRANCH.BUD dock widget: movie inference.

BUD consumes raw movie frames only, as overlapping consecutive pairs -- never
segmentation, never skeletons. ``T`` frames yield ``T-1`` transition planes, and
plane *i* describes the transition whose onset is frame *i+1*.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import _qt
from ._core import register_models_listener
from ._core import (
    DEFAULT_FRAME_WINDOW,
    AxisAssertion,
    FrameRange,
    MemoryEstimate,
    MemoryVerdict,
    ProgressRecord,
    TrainingRelation,
    TrustDecision,
    available_devices,
    bud_provenance_statements,
    bud_sequence_metadata,
    classify_checkpoint_trust,
    configured_model_roots,
    default_frame_range_text,
    default_output_dir,
    default_output_root,
    event_points,
    layer_scale,
    memory_preflight,
    movie_name_for_path,
    parse_frame_range,
    percentile_contrast_limits,
    plane_translate,
    sha256_file,
    transition_translate,
    validate_bud_input,
)
from ._examples import (
    DefaultCheckpoint,
    list_bud_example_clips,
    read_checkpoint_splits,
    resolve_example,
    training_relation_for,
)
from ._movie import add_movie_channel_layers, load_movie_channels
from ._worker import (
    BUD_DEFAULT_ALIAS,
    MODEL_INSTALL_INSTRUCTION,
    MODEL_INSTALL_INSTRUCTION_HTML,
    MODEL_INSTALL_STEPS,
    BudCheckpointLoad,
    BudRunResult,
    CancellationToken,
    as_thread_worker,
    worker_error,
    bud_inference_steps,
    load_bud_artifact_for_plugin,
    load_bud_checkpoint_for_plugin,
    recompute_bud_events,
    save_bud_run,
)

#: The legacy evaluator keeps ``area > 11``; BUD keeps ``area >= min_area_px``,
#: so the legacy-comparable setting is 12, not 11.
LEGACY_COMPARABLE_MIN_AREA = 12

#: One definition, shown on both the range label and the range selector.
BUD_RANGE_TOOLTIP = (
    "Frames to process. Time interval processes the inclusive zero-based span typed "
    "beside it, such as 10-20; Entire movie processes every frame. A newly loaded movie "
    f"starts on its first {DEFAULT_FRAME_WINDOW} frames (0-{DEFAULT_FRAME_WINDOW - 1}), or "
    "all of them if it is shorter. At least two frames are needed for one transition, and "
    "exported onset indices keep the original frame numbers either way."
)


class BudInferenceWidget(_qt.QWidget):
    """Run BUD over a movie, with progress, cancellation, and provenance."""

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
        self._runtime_kind = "checkpoint"
        self._splits: Optional[Any] = None
        self._result: Optional[Any] = None
        self._result_settings: Optional[Tuple[Any, ...]] = None
        self._memory: Optional[MemoryEstimate] = None
        self._automatic_output: Optional[Tuple[int, Path]] = None
        self._last_output_path: Optional[Path] = None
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
        self._pick_movie.setToolTip("Load another grayscale movie TIFF for BUD inference.")
        self._pick_movie.clicked.connect(self._on_pick_movie)
        layout.addLayout(_qt.movie_picker_row(
            self._clip_selector,
            self._pick_movie,
            "Movies available in the catalog: the packaged diagnostic clip BUD loads by default, "
            "then the full-length real acquisitions. Browse… opens any other movie TIFF.",
        ))
        self._input_label = _qt.note_label("No movie loaded.")
        layout.addWidget(self._input_label)

        self._axis_assertion = _qt.QCheckBox("The third axis is time (not Z)")
        self._axis_assertion.setToolTip(
            "Confirm that the stack's first axis is time; TIFF shape alone cannot distinguish it "
            "from depth."
        )
        self._axis_assertion.stateChanged.connect(lambda _: self._refresh_gate())
        layout.addWidget(self._axis_assertion)

        # Frames: the range, what it resolves to, and the memory it needs.
        standard_form = _qt.compact_form_layout()
        self._range = _qt.FrameRangeSelector(default_frame_range_text(0, 2), BUD_RANGE_TOOLTIP)
        self._range.changed.connect(self._on_range_changed)
        _qt.add_form_row(standard_form, "Frame range", self._range, BUD_RANGE_TOOLTIP)
        layout.addLayout(standard_form)
        # Shown only when the range is refused, with the reason.
        self._range_label = _qt.wrapped_label()
        self._range_label.setToolTip("Why the frame range above cannot be processed.")
        self._range_label.hide()
        layout.addWidget(self._range_label)
        self._memory_notice = _qt.MemoryNotice()
        layout.addWidget(self._memory_notice)

        # Model: one line. The canonical model loads itself from the verified
        # cache; choosing another, the provenance rows and the relation to the
        # training data live under Advanced configuration, and the alert below
        # the line appears only when that relation warns.
        self._checkpoint_label = _qt.model_line_label(
            f"<b>Model:</b> canonical BUD model {BUD_DEFAULT_ALIAS}, loaded automatically "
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

        # Advanced configuration: the model actions and their evidence, the
        # device, frame metadata and calibration, and automatic saving.
        self._pick_checkpoint = _qt.QPushButton("Choose alternative BUD model...")
        self._pick_checkpoint.setToolTip(
            "Replace canonical bud-default with a trusted legacy branch.bud.checkpoint/v1."
        )
        self._pick_checkpoint.clicked.connect(self._on_pick_checkpoint)
        self._use_default_model = _qt.QPushButton("Use default model")
        self._use_default_model.setToolTip(
            f"Reload the canonical {BUD_DEFAULT_ALIAS} artifact from the verified cache, "
            "replacing an alternative model."
        )
        self._use_default_model.clicked.connect(self._on_use_default_model)
        model_row = _qt.QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(6)
        model_row.addWidget(self._pick_checkpoint)
        model_row.addWidget(self._use_default_model)
        self._banner = _qt.ProvenanceBanner()
        self._training_relation = _qt.TrainingRelationBox()

        advanced_form = _qt.compact_form_layout()
        _qt.add_form_row(
            advanced_form,
            "Inference device",
            self._device,
            "Automatic uses the graphics card when it computes with a PyTorch build BRANCH was "
            "measured with, and the CPU otherwise. CPU and GPU force one or the other. "
            "Changing the device reloads the BUD model.",
        )
        advanced_form.addRow(self._device.note)  # directly under the choice it explains
        self._first_frame = _qt.QSpinBox()
        self._first_frame.setRange(0, 10_000_000)
        self._first_frame.setValue(0)
        self._first_frame.valueChanged.connect(lambda _: self._refresh_range())
        _qt.add_form_row(
            advanced_form,
            "First frame index",
            self._first_frame,
            "Absolute index assigned to the first input frame; it changes exported onset indices, "
            "not local display coordinates.",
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
        advanced_layout.addWidget(self._banner)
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
            "Model choice and provenance, inference device, frame metadata and calibration, "
            "and automatic saving.",
        )
        self._advanced.set_content_layout(advanced_layout)
        layout.addWidget(self._advanced)

        # Post-processing: offered only once a probability map exists.
        self._threshold = _qt.QDoubleSpinBox()
        self._threshold.setRange(0.0, 1.0)
        self._threshold.setSingleStep(0.05)
        self._threshold.setDecimals(3)
        self._threshold.setValue(0.5)
        self._threshold.valueChanged.connect(lambda _: self._on_postprocessing_changed())
        self._min_area = _qt.QSpinBox()
        self._min_area.setRange(1, 100000)
        self._min_area.setValue(1)
        self._min_area.valueChanged.connect(lambda _: self._on_postprocessing_changed())

        self._area_note = _qt.wrapped_label(
            f"<i>min_area_px = 1 is not validation-selected. {LEGACY_COMPARABLE_MIN_AREA} reproduces "
            "the legacy area filter.</i>"
        )
        self._area_note.setWordWrap(True)
        self._area_note.setToolTip(
            "The default keeps single-pixel components and was not selected by validation."
        )
        self._postprocessing = _qt.QWidget()
        postprocessing_layout = _qt.QVBoxLayout()
        postprocessing_layout.setContentsMargins(0, 4, 0, 0)
        postprocessing_layout.setSpacing(4)
        self._postprocessing_prompt = _qt.wrapped_label(
            "Recompute events using different probability and area thresholds; "
            "choose the new values below:"
        )
        postprocessing_form = _qt.compact_form_layout()
        _qt.add_form_row(
            postprocessing_form,
            "Probability threshold",
            self._threshold,
            "Probability cutoff used to create event-label components from the cached BUD map.",
        )
        _qt.add_form_row(
            postprocessing_form,
            "Minimum area (px)",
            self._min_area,
            f"Keep components with area at least this many pixels; "
            f"{LEGACY_COMPARABLE_MIN_AREA} matches the legacy strict area filter.",
        )
        self._recompute = _qt.QPushButton("Recompute events")
        self._recompute.setToolTip(
            "Apply the current threshold and minimum area without rerunning the BUD network."
        )
        self._recompute.setEnabled(False)
        self._recompute.clicked.connect(self._on_recompute)
        postprocessing_layout.addWidget(self._postprocessing_prompt)
        postprocessing_layout.addWidget(self._area_note)
        postprocessing_layout.addLayout(postprocessing_form)
        postprocessing_layout.addWidget(self._recompute)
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
            self._recompute,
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

    def _set_relation(self, report: Optional[Any]) -> None:
        """One report, two places: the alert above Run, the box under Advanced.

        BUD exception (owner request, 2026-10-30): an ``UNKNOWN`` verdict is
        stated in the Advanced box only, never as an alert in the default view.
        The alert is raised for the two inside verdicts alone. The box still
        shows ``Unknown`` in orange, so it is never folded into ``Outside``.
        """
        self._training_relation.set_report(report)
        if report is not None and report.relation is TrainingRelation.UNKNOWN:
            self._relation_alert.set_report(None)
            return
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
        """List the catalog movies through the shared picker builder.

        Re-run whenever a checkpoint loads, so entries are relabelled against that
        checkpoint's recorded splits; ``current`` keeps the operator's movie
        selected across that rebuild.
        """
        self._clips = list_bud_example_clips(self._splits)
        _qt.populate_clip_selector(
            self._clip_selector, self._clips, 2, current=self._input_path
        )

    def _load_default_example(self) -> None:
        example = resolve_example()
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
        self._errors.clear()
        try:
            self._set_input(Path(self._clips[index].path), time_axis_known=True)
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
        verdict = validate_bud_input(array.shape, self._detected_axes)
        # The movie's name is already the selected picker entry, so the line
        # states only what the picker cannot: shape, axes and channels. The
        # file itself is in the tooltip (owner request, 2026-10-30).
        self._input_label.setText(
            f"shape {tuple(int(v) for v in array.shape)}, "
            f"axes {self._detected_axes}; {channels.summary}"
        )
        self._input_label.setToolTip(str(path))
        if not verdict.accepted:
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

    def _reset_frame_range(self, verdict: Optional[Any] = None) -> None:
        """Put the field back to this movie's default, sized to this movie."""
        frames = verdict.frame_count if verdict is not None and verdict.accepted else 0
        self._range.blockSignals(True)
        self._range.setText(default_frame_range_text(frames, 2))
        self._range.blockSignals(False)

    def _frame_range(self) -> FrameRange:
        """Resolve the typed range against the loaded stack."""
        frames = 0 if self._frames is None else int(self._frames.shape[0])
        return parse_frame_range(self._range.text(), frames, 2, "BUD")

    def _refresh_range(self) -> None:
        """Size the memory envelope to the range, then gate.

        ``_range_label`` appears only when the range is refused, with the reason;
        an accepted range is not restated under the selector (owner request,
        2026-10-30).
        """
        selected = self._frame_range()
        if self._frames is None:
            self._range_label.clear()
            self._range_label.hide()
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._refresh_gate()
            return
        verdict = validate_bud_input(self._frames.shape, self._detected_axes)
        if not selected.accepted:
            self._range_label.setText(f"<b>Frame range:</b> {selected.reason}")
            self._range_label.show()
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._refresh_gate()
            return
        self._range_label.clear()
        self._range_label.hide()
        self._memory = (
            memory_preflight("bud", selected.count, verdict.frame_shape)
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

    def _on_pick_movie(self) -> None:
        chosen = _qt.pick_file(self, "Choose a movie TIFF", "TIFF (*.tif *.tiff)")
        if not chosen:
            return
        self._errors.clear()
        try:
            self._set_input(Path(chosen))
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)

    def _on_change_output(self) -> None:
        if _qt.change_results_folder(self, self._errors):
            self._update_output_label()

    def _update_output_label(self) -> None:
        if self._input_path is None:
            self._output_label.setText("Automatic output: waiting for a movie.")
            return
        try:
            movie_name = self._movie_layer_name or movie_name_for_path(self._input_path)
            root = default_output_root("bud", movie_name)
        except Exception as exc:
            self._output_label.setText(f"Automatic output unavailable: {exc}")
            return
        self._output_label.setText(
            f"Automatic output for movie {movie_name!r}: {root}"
        )

    # ---------------------------------------------------- training relation

    def _set_training_splits(self, splits: Optional[Any]) -> None:
        """Replace the model-associated splits, then relabel the picker and the box."""
        self._splits = splits
        self._populate_clip_selector()
        self._refresh_training_relation()

    def _refresh_training_relation(self) -> None:
        """Answer "did this model see this movie?" only once both are known.

        Unlike the previous version, an absent or unreadable splits record no
        longer hides the box: "the checkpoint's splits could not be read" is
        exactly the case an operator needs told, and hiding it left the question
        looking answered.
        """
        if self._input_path is None or self._checkpoint_path is None:
            self._set_relation(None)
            return
        matched = next(
            (clip for clip in self._clips if Path(clip.path) == self._input_path), None
        )
        self._set_relation(training_relation_for(
            "bud", matched, self._splits, self._input_path.parent.name
        ))

    # ---------------------------------------------------------- checkpoint

    def _start_artifact_load(self) -> None:
        if self._checkpoint_worker is not None:
            self._controls.set_status("A BUD model is already loading.")
            return
        self._get_models.hide()
        self._checkpoint_load_id += 1
        load_id = self._checkpoint_load_id
        self._run_id += 1
        self._predictor = None
        self._checkpoint_path = None
        self._checkpoint_payload = {}
        self._checkpoint_config = None
        self._runtime_kind = "checkpoint"
        self._set_training_splits(None)
        self._banner.set_statements([])
        self._clear_result_layers()
        self._invalidate_result()
        self._set_model_actions_enabled(False)
        self._checkpoint_label.setText(
            f"<b>Model:</b> loading canonical {BUD_DEFAULT_ALIAS} from the verified cache..."
        )
        self._loaded_device = self._device.load_device()
        self._reload_model = self._start_artifact_load
        worker = as_thread_worker(load_bud_artifact_for_plugin)(
            artifact=BUD_DEFAULT_ALIAS,
            device=self._loaded_device,
        )
        self._checkpoint_worker = worker
        canonical = DefaultCheckpoint(
            True,
            "bud",
            Path(BUD_DEFAULT_ALIAS),
            source=f"canonical alias {BUD_DEFAULT_ALIAS}",
        )
        worker.returned.connect(
            lambda payload, current=load_id: self._on_checkpoint_loaded(
                payload, current, canonical, True
            )
        )
        worker.errored.connect(
            lambda exc, current=load_id: self._on_artifact_load_error(exc, current)
        )
        worker.finished.connect(
            lambda current=load_id: self._on_checkpoint_load_finished(
                current, True, canonical.source
            )
        )
        self._refresh_gate()
        worker.start()

    def _on_pick_checkpoint(self) -> None:
        chosen = _qt.pick_file(self, "Choose a Branch.Bud checkpoint", "Checkpoint (*.pth)")
        if not chosen:
            return
        self._errors.clear()
        target = Path(chosen).expanduser().resolve()
        trust = classify_checkpoint_trust(target, configured_model_roots())
        if not trust.trusted and not _qt.confirm_trust(self, trust.message):
            self._controls.set_status("Checkpoint not loaded: trust was declined.")
            return
        self._start_checkpoint_load(
            DefaultCheckpoint(True, "bud", target, source="operator selected"),
            trust,
            automatic=False,
        )

    def _start_checkpoint_load(
        self,
        default: DefaultCheckpoint,
        trust: TrustDecision,
        *,
        automatic: bool,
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
        self._runtime_kind = "checkpoint"
        self._set_training_splits(None)
        self._banner.set_statements([])
        self._clear_result_layers()
        self._invalidate_result()
        self._set_model_actions_enabled(False)
        choice = "Recommended demo model" if automatic else "Alternative model"
        self._checkpoint_label.setText(
            f"<b>{choice}:</b> loading {default.path.name}..."
        )
        self._checkpoint_label.setToolTip(str(default.path))
        self._loaded_device = self._device.load_device()
        self._reload_model = lambda: self._start_checkpoint_load(default, trust, automatic=automatic)
        worker = as_thread_worker(load_bud_checkpoint_for_plugin)(
            path=default.path,
            device=self._loaded_device,
            expected_sha256=default.expected_sha256,
        )
        self._checkpoint_worker = worker
        worker.returned.connect(
            lambda payload, current=load_id: self._on_checkpoint_loaded(
                payload, current, default, automatic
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
        payload: BudCheckpointLoad,
        load_id: int,
        default: DefaultCheckpoint,
        automatic: bool,
    ) -> None:
        if load_id != self._checkpoint_load_id:
            return
        self._predictor = payload.predictor
        self._checkpoint_path = payload.path
        self._checkpoint_payload = dict(payload.payload)
        self._checkpoint_config = payload.config
        self._runtime_kind = payload.runtime_kind
        self._set_training_splits(
            None
            if payload.runtime_kind == "portable_historical"
            else read_checkpoint_splits(payload.payload)
        )
        self._banner.set_statements(
            bud_provenance_statements(payload.payload, payload.model_card)
        )
        embedded = payload.config.postprocessing.probability_threshold
        threshold = default.probability_threshold
        if threshold is None:
            threshold = embedded
        if threshold is not None:
            self._threshold.setValue(float(threshold))
        min_area = default.min_area_px
        if min_area is None:
            min_area = int(payload.config.postprocessing.min_area_px)
        self._min_area.setValue(int(min_area))
        location = f"{payload.path.parent.name}/{payload.path.name}"
        if payload.runtime_kind == "portable_historical":
            text = f"<b>Model:</b> {location} (canonical {BUD_DEFAULT_ALIAS})"
        else:
            choice = "Recommended demo model" if automatic else "Alternative model"
            text = f"<b>{choice}:</b> {location}"
        # No pointer at the provenance rows: they stay under Advanced
        # configuration (owner request, 2026-10-30).
        self._checkpoint_label.setText(text)
        self._checkpoint_label.setToolTip(str(payload.path))
        self._run_id += 1
        self._clear_result_layers()
        self._invalidate_result()

    def _on_artifact_load_error(self, exc: BaseException, load_id: int) -> None:
        self._on_checkpoint_load_error(exc, load_id)
        if load_id != self._checkpoint_load_id:
            return
        self._checkpoint_label.setText(
            f"<b>Model unavailable:</b> {BUD_DEFAULT_ALIAS} is not installed. To install it, "
            f"{MODEL_INSTALL_INSTRUCTION_HTML}."
        )
        self._get_models.show()
        self._errors.show_message(f"{exc}\n\n{MODEL_INSTALL_STEPS}")

    def _on_checkpoint_load_error(self, exc: BaseException, load_id: int) -> None:
        if load_id != self._checkpoint_load_id:
            return
        self._predictor = None
        self._checkpoint_path = None
        self._checkpoint_payload = {}
        self._checkpoint_config = None
        self._runtime_kind = "checkpoint"
        self._set_training_splits(None)
        self._banner.set_statements([])
        self._errors.show_exception(exc)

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
        if self._frames is None:
            reason = "Load a grayscale TYX movie with at least two frames."
        else:
            verdict = validate_bud_input(self._frames.shape, self._detected_axes)
            if not verdict.accepted:
                reason = verdict.reason
            elif verdict.requires_axis_assertion and not self._axis_assertion.isChecked():
                reason = "Confirm that the third axis is time before running."
            elif not self._frame_range().accepted:
                reason = self._frame_range().reason
            elif self._device.blocked_reason():
                reason = self._device.blocked_reason()
            elif self._checkpoint_worker is not None:
                reason = "Loading the BUD checkpoint in the background..."
            elif self._predictor is None:
                reason = (
                    f"Canonical BUD model {BUD_DEFAULT_ALIAS} is not installed; "
                    f"{MODEL_INSTALL_INSTRUCTION}, or choose a trusted "
                    "branch.bud.checkpoint/v1 checkpoint."
                )
            elif self._threshold.value() <= 0.0:
                reason = "Set a probability threshold above zero."
            elif self._memory is not None and self._memory.verdict is MemoryVerdict.REFUSE:
                reason = self._memory.message
        self._controls.set_blocked(reason)

    # ------------------------------------------------------------ metadata

    def _build_metadata(self, selected: Optional[FrameRange] = None) -> Any:
        """Describe the frames that will actually be processed.

        ``frame_indices`` is what makes a partial run's output honest: the first
        selected frame keeps the absolute index ``first_frame_index + start``, so
        every exported ``onset_frame`` still points at the frame it came from
        rather than being renumbered from zero.
        """
        start = 0 if selected is None else int(selected.start)
        count = (
            int(self._frames.shape[0]) if selected is None else int(selected.count)
        )
        interval = float(self._interval.value()) or None
        pixel = None
        if self._pixel_row.value() > 0 and self._pixel_column.value() > 0:
            pixel = (float(self._pixel_row.value()), float(self._pixel_column.value()))
        return bud_sequence_metadata(
            sequence_id=(
                self._sequence_identifier
                or self._movie_layer_name
                or movie_name_for_path(self._input_path)
            ),
            first_frame=int(self._first_frame.value()) + start,
            count=count,
            source_path=self._input_path,
            input_sha256=sha256_file(self._input_path),
            frame_interval_s=interval,
            pixel_size_um=pixel,
            axis_assertion=AxisAssertion(
                bool(self._axis_assertion.isChecked()), self._detected_axes, count
            ),
        )

    def _operating_config(self) -> Any:
        from branch.bud.config import BudConfig

        config = BudConfig.from_dict(self._checkpoint_config.to_dict())
        config.postprocessing.probability_threshold = float(self._threshold.value())
        config.postprocessing.min_area_px = int(self._min_area.value())
        config.postprocessing.__post_init__()
        return config

    def _settings_signature(self) -> Tuple[Any, ...]:
        return (round(float(self._threshold.value()), 6), int(self._min_area.value()))

    def _set_result_actions_visible(self, visible: bool) -> None:
        self._postprocessing.setVisible(bool(visible))
        self._save.setVisible(bool(visible))

    def _invalidate_result(self) -> None:
        self._result = None
        self._result_range = None
        self._result_settings = None
        self._save.setEnabled(False)
        self._recompute.setEnabled(False)
        self._set_result_actions_visible(False)
        _qt.set_line(self._summary, None)
        _qt.set_line(self._saved_note, None)

    # ----------------------------------------------------------------- run

    def _on_run(self) -> None:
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
                    "bud",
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
        # Only the selected frames reach the pipeline. BUD consumes overlapping
        # consecutive pairs and normalizes each pair independently
        # (``preprocessing.normalize_pair``), so a contiguous slice yields exactly
        # the transitions inside the range and the metadata above keeps their
        # absolute onsets. Not bit-identical to the same planes of a whole-movie
        # run, though: tile batches are packed across pairs, so a different pair
        # count changes float32 accumulation order. Measured at 9.1e-13 on
        # probabilities in [0, 1] -- accumulation noise, not a different answer.
        worker = as_thread_worker(bud_inference_steps)(
            frames=self._frames[selected.as_slice()],
            predictor=self._predictor,
            metadata=metadata,
            config=config,
            runtime_kind=self._runtime_kind,
            artifact_metadata=self._checkpoint_payload,
            run_id=self._run_id,
            token=self._token,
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

    def _on_returned(self, payload: BudRunResult) -> None:
        if payload.run_id != self._run_id:
            return  # stale worker
        self._result = payload.result
        self._result_range = self._pending_range
        self._result_settings = self._settings_signature()
        self._show_result(payload.result)
        self._set_result_actions_visible(True)
        self._recompute.setEnabled(True)
        self._save.setEnabled(False)
        # The summary and the save line are the dock's last two lines, as in TOT.
        span = ""
        if self._result_range is not None and not self._result_range.entire:
            span = f", source frames {self._result_range.start}–{self._result_range.stop}"
        _qt.set_line(
            self._summary,
            f"Done — {payload.result.probability.shape[0]} transitions, "
            f"{len(payload.result.events)} events{span}.",
        )
        self._controls.set_status("Ready for inference.")
        if self._automatic_output is not None and self._automatic_output[0] == payload.run_id:
            self._start_save(self._automatic_output[1], payload.run_id, automatic=True)
        else:
            self._save.setEnabled(True)

    def _on_errored(self, exc: BaseException) -> None:
        from branch.bud.inference import BudInferenceCancelled

        exc = worker_error(exc)
        if isinstance(exc, BudInferenceCancelled) or self._token.cancelled:
            self._on_aborted()
            return
        self._errors.show_exception(exc)
        self._controls.reset("Failed.")
        if self._pending_device == "cuda":
            self._device.offer_cpu_retry()

    def _on_aborted(self) -> None:
        self._controls.reset("Cancelled — nothing was written.")

    def _on_finished(self) -> None:
        self._controls.set_running(False)
        self._worker = None
        self._refresh_device_lock()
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

    def _clear_result_layers(self) -> None:
        names = self._owned_result_layer_names | {
            "bud_probability", "bud_events", "bud_event_centroids",
        }
        if self._viewer is not None:
            for name in names:
                if name in self._viewer.layers:
                    del self._viewer.layers[name]
        self._owned_result_layer_names.clear()

    def _result_layer_name(self, result_name: str) -> str:
        movie_name = self._movie_layer_name or "movie"
        return f"{movie_name} — BUD {result_name}"

    def _activate_output_mask(self, layer: Any) -> None:
        if self._viewer is None or layer is None:
            return
        layer.visible = True
        try:
            self._viewer.layers.selection.active = layer
        except (AttributeError, RuntimeError):
            pass
        try:
            # The first transition plane is the onset of the second selected
            # frame, which is frame 1 only for a whole-movie run.
            self._viewer.dims.set_current_step(0, self._result_offset() + 1)
        except (AttributeError, IndexError, RuntimeError, ValueError):
            pass

    def _result_offset(self) -> int:
        """First selected frame the visible result was computed from."""
        return 0 if self._result_range is None else int(self._result_range.start)

    def _current_scale(self) -> Tuple[float, float, float]:
        pixel = None
        if self._pixel_row.value() > 0 and self._pixel_column.value() > 0:
            pixel = (float(self._pixel_row.value()), float(self._pixel_column.value()))
        return layer_scale(pixel, float(self._interval.value()) or None)

    def _show_result(self, result: Any) -> None:
        if self._viewer is None:
            return
        scale = self._current_scale()
        translate = transition_translate(scale, self._result_offset())
        self._clear_result_layers()
        probability_name = self._result_layer_name("probability")
        self._add_image_layer(
            probability_name, result.probability, colormap="magma",
            contrast_limits=(0.0, 1.0), scale=scale, translate=translate,
            visible=False,
            metadata={
                "branch_role": "probability_map",
                "source_movie": self._movie_layer_name or "movie",
            },
        )
        self._owned_result_layer_names.add(probability_name)
        mask_name = self._result_layer_name("event labels")
        if mask_name in self._viewer.layers:
            del self._viewer.layers[mask_name]
        mask_layer = self._viewer.add_labels(
            result.event_labels.astype(np.uint32), name=mask_name,
            scale=scale, translate=translate, visible=True, opacity=0.75,
            metadata={
                "branch_role": "output_mask",
                "source_movie": self._movie_layer_name or "movie",
            },
        )
        self._owned_result_layer_names.add(mask_name)
        coordinates, features = event_points(result.events)
        points_name = self._result_layer_name("event centroids")
        if points_name in self._viewer.layers:
            del self._viewer.layers[points_name]
        self._viewer.add_points(
            coordinates, name=points_name, features=features,
            size=12, border_color="cyan", face_color="transparent",
            # Point time coordinates are already local ``transition_index + 1``,
            # so they need only the selected-range offset, not the structural one.
            scale=scale, translate=plane_translate(scale, self._result_offset()),
            metadata={
                "branch_role": "event_centroids",
                "source_movie": self._movie_layer_name or "movie",
            },
        )
        self._owned_result_layer_names.add(points_name)
        self._activate_output_mask(mask_layer)

    # ------------------------------------------------------- post-processing

    def _on_postprocessing_changed(self) -> None:
        self._refresh_gate()
        if self._result is None:
            return
        matches = self._settings_signature() == self._result_settings
        self._save.setEnabled(self._save_worker is None and matches)
        if not matches:
            self._controls.set_status("Controls changed — recompute events before saving.")

    def _on_recompute(self) -> None:
        """Re-extract events from the cached probability. No GPU rerun."""
        if self._result is None:
            return
        self._errors.clear()
        try:
            config = self._operating_config()
            labels, events = recompute_bud_events(
                probability=self._result.probability,
                metadata=self._result.metadata,
                postprocessing=config.postprocessing,
            )
        except (ValueError, RuntimeError) as exc:
            self._errors.show_exception(exc)
            return
        from branch.bud.contracts import BudResult

        manifest = dict(self._result.run_manifest)
        manifest["config"] = config.to_dict()
        manifest["config_sha256"] = config.sha256
        warnings = list(self._result.warnings) + ["events_recomputed_in_plugin"]
        self._result = BudResult(
            self._result.probability, labels, events, self._result.metadata, manifest, warnings
        )
        self._result_settings = self._settings_signature()
        self._show_result(self._result)
        self._save.setEnabled(self._save_worker is None)
        # The visible result is no longer the one saved: the recompute replaces
        # the summary and the save line goes.
        _qt.set_line(
            self._summary,
            f"Recomputed — {len(events)} events at threshold {self._threshold.value():g}, "
            f"min_area_px {self._min_area.value()}.",
        )
        _qt.set_line(self._saved_note, None)

    # ---------------------------------------------------------------- save

    def _on_save(self) -> None:
        if self._result is None or self._input_path is None:
            return
        if self._settings_signature() != self._result_settings:
            self._errors.show_message("Recompute before saving: the controls do not match the result.")
            return
        self._errors.clear()
        try:
            suggested = default_output_dir(
                "bud",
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
        worker = as_thread_worker(save_bud_run)(
            result=self._result,
            output_directory=destination,
            overwrite=False,
        )
        self._save_worker = worker
        self._save.setEnabled(False)
        action = "Automatically saving" if automatic else "Saving"
        _qt.set_line(self._saved_note, f"{action} to {destination}...")
        worker.returned.connect(
            lambda written, current=run_id: self._on_save_returned(
                written, current, automatic
            )
        )
        worker.errored.connect(
            lambda exc, current=run_id: self._on_save_error(exc, current, automatic)
        )
        worker.finished.connect(
            lambda current=run_id: self._on_save_finished(current)
        )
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
            self._save.setEnabled(self._settings_signature() == self._result_settings)

    # --------------------------------------------------------------- close

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        self._on_cancel()
        for worker in (self._checkpoint_worker, self._save_worker):
            if worker is not None:
                worker.quit()
        super().closeEvent(event)
