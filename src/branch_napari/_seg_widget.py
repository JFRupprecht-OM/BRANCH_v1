"""BRANCH SEG + TRACK dock widget: sequential movie processing.

Owns UI state and layer mutation only. All blocking work runs on a worker, and
the scientific pipeline is called, never reimplemented.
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
    InputKind,
    MemoryEstimate,
    MemoryVerdict,
    ProgressRecord,
    ProvenanceStatement,
    TrustDecision,
    absolute_track_table,
    available_devices,
    default_frame_range_text,
    default_output_dir,
    default_output_root,
    memory_preflight,
    movie_name_for_path,
    parse_frame_range,
    percentile_contrast_limits,
    plane_translate,
    seg_provenance_statements,
    validate_seg_input,
)
from ._examples import (
    list_seg_example_clips,
    resolve_example,
    seg_training_warning_for,
)
from ._movie import add_movie_channel_layers, load_movie_channels
from ._worker import SEG_TRACK_TABLES_FOLDER, save_track_tables
from ._worker import (
    CancellationToken,
    MODEL_INSTALL_INSTRUCTION,
    MODEL_INSTALL_INSTRUCTION_HTML,
    MODEL_INSTALL_STEPS,
    SEG_DEFAULT_ALIAS,
    SEG_SOMA_DEFAULT_ALIAS,
    SegModelBundleLoad,
    SegRunResult,
    SegTrackProgress,
    SegTrackRunResult,
    SegTrackStageError,
    as_thread_worker,
    worker_error,
    load_seg_model_bundle_for_plugin,
    save_seg_run,
    seg_track_inference_steps,
)


#: One definition, shown on both the range label and the range selector.
SEG_RANGE_TOOLTIP = (
    "Frames to process. Time interval processes the inclusive zero-based span typed "
    "beside it, such as 10-20 (or one frame, such as 15); Entire movie processes every "
    f"frame. A newly loaded movie starts on its first {DEFAULT_FRAME_WINDOW} frames "
    f"(0-{DEFAULT_FRAME_WINDOW - 1}), or all of them if it is shorter. Outputs keep the "
    "original frame numbers either way."
)

#: The promoted portable SEG release profile, fixed for every movie (no
#: case-specific margin). The dock states it in a note under Advanced
#: configuration and records it in every run manifest; it is not a control.
SEG_PATCH_SIZE = 256
SEG_MARGIN = 40
SEG_COEFFICIENT = 5.0
SEG_BATCH_SIZE = 5

#: Label value of the soma mask layer. napari colours a labels layer by value,
#: and the membrane mask and skeleton use 1, so the soma uses 2 to stand out.
SOMA_LABEL_VALUE = 2


class SegInferenceWidget(_qt.QWidget):
    """Run promoted SEG and pass its validated skeleton directly to TRACK."""

    def __init__(self, napari_viewer: Any = None, *, autoload_defaults: bool = True) -> None:
        super().__init__()
        self._viewer = napari_viewer
        self._token = CancellationToken()
        self._worker: Optional[Any] = None
        self._checkpoint_worker: Optional[Any] = None
        self._save_worker: Optional[Any] = None
        self._checkpoint_load_id = 0
        self._run_id = 0
        self._array: Optional[np.ndarray] = None
        self._detected_axes: Optional[str] = None
        self._input_path: Optional[Path] = None
        self._movie_layer_name: Optional[str] = None
        self._input_layer_names: set[str] = set()
        self._owned_result_layer_names: set[str] = set()
        self._clips: List[Any] = []
        self._result_range: Optional[FrameRange] = None
        self._pending_range: Optional[FrameRange] = None
        # The device of the run in flight, and of the visible result: read once, at run start.
        self._pending_device: Optional[str] = None
        self._result_device: Optional[str] = None
        self._predictor: Optional[Any] = None
        self._soma_predictor: Optional[Any] = None
        self._checkpoint_path: Optional[Path] = None
        self._soma_checkpoint_path: Optional[Path] = None
        self._checkpoint_metadata: Dict[str, Any] = {}
        self._soma_checkpoint_metadata: Dict[str, Any] = {}
        self._checkpoint_trust: Optional[TrustDecision] = None
        self._result: Optional[SegRunResult] = None
        self._result_settings: Optional[Tuple[Any, ...]] = None
        self._seg_result_signature: Optional[Tuple[Any, ...]] = None
        self._pending_signature: Optional[Tuple[Any, ...]] = None
        self._track_result: Optional[Any] = None
        self._memory: Optional[MemoryEstimate] = None
        self._automatic_output: Optional[Tuple[int, Path]] = None
        # The folder the current run was saved to, so that its trajectories can join it.
        self._saved_run: Optional[Tuple[int, Path]] = None
        self._last_output_path: Optional[Path] = None
        self._build()
        if autoload_defaults:
            # The input layer is part of startup, not a side effect of model
            # readiness. Load it before returning the constructed dock widget.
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
        self._pick_movie.setToolTip("Load another grayscale movie TIFF for SEG inference.")
        self._pick_movie.clicked.connect(self._on_pick_movie)
        layout.addLayout(_qt.movie_picker_row(
            self._clip_selector,
            self._pick_movie,
            "Movies available in the catalog: the packaged diagnostic clip SEG loads by default, "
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
        self._range = _qt.FrameRangeSelector(default_frame_range_text(0), SEG_RANGE_TOOLTIP)
        self._range.changed.connect(self._on_range_changed)
        _qt.add_form_row(standard_form, "Frame range", self._range, SEG_RANGE_TOOLTIP)
        layout.addLayout(standard_form)
        # Shown only when the range is refused, with the reason.
        self._range_label = _qt.wrapped_label()
        self._range_label.setToolTip("Why the frame range above cannot be processed.")
        self._range_label.hide()
        layout.addWidget(self._range_label)
        self._memory_notice = _qt.MemoryNotice()
        layout.addWidget(self._memory_notice)

        # Model: one line. The canonical models load themselves from the
        # verified cache; retrying, the provenance rows and the relation to the
        # training data live under Advanced configuration, and the alert below
        # the line appears only when that relation warns.
        self._checkpoint_label = _qt.model_line_label(
            f"<b>Model:</b> canonical SEG models {SEG_DEFAULT_ALIAS} and "
            f"{SEG_SOMA_DEFAULT_ALIAS}, loaded automatically from the verified cache."
        )
        layout.addWidget(self._checkpoint_label)
        self._relation_alert = _qt.RelationAlert()
        layout.addWidget(self._relation_alert)
        # The device and its check live under Advanced; its sentence comes up
        # here only when it is a warning.
        self._device = _qt.device_selector(available_devices())
        self._device.resolved.connect(self._on_device_resolved)
        self._device.cpu_retry_requested.connect(self._on_run)
        layout.addWidget(self._device.alert)
        layout.addWidget(self._device.copy_line_button)

        self._controls = _qt.RunControls()
        self._controls._run.setText("Run SEG + TRACK")
        self._controls._run.setToolTip(
            "Run promoted SEG first, then TRACK over the validated semantic skeleton. TRACK is "
            "algorithmic: it loads no model, checkpoint or download."
        )
        self._controls.run_requested.connect(self._on_run)
        self._controls.cancel_requested.connect(self._on_cancel)
        # Hidden until a model is found missing; any dock's dialog reloads every open dock.
        self._get_models = _qt.get_models_button(self)
        layout.addWidget(self._get_models)
        register_models_listener(self._on_models_installed)
        layout.addWidget(self._controls)

        # Each stage's own progress, shown from the first run on and hidden
        # again when the movie or the model changes.
        self._seg_stage_status = _qt.wrapped_label("<b>SEG:</b> idle.")
        self._seg_stage_progress = _qt.QProgressBar()
        self._seg_stage_progress.setToolTip("Progress through promoted SEG inference.")
        self._track_stage_status = _qt.wrapped_label("<b>TRACK:</b> waiting for SEG.")
        self._track_stage_progress = _qt.QProgressBar()
        self._track_stage_progress.setToolTip("Progress through TRACK topology stages.")
        for progress in (self._seg_stage_progress, self._track_stage_progress):
            progress.setRange(0, 1)
            progress.setValue(0)
        for row in self._stage_rows():
            layout.addWidget(row)
            row.hide()

        # Advanced configuration: the model action and its evidence, the
        # device, the one adjustable SEG setting, and automatic saving.
        self._pick_checkpoint = _qt.QPushButton("Retry canonical models")
        self._pick_checkpoint.setToolTip(
            "Retry verified local-cache loading. To install a missing model, "
            f"{MODEL_INSTALL_INSTRUCTION}."
        )
        self._pick_checkpoint.clicked.connect(self._on_pick_checkpoint)
        self._banner = _qt.ProvenanceBanner()
        self._training_relation = _qt.TrainingRelationBox()

        advanced_form = _qt.compact_form_layout()
        _qt.add_form_row(
            advanced_form,
            "Inference device",
            self._device,
            "Automatic uses the graphics card when it computes with a PyTorch build BRANCH was "
            "measured with, and the CPU otherwise. CPU and GPU force one or the other.",
        )
        advanced_form.addRow(self._device.note)  # directly under the choice it explains
        self._threshold = _qt.QDoubleSpinBox()
        self._threshold.setRange(0.0, 1.0)
        self._threshold.setSingleStep(0.05)
        self._threshold.setValue(0.3)
        self._threshold.valueChanged.connect(lambda _: self._on_postprocessing_changed())
        _qt.add_form_row(
            advanced_form,
            "Mask threshold",
            self._threshold,
            "Probability cutoff used to create the binary SEG mask and its skeleton.",
        )
        self._profile_note = _qt.note_label(
            f"Fixed by the promoted SEG profile: {SEG_PATCH_SIZE} px tiles, margin {SEG_MARGIN}, "
            f"stitching coefficient {SEG_COEFFICIENT:g}, batch {SEG_BATCH_SIZE}. The probability "
            "is thresholded and skeletonized for TRACK."
        )
        self._profile_note.setToolTip(
            "No case-specific tiling or margin is permitted, and TRACK requires the binary mask "
            "and the one-pixel-wide skeleton, so none of these is a choice."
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
        advanced_layout.addWidget(self._pick_checkpoint)
        advanced_layout.addWidget(self._banner)
        advanced_layout.addWidget(self._training_relation)
        advanced_layout.addLayout(advanced_form)
        advanced_layout.addWidget(self._profile_note)
        advanced_layout.addWidget(self._auto_save)
        advanced_layout.addWidget(self._output_label)
        self._change_output = _qt.change_results_button()
        self._change_output.clicked.connect(self._on_change_output)
        advanced_layout.addWidget(self._change_output)
        advanced_layout.addWidget(self._device.diagnostics_button)
        self._advanced = _qt.CollapsibleSection(
            "Advanced configuration",
            "Model retry and provenance, inference device, mask threshold, and automatic saving.",
        )
        self._advanced.set_content_layout(advanced_layout)
        layout.addWidget(self._advanced)

        self._recompute = _qt.QPushButton("Recompute mask")
        self._recompute.setToolTip(
            "Apply the current mask threshold without rerunning the network."
        )
        self._recompute.setEnabled(False)
        self._recompute.hide()
        self._recompute.clicked.connect(self._on_recompute)
        layout.addWidget(self._recompute)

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

    def _stage_rows(self) -> Tuple[Any, ...]:
        """The per-stage status lines and bars, in dock order."""
        return (
            self._seg_stage_status,
            self._seg_stage_progress,
            self._track_stage_status,
            self._track_stage_progress,
        )

    def _set_relation(self, report: Optional[Any]) -> None:
        """One report, two places: the alert above Run, the box under Advanced."""
        self._training_relation.set_report(report)
        self._relation_alert.set_report(report)

    # ------------------------------------------------------------ examples

    def _populate_clip_selector(self) -> None:
        """List the catalog movies through the shared picker builder."""
        self._clips = list_seg_example_clips()
        _qt.populate_clip_selector(
            self._clip_selector, self._clips, current=self._input_path
        )

    def _load_default_example(self) -> None:
        example = resolve_example()
        self._populate_clip_selector()
        if not example.available:
            # No example data is the normal state of a fresh install, not an error.
            self._controls.set_status("Choose a movie with Browse...")
            self._controls._status.setToolTip(f"No example movie is installed: {example.reason}")
            return
        try:
            self._set_input(Path(example.path), time_axis_known=True)
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)

    def _on_clip_selected(self, index: int) -> None:
        """Load the chosen movie, reloading even if it is the one already open.

        No "same path" shortcut: a reload is a legitimate request, and skipping it
        would leave the frame range and the resolved label describing whatever the
        operator last typed instead of this movie's default.
        """
        if index < 0 or index >= len(self._clips):
            return
        self._errors.clear()
        try:
            self._set_input(Path(self._clips[index].path), time_axis_known=True)
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)

    def _refresh_training_relation(self) -> None:
        """Show a warning only for a movie inside the catalogued SEG training root."""
        if self._input_path is None:
            self._set_relation(None)
            return
        self._set_relation(seg_training_warning_for(self._input_path))

    def _load_default_checkpoint(self) -> None:
        # SEG loads on the CPU and moves at run time, so it does not need the answer;
        # it waits all the same, so that the check of the card (a moment, once per
        # napari session, on its own thread) never runs beside the load's imports.
        self._device.when_known(
            lambda: self._start_checkpoint_load(
                automatic=True,
                source=f"canonical alias {SEG_DEFAULT_ALIAS}",
            )
        )
        self._refresh_gate()

    # --------------------------------------------------------------- input

    def _set_input(self, path: Path, *, time_axis_known: bool = False) -> None:
        channels = load_movie_channels(path)
        array = channels.membrane
        self._detected_axes = channels.membrane_axes
        movie_name = movie_name_for_path(path)
        self._clear_result_layers()
        self._clear_input_layers()
        self._array = array
        self._input_path = path
        self._movie_layer_name = movie_name
        self._run_id += 1
        verdict = validate_seg_input(array.shape, self._detected_axes)
        # The movie's name is already the selected picker entry, so the line
        # states only what the picker cannot: shape, axes and channels. The
        # file itself is in the tooltip (owner request, 2026-10-30).
        self._input_label.setText(
            f"shape {tuple(int(v) for v in array.shape)}, "
            f"axes {self._detected_axes}; {channels.summary}"
        )
        self._input_label.setToolTip(str(path))
        # Recompute the default from the movie that was *just* assigned to
        # ``self._array`` above, discarding any custom range the operator had
        # typed for the previous movie -- a span valid for a 400-frame movie is
        # usually meaningless for a 90-frame one.
        self._reset_frame_range(verdict)
        self._axis_assertion.setVisible(verdict.requires_axis_assertion)
        self._axis_assertion.setChecked(
            verdict.kind is InputKind.TIME_SERIES
            and (time_axis_known or not verdict.requires_axis_assertion)
        )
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
        """Put the field back to this movie's default, sized to this movie.

        Signals are blocked so the intermediate text cannot drive a refresh
        against half-updated state; every caller ends with ``_refresh_range()``,
        which is what recomputes the resolved label, the memory envelope, and the
        gate from the new value.
        """
        if verdict is None and self._array is not None:
            verdict = validate_seg_input(self._array.shape, self._detected_axes)
        frames = verdict.frame_count if verdict is not None and verdict.accepted else 0
        self._range.blockSignals(True)
        self._range.setText(default_frame_range_text(frames))
        self._range.blockSignals(False)

    def _frame_range(self) -> FrameRange:
        """Resolve the typed range against the loaded stack."""
        if self._array is None:
            return parse_frame_range(self._range.text(), 0, 1, "SEG")
        verdict = validate_seg_input(self._array.shape, self._detected_axes)
        return parse_frame_range(
            self._range.text(), verdict.frame_count if verdict.accepted else 0, 1, "SEG"
        )

    def _selected_array(self, selected: FrameRange) -> np.ndarray:
        """The frames to hand the pipeline.

        Only a time series may be sliced. A single plane is one unit, and slicing
        its first axis would cut rows rather than frames. Colour images are
        rejected by the canonical portable SEG input gate.
        """
        verdict = validate_seg_input(self._array.shape, self._detected_axes)
        if verdict.kind is not InputKind.TIME_SERIES:
            return self._array
        return self._array[selected.as_slice()]

    def _refresh_range(self) -> None:
        """Size the memory envelope to the range, then gate.

        The preflight deliberately measures the *selected* frames rather than the
        whole movie: a range is the honest way to run a movie that would otherwise
        be refused, so measuring the whole thing would keep refusing it.

        ``_range_label`` appears only when the range is refused, with the reason;
        an accepted range is not restated under the selector (owner request,
        2026-10-30).
        """
        selected = self._frame_range()
        if self._array is None:
            self._range_label.clear()
            self._range_label.hide()
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._refresh_gate()
            return
        verdict = validate_seg_input(self._array.shape, self._detected_axes)
        if not selected.accepted:
            self._range_label.setText(f"<b>Frame range:</b> {selected.reason}")
            self._range_label.show()
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._refresh_gate()
            return
        time_series = verdict.kind is InputKind.TIME_SERIES
        # A single plane has no frames to choose between, so offering the field
        # there would imply a selection that cannot be made. Colour input is
        # rejected by the canonical SEG input contract before this point.
        self._range.setEnabled(time_series)
        self._range_label.clear()
        self._range_label.hide()
        self._memory = (
            memory_preflight("seg", selected.count, verdict.frame_shape)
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
            root = default_output_root("seg", movie_name)
        except Exception as exc:
            self._output_label.setText(f"Automatic output unavailable: {exc}")
            return
        self._output_label.setText(
            f"Automatic output for movie {movie_name!r}: {root}"
        )

    # ---------------------------------------------------------- checkpoint

    def _on_models_installed(self) -> None:
        """Some dock's Get models dialog installed models: load them here if they were missing."""
        if self._checkpoint_worker is None and (self._predictor is None or self._soma_predictor is None):
            self._on_pick_checkpoint()

    def _on_pick_checkpoint(self) -> None:
        self._errors.clear()
        self._start_checkpoint_load(
            automatic=True,
            source=f"canonical alias {SEG_DEFAULT_ALIAS}",
        )

    def _start_checkpoint_load(
        self,
        *,
        automatic: bool,
        source: str,
    ) -> None:
        if self._checkpoint_worker is not None:
            self._controls.set_status("The canonical SEG model is already loading.")
            return
        self._get_models.hide()
        self._checkpoint_load_id += 1
        load_id = self._checkpoint_load_id
        self._run_id += 1
        self._predictor = None
        self._soma_predictor = None
        self._checkpoint_path = None
        self._soma_checkpoint_path = None
        self._checkpoint_metadata = {}
        self._soma_checkpoint_metadata = {}
        self._checkpoint_trust = None
        self._banner.set_statements([])
        self._clear_result_layers()
        self._invalidate_result()
        self._pick_checkpoint.setEnabled(False)
        self._checkpoint_label.setText(
            f"<b>Model:</b> loading {SEG_DEFAULT_ALIAS} and "
            f"{SEG_SOMA_DEFAULT_ALIAS} from the verified cache..."
        )
        self._checkpoint_label.setToolTip(
            f"Shared registry aliases {SEG_DEFAULT_ALIAS}, {SEG_SOMA_DEFAULT_ALIAS}. "
            f"To install a missing model, {MODEL_INSTALL_INSTRUCTION}."
        )
        worker = as_thread_worker(load_seg_model_bundle_for_plugin)(
            device="cpu",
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
                current, automatic, source
            )
        )
        self._refresh_gate()
        worker.start()

    def _on_checkpoint_loaded(
        self,
        payload: SegModelBundleLoad,
        load_id: int,
        automatic: bool,
    ) -> None:
        if load_id != self._checkpoint_load_id:
            return
        statements = seg_provenance_statements(
            payload.membrane.path,
            payload.membrane.metadata,
            payload.membrane.promotion_record,
        )
        statements.append(
            ProvenanceStatement(
                "Soma model",
                "PROMOTED 2025 one-output artifact; sample-max normalization, "
                "threshold 0.25, historical component filtering",
            )
        )
        self._banner.set_statements(statements)
        if not payload.membrane.contract.accepted:
            self._errors.show_message(payload.membrane.contract.reason)
            self._predictor = None
            return
        if not payload.soma.contract.accepted:
            self._errors.show_message(payload.soma.contract.reason)
            self._predictor = None
            self._soma_predictor = None
            return
        self._predictor = payload.membrane.predictor
        self._soma_predictor = payload.soma.predictor
        self._checkpoint_path = payload.membrane.path
        self._soma_checkpoint_path = payload.soma.path
        self._checkpoint_metadata = dict(payload.membrane.metadata)
        self._soma_checkpoint_metadata = dict(payload.soma.metadata)
        self._checkpoint_trust = TrustDecision(
            True,
            "registry_pinned_safetensors",
            "Artifact and embedded manifest match the shared content-addressed registry",
        )
        # No pointer at the provenance rows: they stay under Advanced
        # configuration (owner request, 2026-10-30).
        self._checkpoint_label.setText(
            f"<b>Model:</b> {SEG_DEFAULT_ALIAS} and {SEG_SOMA_DEFAULT_ALIAS} "
            "(canonical SEG models, verified local cache)"
        )
        self._checkpoint_label.setToolTip(
            f"Membrane: {payload.membrane.path}\nSoma: {payload.soma.path}"
        )
        self._run_id += 1
        self._clear_result_layers()
        self._invalidate_result()

    def _on_checkpoint_load_error(self, exc: BaseException, load_id: int) -> None:
        if load_id != self._checkpoint_load_id:
            return
        self._predictor = None
        self._soma_predictor = None
        self._checkpoint_path = None
        self._soma_checkpoint_path = None
        self._checkpoint_metadata = {}
        self._soma_checkpoint_metadata = {}
        self._checkpoint_trust = None
        self._checkpoint_label.setText(
            f"<b>Model unavailable:</b> {SEG_DEFAULT_ALIAS} and {SEG_SOMA_DEFAULT_ALIAS} are "
            f"not installed. To install them, {MODEL_INSTALL_INSTRUCTION_HTML}."
        )
        self._get_models.show()
        self._checkpoint_label.setToolTip(MODEL_INSTALL_INSTRUCTION)
        self._errors.show_message(f"{exc}\n\n{MODEL_INSTALL_STEPS}")

    def _on_checkpoint_load_finished(
        self,
        load_id: int,
        automatic: bool,
        source: str,
    ) -> None:
        if load_id != self._checkpoint_load_id:
            return
        self._checkpoint_worker = None
        self._pick_checkpoint.setEnabled(True)
        self._refresh_gate()
        if self._predictor is not None and self._soma_predictor is not None:
            # The model line already names the canonical models, so the status
            # does not repeat them (owner request, 2026-10-30).
            self._controls.set_status(
                "Ready for inference."
                if automatic
                else f"Model loaded: {source}. Ready for inference."
            )

    # ---------------------------------------------------------------- gate

    def _on_device_resolved(self) -> None:
        """Another device was chosen, or the check of the card ended. SEG moves its models at run time."""
        self._refresh_gate()

    def _refresh_device_lock(self) -> None:
        """The device is read once per run and per load, so it cannot change under either."""
        self._device.setEnabled(self._worker is None and self._checkpoint_worker is None)

    def _refresh_gate(self) -> None:
        self._refresh_device_lock()
        reason = ""
        if self._array is None:
            reason = "Load a movie to continue."
        else:
            verdict = validate_seg_input(self._array.shape, self._detected_axes)
            if not verdict.accepted:
                reason = verdict.reason
            elif verdict.requires_axis_assertion and not self._axis_assertion.isChecked():
                reason = "Confirm that the third axis is time before running."
            elif not self._frame_range().accepted:
                reason = self._frame_range().reason
            elif self._frame_range().count < 2:
                reason = "SEG + TRACK requires at least two selected frames."
            elif self._device.blocked_reason():
                reason = self._device.blocked_reason()
            elif self._checkpoint_worker is not None:
                reason = "Loading the canonical SEG safetensors model in the background..."
            elif self._predictor is None:
                reason = (
                    f"Canonical membrane model {SEG_DEFAULT_ALIAS} is not installed; "
                    f"{MODEL_INSTALL_INSTRUCTION}."
                )
            elif self._soma_predictor is None:
                reason = (
                    f"Canonical soma model {SEG_SOMA_DEFAULT_ALIAS} is not installed; "
                    f"{MODEL_INSTALL_INSTRUCTION}."
                )
            elif self._memory is not None and self._memory.verdict is MemoryVerdict.REFUSE:
                reason = self._memory.message
        self._controls.set_blocked(reason)

    def _settings_signature(self) -> Tuple[Any, ...]:
        """The one adjustable post-processing setting; mask and skeleton are always made."""
        return (round(float(self._threshold.value()), 6),)

    def _seg_cache_signature(
        self, selected: FrameRange, device: Optional[str] = None
    ) -> Tuple[Any, ...]:
        """Identity of every input that can change the SEG boundary.

        ``device`` is the device of the run the signature describes; without
        one, the device a run started now would use.
        """
        if device is None:
            device = self._device.load_device()
        def artifact_identity(
            path: Optional[Path],
            metadata: Dict[str, Any],
            predictor: Optional[Any],
        ) -> Tuple[Any, ...]:
            return (
                None if path is None else str(path.resolve()),
                id(predictor),
                tuple(sorted(
                    (str(key), repr(value)) for key, value in metadata.items()
                )),
            )

        return (
            id(self._array),
            None if self._input_path is None else str(self._input_path.resolve()),
            tuple(int(value) for value in np.shape(self._array)),
            str(np.asarray(self._array).dtype),
            int(selected.start),
            int(selected.stop),
            self._settings_signature(),
            device,
            (SEG_PATCH_SIZE, SEG_PATCH_SIZE),
            (SEG_MARGIN, SEG_MARGIN),
            (SEG_COEFFICIENT, SEG_COEFFICIENT),
            SEG_BATCH_SIZE,
            artifact_identity(
                self._checkpoint_path,
                self._checkpoint_metadata,
                self._predictor,
            ),
            artifact_identity(
                self._soma_checkpoint_path,
                self._soma_checkpoint_metadata,
                self._soma_predictor,
            ),
        )

    def _set_result_actions_visible(self, visible: bool) -> None:
        self._recompute.setVisible(bool(visible))
        self._save.setVisible(bool(visible))

    def _invalidate_result(self) -> None:
        self._result = None
        self._result_range = None
        self._result_settings = None
        self._seg_result_signature = None
        self._pending_signature = None
        self._track_result = None
        self._save.setEnabled(False)
        self._recompute.setEnabled(False)
        self._set_result_actions_visible(False)
        # A new movie or model makes the last run's stage summary stale.
        for row in self._stage_rows():
            row.hide()
        _qt.set_line(self._summary, None)
        _qt.set_line(self._saved_note, None)

    # ----------------------------------------------------------------- run

    def _on_run(self) -> None:
        if self._array is None or self._predictor is None or self._soma_predictor is None:
            return
        selected = self._frame_range()
        if not selected.accepted:
            self._errors.show_message(selected.reason)
            return
        if selected.count < 2:
            self._errors.show_message("SEG + TRACK requires at least two selected frames.")
            return
        if self._memory is not None and self._memory.verdict is MemoryVerdict.WARN:
            if not _qt.confirm(self, "Large run", self._memory.message):
                return
        self._errors.clear()
        self._device.withdraw_cpu_retry()
        # Read once: the worker, the cache signature and the manifest all get this value.
        choice = self._device.choice()
        if choice.device is None:
            self._errors.show_message(choice.reason)
            return
        device = choice.device
        automatic_output: Optional[Path] = None
        if self._auto_save.isChecked() and self._input_path is not None:
            try:
                automatic_output = default_output_dir(
                    "seg",
                    self._movie_layer_name or movie_name_for_path(self._input_path),
                )
            except Exception as exc:
                self._errors.show_exception(exc)
                return
        self._token = CancellationToken()
        self._run_id += 1
        run_id = self._run_id
        self._pending_range = selected
        self._pending_device = device
        signature = self._seg_cache_signature(selected, device)
        reusable_seg = (
            self._result
            if self._result is not None and signature == self._seg_result_signature
            else None
        )
        self._clear_track_layers()
        self._pending_signature = signature
        self._automatic_output = (
            (run_id, automatic_output) if automatic_output is not None else None
        )
        _qt.set_line(self._summary, None)  # the previous run's summary and save line
        _qt.set_line(self._saved_note, None)
        self._controls.set_running(True)
        self._device.setEnabled(False)
        for row in self._stage_rows():
            row.show()
        self._seg_stage_progress.setValue(0)
        self._track_stage_progress.setValue(0)
        self._seg_stage_status.setText(
            "<b>SEG:</b> checking compatible cached result."
            if reusable_seg is not None else "<b>SEG:</b> running promoted models."
        )
        self._track_stage_status.setText("<b>TRACK:</b> waiting for SEG.")
        threshold = float(self._threshold.value())
        # Only selected frames reach the canonical owner API. Its release
        # profile fixes divide-by-255 preprocessing and one margin-40 tiling
        # contract for every movie; the widget supplies no alternate margin.
        # Preceding membrane frames are passed separately only as dormant soma
        # state context. The worker evaluates them backwards only when an empty
        # first selected soma frame requires the historical prior-mask fallback.
        verdict = validate_seg_input(self._array.shape, self._detected_axes)
        worker = as_thread_worker(seg_track_inference_steps)(
            array=self._selected_array(selected),
            frame_offset=selected.start,
            frames_available=verdict.frame_count,
            predictor=self._predictor,
            soma_predictor=self._soma_predictor,
            sequence_id=self._movie_layer_name or "movie",
            source_uri=None if self._input_path is None else str(self._input_path),
            soma_history=(
                self._array[: selected.start]
                if reusable_seg is None and selected.start else None
            ),
            reusable_seg=reusable_seg,
            run_id=run_id,
            device=device,
            threshold=threshold,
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

    def _on_progress(self, event: SegTrackProgress) -> None:
        record = event.record
        self._controls.set_progress(record.completed, record.total, record.message)
        if event.stage == "SEG":
            self._seg_stage_progress.setRange(0, max(int(record.total), 1))
            self._seg_stage_progress.setValue(int(record.completed))
            self._seg_stage_status.setText(f"<b>SEG:</b> {record.message}")
            if event.seg_result is not None:
                self._accept_seg_result(event.seg_result, reused=event.seg_reused)
                self._track_stage_status.setText("<b>TRACK:</b> starting topology.")
        elif event.stage == "TRACK":
            self._track_stage_progress.setRange(0, max(int(record.total), 1))
            self._track_stage_progress.setValue(int(record.completed))
            self._track_stage_status.setText(f"<b>TRACK:</b> {record.message}")

    def _accept_seg_result(
        self,
        result: SegRunResult,
        *,
        reused: bool = False,
        final: bool = False,
    ) -> None:
        if result.run_id != self._run_id:
            return  # a stale worker must never overwrite a newer run
        self._result = result
        self._result_range = self._pending_range
        self._result_device = self._pending_device
        self._result_settings = self._settings_signature()
        self._seg_result_signature = self._pending_signature
        self._track_result = None
        self._show_result(result)
        self._set_result_actions_visible(True)
        self._recompute.setEnabled(True)
        self._save.setEnabled(False)
        if (
            not reused
            and self._automatic_output is not None
            and self._automatic_output[0] == result.run_id
        ):
            self._start_save(self._automatic_output[1], result.run_id, automatic=True)
        else:
            self._save.setEnabled(True)
        if final:
            # The summary and the save line are the dock's last two lines, as in TOT.
            _qt.set_line(self._summary, f"Done — {self._result_summary(result)}")
            self._controls.set_status("Ready for inference.")

    def _on_returned(self, result: Any) -> None:
        # Retain the former callback contract for direct callers.
        if isinstance(result, SegRunResult):
            self._accept_seg_result(result, final=True)
            return
        if not isinstance(result, SegTrackRunResult) or result.run_id != self._run_id:
            return
        if self._result is None:
            self._accept_seg_result(result.seg_result, reused=result.seg_reused)
        self._track_result = result.track_result
        self._show_track_result(result.semantic_skeleton, result.track_result)
        self._save_track_tables()
        tip_count = int(result.track_result.track_table("tip").shape[0])
        basis_count = int(result.track_result.track_table("basis").shape[0])
        self._track_stage_status.setText(
            f"<b>TRACK:</b> complete — {tip_count} tip and {basis_count} basis observations."
        )
        _qt.set_line(
            self._summary,
            f"Done — {self._result_summary(result.seg_result)} "
            f"TRACK added {tip_count} tip and {basis_count} basis observations.",
        )
        self._controls.set_status("Ready for inference.")

    def _result_summary(self, result: SegRunResult) -> str:
        planes = int(result.probability.shape[0])
        outputs = "membrane and soma" if result.soma_probability is not None else "membrane"
        if self._result_range is None:
            return f"{outputs}, {planes} frames."
        return (
            f"{outputs}, {planes} frames, source frames "
            f"{self._result_range.start}–{self._result_range.stop}."
        )

    def _on_errored(self, exc: BaseException) -> None:
        from branch.seg.inference import SegInferenceCancelled
        from branch.track import TrackCancelled

        exc = worker_error(exc)
        cause = exc.cause if isinstance(exc, SegTrackStageError) else exc
        if isinstance(cause, (SegInferenceCancelled, TrackCancelled)) or self._token.cancelled:
            self._on_aborted()
            return
        if isinstance(exc, SegTrackStageError):
            self._errors.show_message(str(exc))
            if exc.stage == "SEG":
                self._seg_stage_status.setText(f"<b>SEG failed:</b> {cause}")
                self._track_stage_status.setText("<b>TRACK:</b> not run because SEG failed.")
                self._controls.reset("SEG failed — TRACK was not run.")
                self._offer_cpu_retry()  # TRACK computes on the CPU: only a SEG failure can be the card's
            else:
                self._track_stage_status.setText(f"<b>TRACK failed:</b> {cause}")
                self._controls.reset("TRACK failed — the valid SEG result remains visible.")
            return
        self._errors.show_exception(exc)
        self._controls.reset("SEG + TRACK failed.")
        self._offer_cpu_retry()

    def _offer_cpu_retry(self) -> None:
        """After a run that failed on the GPU, offer the same run on the CPU."""
        if self._pending_device == "cuda":
            self._device.offer_cpu_retry()

    def _on_aborted(self) -> None:
        self._controls.reset("Cancelled — no incomplete TRACK result was added.")

    def _on_finished(self) -> None:
        self._controls.set_running(False)
        self._worker = None
        self._refresh_device_lock()
        self._release_device()

    def _release_device(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # reclaims unreferenced blocks only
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
            array.astype(np.uint8),
            name=name,
            visible=True,
            opacity=0.75,
            metadata={
                "branch_role": role,
                "source_movie": self._movie_layer_name or "movie",
            },
            **kwargs,
        )

    def _add_tracks_layer(self, name: str, table: np.ndarray, role: str) -> Any:
        if self._viewer is None:
            return None
        if name in self._viewer.layers:
            del self._viewer.layers[name]
        return self._viewer.add_tracks(
            np.asarray(table, dtype=np.float64),
            name=name,
            metadata={
                "branch_role": role,
                "source_movie": self._movie_layer_name or "movie",
            },
        )

    def _result_offset(self) -> int:
        """First source frame the visible result describes."""
        return 0 if self._result_range is None else int(self._result_range.start)

    def _result_layer_name(self, result_name: str) -> str:
        movie_name = self._movie_layer_name or "movie"
        return f"{movie_name} — SEG {result_name}"

    def _track_layer_name(self, result_name: str) -> str:
        movie_name = self._movie_layer_name or "movie"
        return f"{movie_name} — TRACK {result_name}"

    def _clear_result_layers(self) -> None:
        names = self._owned_result_layer_names | {
            "seg_probability", "seg_binary", "seg_skeleton",
            "seg_soma_probability", "seg_soma_mask",
            "track_semantic_skeleton", "track_tip_trajectories",
            "track_basis_trajectories",
        }
        if self._viewer is not None:
            for name in names:
                if name in self._viewer.layers:
                    del self._viewer.layers[name]
        self._owned_result_layer_names.clear()

    def _clear_track_layers(self) -> None:
        names = {
            name for name in self._owned_result_layer_names
            if " — TRACK " in name
        } | {
            "track_semantic_skeleton", "track_tip_trajectories",
            "track_basis_trajectories",
        }
        if self._viewer is not None:
            for name in names:
                if name in self._viewer.layers:
                    del self._viewer.layers[name]
        self._owned_result_layer_names.difference_update(names)
        self._track_result = None

    def _activate_output_mask(self, layer: Any) -> None:
        if self._viewer is None or layer is None:
            return
        layer.visible = True
        try:
            self._viewer.layers.selection.active = layer
        except (AttributeError, RuntimeError):
            pass
        try:
            # Step to the first frame the result covers, which is frame 0 only
            # when the run covered the whole movie.
            self._viewer.dims.set_current_step(0, self._result_offset())
        except (AttributeError, IndexError, RuntimeError, ValueError):
            pass

    def _show_result(self, result: SegRunResult) -> None:
        self._clear_result_layers()
        # SEG exposes no frame interval, so the time scale is 1 frame per plane;
        # the offset is what puts a partial run under the frames it describes.
        translate = plane_translate((1.0, 1.0, 1.0), self._result_offset())
        probability_name = self._result_layer_name("probability")
        self._add_image_layer(
            probability_name, result.probability,
            colormap="magma", contrast_limits=(0.0, 1.0),
            visible=result.binary is None,
            translate=translate,
            metadata={
                "branch_role": "probability_map",
                "source_movie": self._movie_layer_name or "movie",
                "first_source_frame": self._result_offset(),
            },
        )
        self._owned_result_layer_names.add(probability_name)
        mask_layer = None
        if result.binary is not None:
            mask_name = self._result_layer_name("mask")
            mask_layer = self._add_labels_layer(
                mask_name, result.binary, "output_mask", translate=translate
            )
            self._owned_result_layer_names.add(mask_name)
        if result.skeleton is not None:
            skeleton_name = self._result_layer_name("skeleton")
            self._add_labels_layer(
                skeleton_name, result.skeleton, "skeleton", translate=translate
            )
            self._owned_result_layer_names.add(skeleton_name)
        if (result.soma_probability is None) != (result.soma_mask is None):
            raise ValueError(
                "Canonical soma display requires both raw probability and postprocessed mask"
            )
        if result.soma_probability is not None:
            if result.soma_probability.shape != result.probability.shape:
                raise ValueError(
                    "Soma result is not aligned with the membrane result: "
                    f"{result.soma_probability.shape} versus {result.probability.shape}"
                )
            soma_probability_name = self._result_layer_name("soma probability (raw)")
            self._add_image_layer(
                soma_probability_name,
                result.soma_probability,
                colormap="magma",
                contrast_limits=(0.0, 1.0),
                visible=False,
                translate=translate,
                metadata={
                    "branch_role": "soma_probability_raw",
                    "source_movie": self._movie_layer_name or "movie",
                    "first_source_frame": self._result_offset(),
                    "production_alias": SEG_SOMA_DEFAULT_ALIAS,
                },
            )
            self._owned_result_layer_names.add(soma_probability_name)
            soma_mask_name = self._result_layer_name("soma mask (historical)")
            # Label value 2, not 1: napari colours labels by value, so the soma
            # mask would otherwise share the membrane mask's colour (owner
            # request, 2026-10-30). The saved soma mask is unchanged.
            self._add_labels_layer(
                soma_mask_name,
                np.asarray(result.soma_mask).astype(np.uint8) * np.uint8(SOMA_LABEL_VALUE),
                "soma_mask_historical",
                translate=translate,
            )
            self._owned_result_layer_names.add(soma_mask_name)
        self._activate_output_mask(mask_layer)

    def _show_track_result(self, semantic: np.ndarray, result: Any) -> None:
        translate = plane_translate((1.0, 1.0, 1.0), self._result_offset())
        semantic_name = self._track_layer_name("semantic skeleton")
        self._add_labels_layer(
            semantic_name,
            semantic,
            "track_semantic_skeleton",
            translate=translate,
        )
        self._owned_result_layer_names.add(semantic_name)
        frame_indices = getattr(getattr(result, "metadata", None), "frame_indices", None)
        for kind, label in (("tip", "tip trajectories"), ("basis", "basis trajectories")):
            name = self._track_layer_name(label)
            # TRACK frames are local; the tracks layer has no translate, so the
            # frame column becomes the absolute source frame.
            table = absolute_track_table(
                result.track_table(kind), frame_indices, self._result_offset()
            )
            self._add_tracks_layer(
                name,
                table,
                f"track_{kind}_trajectories",
            )
            self._owned_result_layer_names.add(name)

    # ------------------------------------------------------- post-processing

    def _on_postprocessing_changed(self) -> None:
        if self._result is None:
            return
        # Controls no longer describe what is on screen, so saving is unsafe.
        self._save.setEnabled(
            self._save_worker is None and self._settings_signature() == self._result_settings
        )
        if self._settings_signature() != self._result_settings:
            self._controls.set_status(
                "Controls changed — recompute the mask before saving."
            )

    def _on_recompute(self) -> None:
        """Re-threshold the cached probability. No model rerun; threshold does not affect logits."""
        if self._result is None:
            return
        from branch.seg.inference import postprocess_probability

        self._errors.clear()
        try:
            # TRACK needs both the mask and the skeleton, so both are always made.
            threshold = float(self._threshold.value())
            binary = postprocess_probability(self._result.probability, threshold)
            skeleton = postprocess_probability(
                self._result.probability, threshold, skeletonize=True
            )
        except (ValueError, RuntimeError) as exc:
            self._errors.show_exception(exc)
            return
        self._result = SegRunResult(
            self._result.probability,
            binary,
            skeleton,
            self._result.input_shape,
            self._result.run_id,
            self._result.soma_probability,
            self._result.soma_mask,
        )
        self._result_settings = self._settings_signature()
        if self._result_range is not None:
            self._seg_result_signature = self._seg_cache_signature(
                self._result_range, self._result_device
            )
        self._track_result = None
        self._show_result(self._result)
        self._save.setEnabled(self._save_worker is None)
        # The visible result is no longer the one saved: the recompute replaces
        # the summary and the save line goes.
        _qt.set_line(self._summary, "Mask recomputed from the cached probability.")
        _qt.set_line(self._saved_note, None)

    # ---------------------------------------------------------------- save

    def _on_save(self) -> None:
        if (
            self._result is None
            or self._input_path is None
            or self._checkpoint_path is None
            or self._soma_checkpoint_path is None
        ):
            return
        if self._settings_signature() != self._result_settings:
            self._errors.show_message("Recompute before saving: the controls do not match the result.")
            return
        self._errors.clear()
        try:
            suggested = default_output_dir(
                "seg",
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
        if (
            self._result is None
            or self._input_path is None
            or self._checkpoint_path is None
            or self._soma_checkpoint_path is None
        ):
            return
        if self._save_worker is not None:
            self._controls.set_status("A save is already in progress.")
            return
        verdict = validate_seg_input(self._array.shape, self._detected_axes)
        assertion = AxisAssertion(
            bool(self._axis_assertion.isChecked()), self._detected_axes, verdict.frame_count
        ) if verdict.kind is InputKind.TIME_SERIES else None
        worker = as_thread_worker(save_seg_run)(
            frame_range=self._result_range,
            result=self._result,
            output_directory=destination,
            input_path=self._input_path,
            checkpoint_path=self._checkpoint_path,
            checkpoint_metadata=self._checkpoint_metadata,
            device=self._result_device or self._device.load_device(),
            patch_size=(SEG_PATCH_SIZE, SEG_PATCH_SIZE),
            margin=(SEG_MARGIN, SEG_MARGIN),
            coefficient=(SEG_COEFFICIENT, SEG_COEFFICIENT),
            batch_size=SEG_BATCH_SIZE,
            threshold=float(self._threshold.value()),
            skeletonize=True,
            axis_assertion=assertion,
            memory=self._memory,
            overwrite=False,
            trust=self._checkpoint_trust,
            soma_checkpoint_path=self._soma_checkpoint_path,
            soma_checkpoint_metadata=self._soma_checkpoint_metadata,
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
        self._saved_run = (run_id, Path(written))
        self._save_track_tables()

    def _save_track_tables(self) -> None:
        """Write the trajectories beside the SEG files of this run, once both exist.

        The SEG files are saved when SEG ends and TRACK ends later, or the other
        way round for a copy saved by hand, so this is called from both places
        and acts only when the run has a saved folder and a TRACK result. The
        tables are small; writing them does not need a worker.
        """
        if self._track_result is None or self._saved_run is None:
            return
        run_id, folder = self._saved_run
        if run_id != self._run_id:
            return
        target = Path(folder) / SEG_TRACK_TABLES_FOLDER
        if target.exists():
            return
        try:
            save_track_tables(
                track_result=self._track_result,
                output_directory=target,
                frame_offset=self._result_offset(),
            )
        except Exception as exc:
            self._errors.show_exception(exc)
            return
        _qt.set_line(
            self._saved_note,
            f"{self._saved_note.text()} Trajectories in its subfolder "
            f"{SEG_TRACK_TABLES_FOLDER} (pixels and frames, not calibrated).",
        )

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
