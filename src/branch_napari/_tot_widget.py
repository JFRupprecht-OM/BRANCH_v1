"""BRANCH.TOT dock widget: SEG, TRACK, BUD and AGE on one movie, drawn as Movie S9.

The overall-dynamics picture of supplementary Movie S9 (repository id
``S10_ClassIV_overall_dynamics``) for any movie, from the canonical models in one
run (owner request, 2026-10-30): the grey membrane, the local branch age in
viridis on the SEG membrane mask, the tracked branch bases as orange diamonds,
the tracked tips as their white numeric track ids, and the BUD events as magenta
outlines held for five frames (three opaque, two fading).

Four tick boxes choose the stages. TRACK and AGE need SEG (TRACK tracks its
skeleton; AGE is drawn on its membrane mask), so ticking either ticks and locks
SEG, and SEG runs once for all of them. The default interval is ``0-96``: 97
frames, enough for AGE's 64-frame window. Every stage runs through the same
worker generator as its own dock (:func:`branch_napari._worker.tot_inference_steps`),
and the picture is drawn by :mod:`branch.presentation.overall_dynamics`, the
supplementary-movie compositor itself.

Saving the results is a choice of the default view, on by default, with the
disk space it would take under it; the RAM estimate sits just above it (owner
requests, 2026-10-30). A save holds the picture, TRACK's tip and basis
trajectories, BUD's new-branch events and the run manifest.

What this dock deliberately does not do: choose alternative models (canonical
only), reuse a cached SEG result, offer a "First frame index" (one frame base,
the range's first frame, serves every stage and the manifest), or save the
dense stage results, the probabilities, masks and age map (their own docks do).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import _qt
from ._core import register_models_listener
from ._core import (
    AGE_COLORMAP_NAME,
    AGE_TEMPORAL_HISTORY,
    TOT_DEFAULT_FRAME_WINDOW,
    TOT_STAGES,
    AxisAssertion,
    DiskEstimate,
    FrameRange,
    MemoryEstimate,
    MemoryVerdict,
    absolute_track_table,
    age_translate,
    available_devices,
    available_disk_bytes,
    default_frame_range_text,
    default_output_dir,
    default_output_root,
    disk_alert,
    layer_scale,
    membrane_mean_age,
    memory_preflight,
    movie_name_for_path,
    parse_frame_range,
    percentile_contrast_limits,
    plane_translate,
    tot_disk_estimate,
    tot_frame_floor,
    tot_stage_set,
    transition_translate,
    validate_tot_input,
)
from ._examples import (
    TOT_EXAMPLE_MOVIE_DIRECTORY,
    list_age_example_clips,
    resolve_tot_example,
    seg_training_warning_for,
)
from ._movie import add_movie_channel_layers, load_movie_channels
from ._worker import (
    AGE_DEFAULT_ALIAS,
    BUD_DEFAULT_ALIAS,
    MODEL_INSTALL_INSTRUCTION,
    MODEL_INSTALL_INSTRUCTION_HTML,
    MODEL_INSTALL_STEPS,
    SEG_DEFAULT_ALIAS,
    SEG_SOMA_DEFAULT_ALIAS,
    CancellationToken,
    TotInferenceCancelled,
    TotModelLoad,
    TotProgress,
    TotRunResult,
    as_thread_worker,
    worker_error,
    load_tot_models_for_plugin,
    save_tot_run,
    tot_inference_steps,
)

#: Highest exact age; the numeric age map's display range is the class axis.
MAX_AGE_FRAMES = AGE_TEMPORAL_HISTORY - 1

#: Label value of the hidden soma layer, apart from the membrane mask's 1.
SOMA_LABEL_VALUE = 2

#: One definition, shown on both the range label and the range selector.
TOT_RANGE_TOOLTIP = (
    "Frames to process. Time interval processes the inclusive zero-based span typed beside "
    "it, such as 0-96; Entire movie processes every frame. SEG, TRACK, BUD and AGE run on the "
    f"same frames. AGE needs at least {AGE_TEMPORAL_HISTORY} frames, and its picture starts at "
    f"the {AGE_TEMPORAL_HISTORY}th frame of the range. A newly loaded movie starts on its first "
    f"{TOT_DEFAULT_FRAME_WINDOW} frames (0-{TOT_DEFAULT_FRAME_WINDOW - 1}). TRACK numbers tips "
    "from the range's first frame and scales its costs over the range, so only Entire movie "
    "is guaranteed to show the tip ids of supplementary movie S9."
)

#: The definition of the stage row, on its name and on the row.
TOT_STAGES_TOOLTIP = (
    "The stages to run. SEG segments the membrane and soma; TRACK tracks branch bases and "
    "tips on SEG's skeleton; BUD detects new branches; AGE estimates the local branch age. "
    "TRACK and AGE need SEG, which then runs once for all of them."
)

_STAGE_TOOLTIPS = {
    "SEG": "Segment the membrane with seg-default and the soma with seg-soma-default.",
    "TRACK": (
        "Track branch bases (orange diamonds) and tips (white numeric track ids) on SEG's "
        "skeleton. TRACK loads no model."
    ),
    "BUD": "Detect new branches with bud-default (magenta outlines, shown for five frames).",
    "AGE": (
        f"Estimate the local branch age with age-default (viridis on the SEG membrane mask). "
        f"Needs at least {AGE_TEMPORAL_HISTORY} frames."
    ),
}

_SEG_REQUIRED_TOOLTIP = (
    "Required while TRACK or AGE is ticked: TRACK tracks SEG's skeleton and AGE is drawn on "
    "SEG's membrane mask. SEG runs once for all of them."
)

#: The save box's definition; the resolved folder is appended once a movie is loaded.
_AUTO_SAVE_TOOLTIP = (
    "Publish the results of each successful run to the automatic output folder, named after "
    "the movie (see Advanced configuration): the picture (overall_dynamics.tif, a losslessly "
    "compressed TIFF in the supplementary-movie format), TRACK's tip and basis trajectories "
    "(tip_trajectories.npz, basis_trajectories.npz), BUD's new-branch events (events.json), "
    "and the run manifest. Untick for display-only work; Export the current plane... and "
    "Save output copy... then appear after a run."
)

#: The models each stage group needs, named on the Model line when missing.
_STAGE_ALIASES = {
    "SEG": (SEG_DEFAULT_ALIAS, SEG_SOMA_DEFAULT_ALIAS),
    "BUD": (BUD_DEFAULT_ALIAS,),
    "AGE": (AGE_DEFAULT_ALIAS,),
}

#: The Models line: the four canonical models by name, nothing more (owner, 2026-10-30).
_MODELS_LINE = (
    f"<b>Models:</b> {SEG_DEFAULT_ALIAS}, {SEG_SOMA_DEFAULT_ALIAS}, {BUD_DEFAULT_ALIAS} and "
    f"{AGE_DEFAULT_ALIAS}"
)

#: Left indent of the disk alert, so it lines up with the save box's text.
_DISK_NOTE_INDENT = 22

#: The disk alert's colour, the orange of the RAM line's warnings.
_DISK_ALERT_STYLE = "color: #b35c00;"

#: The picture is the last step of every run.
_RENDER = "RENDER"


def _counted(count: int, noun: str) -> str:
    """``1 event``, ``3 events``."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"

#: The gate's reason while a run is alive (one run at a time, owner decision D58).
_RUNNING_REASON = "TOT inference is running."


class TotInferenceWidget(_qt.QWidget):
    """Run SEG, TRACK, BUD and AGE on one movie and show the Movie S9 picture."""

    def __init__(self, napari_viewer: Any = None, *, autoload_defaults: bool = True) -> None:
        super().__init__()
        self._viewer = napari_viewer
        self._token = CancellationToken()
        self._worker: Optional[Any] = None
        self._models_worker: Optional[Any] = None
        self._save_worker: Optional[Any] = None
        self._models_load_id = 0
        self._run_id = 0
        self._run_settled = True
        self._frames: Optional[np.ndarray] = None
        self._detected_axes: Optional[str] = None
        self._input_path: Optional[Path] = None
        self._input_sha256: Optional[Tuple[Path, str]] = None
        self._movie_layer_name: Optional[str] = None
        self._input_layer_names: set[str] = set()
        self._owned_result_layer_names: set[str] = set()
        self._clips: List[Any] = []
        self._models: Optional[TotModelLoad] = None
        self._result: Optional[TotRunResult] = None
        self._result_range: Optional[FrameRange] = None
        self._pending_range: Optional[FrameRange] = None
        self._pending_stages: Tuple[str, ...] = ()
        # The device of the run in flight and of the visible result, read once at run
        # start, and a run that waits for the models to reload (CPU retry).
        self._pending_device: Optional[str] = None
        self._result_device: Optional[str] = None
        self._run_after_load = False
        self._stage_state: Dict[str, str] = {}
        self._memory: Optional[MemoryEstimate] = None
        self._disk: Optional[DiskEstimate] = None
        self._output_root: Optional[Path] = None
        self._output_problem: Optional[str] = None
        self._automatic_output: Optional[Tuple[int, Path]] = None
        self._last_output_path: Optional[Path] = None
        self._build()
        if autoload_defaults:
            # Add the default movie layer before the dock constructor returns;
            # model loading remains asynchronous.
            self._load_default_example()
            _qt.QTimer.singleShot(0, self._load_default_models)

    # ---------------------------------------------------------------- build

    def _build(self) -> None:
        layout = _qt.QVBoxLayout()
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(5)

        # Movie: the catalog picker and a file browser on one row, then what
        # was loaded (shape, axes and channels; the file is in the tooltip).
        self._clip_selector = _qt.QComboBox()
        self._clip_selector.currentIndexChanged.connect(self._on_clip_selected)
        self._pick_movie = _qt.QPushButton("Browse…")
        self._pick_movie.setToolTip("Load any other grayscale movie TIFF.")
        self._pick_movie.clicked.connect(self._on_pick_movie)
        layout.addLayout(_qt.movie_picker_row(
            self._clip_selector,
            self._pick_movie,
            "The real movies of the catalog, the AGE evaluation corpus; the default is the "
            "source of supplementary movie S9 (CIV06). Browse… opens any other movie TIFF.",
        ))
        self._input_label = _qt.note_label("No movie loaded.")
        layout.addWidget(self._input_label)

        self._axis_assertion = _qt.QCheckBox("The third axis is time (not Z)")
        self._axis_assertion.setToolTip(
            "Confirm that the stack's first axis is time; TIFF shape alone cannot distinguish it "
            "from depth, and every packaged real movie declares ZYX."
        )
        self._axis_assertion.stateChanged.connect(lambda _: self._refresh_gate())
        layout.addWidget(self._axis_assertion)

        # Stages and frames: what runs, on which frames, and the memory it needs.
        standard_form = _qt.compact_form_layout()
        self._stage_boxes: Dict[str, Any] = {}
        stage_widget = _qt.QWidget()
        stage_grid = _qt.QGridLayout()
        stage_grid.setContentsMargins(0, 0, 0, 0)
        stage_grid.setHorizontalSpacing(12)
        stage_grid.setVerticalSpacing(2)
        for index, stage in enumerate(TOT_STAGES):
            box = _qt.QCheckBox(stage)
            box.setChecked(True)
            box.setToolTip(_STAGE_TOOLTIPS[stage])
            stage_grid.addWidget(box, index // 2, index % 2)
            self._stage_boxes[stage] = box
        # An empty third column takes the spare width, so the two columns of
        # boxes stay together on the left at any dock width.
        stage_grid.setColumnStretch(2, 1)
        stage_widget.setLayout(stage_grid)
        _qt.add_form_row(standard_form, "Stages", stage_widget, TOT_STAGES_TOOLTIP)
        self._range = _qt.FrameRangeSelector(
            default_frame_range_text(
                0, AGE_TEMPORAL_HISTORY, window=TOT_DEFAULT_FRAME_WINDOW
            ),
            TOT_RANGE_TOOLTIP,
        )
        self._range.changed.connect(self._on_range_changed)
        _qt.add_form_row(standard_form, "Frame range", self._range, TOT_RANGE_TOOLTIP)
        layout.addLayout(standard_form)
        # Shown only when the range is refused, with the reason.
        self._range_label = _qt.wrapped_label()
        self._range_label.setToolTip("Why the frame range above cannot be processed.")
        self._range_label.hide()
        layout.addWidget(self._range_label)
        self._memory_notice = _qt.MemoryNotice()
        layout.addWidget(self._memory_notice)
        # Saving the results is a choice of the default view, on by default,
        # placed under Advanced configuration with the other output actions
        # (owner requests, 2026-10-30). What a save writes is in the box's tooltip;
        # the line under the box appears, in orange, only when a save becomes
        # comparable to the free space on the output disk. The folder is named in
        # the tooltip and under Advanced configuration.
        self._auto_save = _qt.QCheckBox("Save the results automatically")
        self._auto_save.setToolTip(_AUTO_SAVE_TOOLTIP)
        self._auto_save.setChecked(True)
        # Under the box rather than beside it: side by side, a narrow dock
        # squeezes one of the two to nothing.
        self._disk_note = _qt.wrapped_label()
        self._disk_note.setIndent(_DISK_NOTE_INDENT)
        self._disk_note.setStyleSheet(_DISK_ALERT_STYLE)
        self._disk_note.hide()
        save_block = _qt.QVBoxLayout()
        save_block.setContentsMargins(0, 0, 0, 0)
        save_block.setSpacing(0)
        save_block.addWidget(self._auto_save)
        save_block.addWidget(self._disk_note)

        # Models: one line naming the canonical models, or the fetch command of
        # any that is missing. No alternative models in this dock.
        # Just the names (owner request, 2026-10-30: no "(canonical, verified
        # local cache)"); their status is on the readiness line.
        self._checkpoint_label = _qt.model_line_label(_MODELS_LINE)
        layout.addWidget(self._checkpoint_label)
        self._relation_alert = _qt.RelationAlert()
        layout.addWidget(self._relation_alert)
        # The device and its check live under Advanced; its sentence comes up
        # here only when it is a warning.
        self._device = _qt.device_selector(available_devices())
        self._device.resolved.connect(self._on_device_changed)
        self._device.cpu_retry_requested.connect(self._on_cpu_retry)
        layout.addWidget(self._device.alert)
        layout.addWidget(self._device.copy_line_button)

        self._controls = _qt.RunControls()
        run_tooltip = (
            "Run the ticked stages over the frame range, then draw the overall-dynamics picture "
            "of supplementary movie S9. Run stays disabled while a run is alive."
        )
        self._controls._run.setText("Run selected stages")
        self._controls._run_tooltip = run_tooltip
        self._controls._run.setToolTip(run_tooltip)
        self._controls.run_requested.connect(self._on_run)
        self._controls.cancel_requested.connect(self._on_cancel)
        # Hidden until a model is found missing; any dock's dialog reloads every open dock.
        self._get_models = _qt.get_models_button(self)
        layout.addWidget(self._get_models)
        register_models_listener(self._on_models_installed)
        layout.addWidget(self._controls)
        # Which stage is running, from the first run on.
        self._stage_status = _qt.wrapped_label()
        self._stage_status.setToolTip("The stages of the current run, in order.")
        self._stage_status.hide()
        layout.addWidget(self._stage_status)

        # Advanced configuration: model retry and the relation to the training
        # data, the device, calibration, and the automatic output folder.
        self._pick_checkpoint = _qt.QPushButton("Retry canonical models")
        self._pick_checkpoint.setToolTip(
            "Load the canonical SEG, BUD and AGE models again from the verified cache, on the "
            "selected inference device."
        )
        self._pick_checkpoint.clicked.connect(self._on_retry_models)
        # No caption, as in the AGE dock (owner request, 2026-10-30).
        self._training_relation = _qt.TrainingRelationBox(title="")

        advanced_form = _qt.compact_form_layout()
        _qt.add_form_row(
            advanced_form,
            "Inference device",
            self._device,
            "Automatic uses the graphics card when it computes with a PyTorch build BRANCH was "
            "measured with, and the CPU otherwise. CPU and GPU force one or the other. "
            "Changing the device reloads the BUD and AGE models.",
        )
        advanced_form.addRow(self._device.note)  # directly under the choice it explains
        self._interval = _qt.QDoubleSpinBox()
        self._interval.setRange(0.0, 100000.0)
        self._interval.setDecimals(3)
        self._interval.setValue(0.0)
        _qt.add_form_row(
            advanced_form,
            "Frame interval (s)",
            self._interval,
            "Seconds between frames, for physical time and the saved picture's frame interval; "
            "zero records it as unknown.",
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
            "Physical column-axis pixel size in micrometres; zero leaves spatial calibration "
            "unknown.",
        )
        self._output_label = _qt.note_label("Automatic output: waiting for a movie.")
        self._output_label.setToolTip(
            "The movie-derived parent folder where successful automatic runs are published."
        )
        advanced_layout = _qt.QVBoxLayout()
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        advanced_layout.setSpacing(5)
        advanced_layout.addWidget(self._pick_checkpoint)
        advanced_layout.addWidget(self._training_relation)
        advanced_layout.addLayout(advanced_form)
        advanced_layout.addWidget(self._output_label)
        self._change_output = _qt.change_results_button()
        self._change_output.clicked.connect(self._on_change_output)
        advanced_layout.addWidget(self._change_output)
        advanced_layout.addWidget(self._device.diagnostics_button)
        self._advanced = _qt.CollapsibleSection(
            "Advanced configuration",
            "Model retry, relation to the training data, inference device, calibration, and the "
            "automatic output folder.",
        )
        self._advanced.set_content_layout(advanced_layout)
        layout.addWidget(self._advanced)
        layout.addLayout(save_block)
        # The run's summary, under the save box and above the save line (owner
        # request, 2026-10-30); the status line returns to readiness.
        self._summary = _qt.summary_label()
        self._summary.setToolTip(
            "What the last run produced: the picture's planes, TRACK's tip tracks, BUD's "
            "new-branch events, and the mean age, in frames, on the valid pixels of SEG's "
            "membrane mask."
        )
        layout.addWidget(self._summary)

        # Export and another copy, offered once a picture exists that was not
        # saved automatically: the saved picture holds every plane (owner
        # request, 2026-10-30).
        self._postprocessing = _qt.QWidget()
        postprocessing_layout = _qt.QVBoxLayout()
        postprocessing_layout.setContentsMargins(0, 4, 0, 0)
        postprocessing_layout.setSpacing(4)
        self._export_plane = _qt.QPushButton("Export the current plane...")
        self._export_plane.setToolTip(
            "Write the overall-dynamics picture of the plane shown in the viewer as an RGB TIFF, "
            "identical to the layer and to a supplementary-movie frame."
        )
        self._export_plane.clicked.connect(self._on_export_plane)
        postprocessing_layout.addWidget(self._export_plane)
        self._postprocessing.setLayout(postprocessing_layout)
        self._postprocessing.hide()
        layout.addWidget(self._postprocessing)

        self._save = _qt.QPushButton("Save output copy...")
        self._save.setToolTip(
            "Choose a parent directory and publish another copy of the results: the picture, the "
            "trajectories and new-branch events of the stages that ran, and the run manifest."
        )
        self._save.setEnabled(False)
        self._save.hide()
        self._save.clicked.connect(self._on_save)
        layout.addWidget(self._save)

        for control in (
            self._axis_assertion,
            self._pick_checkpoint,
            self._auto_save,
            self._disk_note,
            self._export_plane,
            self._save,
        ):
            _qt.allow_horizontal_shrink(control)

        self._errors = _qt.ErrorPanel()
        layout.addWidget(self._errors)
        layout.addWidget(self._device.retry_button)
        # Where the results were saved, at the very bottom of the dock, under
        # the run's summary (owner requests, 2026-10-30).
        self._saved_note = _qt.saved_note_label()
        # Above the saved line, which stays the dock's last line.
        self._open_results = _qt.OpenResultsButton(self._saved_note)
        layout.addWidget(self._open_results)
        layout.addWidget(self._saved_note)
        layout.addStretch(1)
        self.setLayout(layout)
        for box in self._stage_boxes.values():
            box.stateChanged.connect(lambda _state: self._on_stages_changed())
        self._apply_stage_lock()
        # Compute the gate before anything is loaded, so a fresh dock never
        # offers an enabled Run with no movie and no model behind it.
        self._refresh_gate()

    # --------------------------------------------------------------- stages

    def _stages(self) -> Tuple[str, ...]:
        """The ticked stages, in run order, with SEG when TRACK or AGE needs it."""
        return tot_stage_set(
            stage for stage, box in self._stage_boxes.items() if box.isChecked()
        )

    def _apply_stage_lock(self) -> None:
        """Tick and lock SEG while TRACK or AGE needs it; free it otherwise."""
        seg = self._stage_boxes["SEG"]
        required = self._stage_boxes["TRACK"].isChecked() or self._stage_boxes["AGE"].isChecked()
        if required:
            seg.blockSignals(True)
            seg.setChecked(True)
            seg.blockSignals(False)
            seg.setEnabled(False)
            seg.setToolTip(_SEG_REQUIRED_TOOLTIP)
        else:
            seg.setEnabled(True)
            seg.setToolTip(_STAGE_TOOLTIPS["SEG"])

    def _on_stages_changed(self) -> None:
        self._apply_stage_lock()
        self._refresh_range()
        self._refresh_training_relation()
        if self._result is not None and self._stages() != self._result.stages:
            self._controls.set_status(
                "Stages changed — rerun to apply. The visible picture still shows "
                + ", ".join(self._result.stages) + "."
            )

    def _floor_stage(self) -> str:
        """The ticked stage that sets the frame floor, named in a refusal."""
        stages = self._stages()
        for stage in ("AGE", "TRACK", "BUD"):
            if stage in stages:
                return stage
        return "SEG"

    def _render_stage_status(self) -> None:
        names = list(self._pending_stages) + [_RENDER]
        words = {"done": "done", "running": "running", "waiting": "waiting", "failed": "failed"}
        parts = []
        for stage in names:
            label = "picture" if stage == _RENDER else stage
            parts.append(f"{label} {words.get(self._stage_state.get(stage, 'waiting'), 'waiting')}")
        self._stage_status.setText(" · ".join(parts))

    def _mark_stage(self, stage: str, state: str) -> None:
        """Mark ``stage``; every stage before it is done, every later one waits."""
        names = list(self._pending_stages) + [_RENDER]
        if stage not in names:
            return
        position = names.index(stage)
        for index, name in enumerate(names):
            if index < position:
                self._stage_state[name] = "done"
            elif index == position:
                self._stage_state[name] = state
            elif self._stage_state.get(name) != "done":
                self._stage_state[name] = "waiting"
        self._render_stage_status()

    def _set_relation(self, report: Optional[Any]) -> None:
        """One report, two places: the alert above Run, the box under Advanced."""
        self._training_relation.set_report(report)
        self._relation_alert.set_report(report)

    # ------------------------------------------------------------ examples

    def _populate_clip_selector(self) -> None:
        """List the real catalog movies, the AGE corpus, defaulting to CIV06."""
        self._clips = list_age_example_clips(None)
        _qt.populate_clip_selector(
            self._clip_selector,
            self._clips,
            tot_frame_floor(self._stages()) if self._stages() else 1,
            current=self._input_path,
            default_directory=TOT_EXAMPLE_MOVIE_DIRECTORY.split("/")[-1],
        )

    def _load_default_example(self) -> None:
        example = resolve_tot_example()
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

    def _on_pick_movie(self) -> None:
        chosen = _qt.pick_file(self, "Choose a movie TIFF", "TIFF (*.tif *.tiff)")
        if not chosen:
            return
        self._errors.clear()
        try:
            self._set_input(Path(chosen))
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)

    # --------------------------------------------------------------- input

    def _set_input(self, path: Path, *, time_axis_known: bool = False) -> None:
        channels = load_movie_channels(path)
        array = channels.membrane
        self._detected_axes = channels.membrane_axes
        movie_name = movie_name_for_path(path)
        verdict = validate_tot_input(array.shape, self._detected_axes)
        # The movie's name is the selected picker entry, so the line states only
        # what the picker cannot; the file is in the tooltip (owner, 2026-10-30).
        self._input_label.setText(
            f"shape {tuple(int(v) for v in array.shape)}, axes {self._detected_axes}; "
            f"{channels.summary}"
        )
        self._input_label.setToolTip(str(path))
        self._input_sha256 = None
        if not verdict.accepted:
            self._clear_input_layers()
            self._frames = None
            self._input_path = None
            self._movie_layer_name = None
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

    # ------------------------------------------------------------- range

    def _reset_frame_range(self, verdict: Optional[Any] = None) -> None:
        """Put the selector back to this movie's default interval, ``0-96`` capped."""
        frames = verdict.frame_count if verdict is not None and verdict.accepted else 0
        self._range.blockSignals(True)
        self._range.setText(
            default_frame_range_text(frames, AGE_TEMPORAL_HISTORY, window=TOT_DEFAULT_FRAME_WINDOW)
        )
        self._range.blockSignals(False)

    def _frame_range(self) -> FrameRange:
        """Resolve the range against the loaded stack and the ticked stages' floor."""
        frames = 0 if self._frames is None else int(self._frames.shape[0])
        stages = self._stages()
        floor = tot_frame_floor(stages) if stages else 1
        return parse_frame_range(self._range.text(), frames, floor, self._floor_stage())

    def _refresh_range(self) -> None:
        """Size the RAM and disk estimates to the range and the ticked stages, then gate.

        ``_range_label`` appears only when the range is refused, with the reason.
        """
        selected = self._frame_range()
        if self._frames is None:
            self._range_label.clear()
            self._range_label.hide()
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._set_disk_estimate(None)
            self._refresh_gate()
            return
        if not selected.accepted:
            self._range_label.setText(f"<b>Frame range:</b> {selected.reason}")
            self._range_label.show()
            self._memory = None
            self._memory_notice.set_estimate(None)
            self._set_disk_estimate(None)
            self._refresh_gate()
            return
        self._range_label.clear()
        self._range_label.hide()
        verdict = validate_tot_input(self._frames.shape, self._detected_axes)
        stages = self._stages()
        accepted = verdict.accepted and bool(stages)
        self._memory = (
            memory_preflight("tot", selected.count, verdict.frame_shape, stages=stages)
            if accepted else None
        )
        self._memory_notice.set_estimate(self._memory)
        self._set_disk_estimate(
            tot_disk_estimate(selected.count, verdict.frame_shape, stages) if accepted else None
        )
        self._refresh_gate()

    def _set_disk_estimate(self, estimate: Optional[DiskEstimate]) -> None:
        """Record what a save would write; alert under the box only when it nears the free space.

        Owner request, 2026-10-30: no disk line unless a save becomes comparable
        to what is left on the output disk (:func:`disk_alert`), then in orange.
        The estimate itself is always in the save box's tooltip.
        """
        self._disk = estimate
        alert = disk_alert(estimate, available_disk_bytes(self._output_root))
        if alert is None:
            self._disk_note.clear()
            self._disk_note.setToolTip("")
            self._disk_note.hide()
        else:
            self._disk_note.setText(alert)
            self._disk_note.setToolTip(f"{estimate.message}\n\n{estimate.detail}")
            self._disk_note.show()
        self._refresh_save_tooltip()

    def _refresh_save_tooltip(self) -> None:
        """The save box's tooltip: what it saves, where, and how much."""
        parts = [_AUTO_SAVE_TOOLTIP]
        if self._output_problem is not None:
            parts.append(f"Automatic output unavailable: {self._output_problem}")
        elif self._output_root is not None:
            parts.append(f"Folder: {self._output_root}")
        if self._disk is not None:
            parts.append(f"{self._disk.message}\n{self._disk.detail}")
        self._auto_save.setToolTip("\n\n".join(parts))

    def _on_range_changed(self) -> None:
        self._refresh_range()
        if self._result is not None and self._result_range is not None:
            if self._frame_range().to_dict() != self._result_range.to_dict():
                self._controls.set_status(
                    "Frame range changed — rerun to apply. The visible picture still describes "
                    f"frames {self._result_range.start}–{self._result_range.stop}."
                )

    # ------------------------------------------------- relation and output

    def _refresh_training_relation(self) -> None:
        """An alert only when the movie is clearly in a training set; nothing otherwise.

        Owner request, 2026-10-30. With the canonical models the one clear record
        is SEG's: a movie inside the catalogued SEG training dataset
        (``seg_training_warning_for``, a path match), which matters whenever SEG
        runs (it does when SEG, TRACK or AGE is ticked). The canonical BUD release
        records no training splits and AGE was trained on synthetic data, so
        neither can place a real movie in its training set. Without a clear
        record nothing is shown, in the default view or under Advanced: no
        Unknown, no per-stage statement.
        """
        if self._input_path is None or "SEG" not in self._stages():
            self._set_relation(None)
            return
        self._set_relation(seg_training_warning_for(self._input_path))

    def _on_change_output(self) -> None:
        if _qt.change_results_folder(self, self._errors):
            self._update_output_label()

    def _update_output_label(self) -> None:
        self._output_root = None
        self._output_problem = None
        if self._input_path is None:
            self._output_label.setText("Automatic output: waiting for a movie.")
            self._refresh_save_tooltip()
            return
        try:
            movie_name = self._movie_layer_name or movie_name_for_path(self._input_path)
            root = default_output_root("tot", movie_name)
        except Exception as exc:
            self._output_label.setText(f"Automatic output unavailable: {exc}")
            self._output_problem = str(exc)
            self._refresh_save_tooltip()
            return
        self._output_root = root
        self._output_label.setText(f"Automatic output for movie {movie_name!r}: {root}")
        self._refresh_save_tooltip()

    # --------------------------------------------------------------- models

    def _load_default_models(self) -> None:
        # BUD and AGE load on the device, so the models wait for the check of the
        # card (a few seconds, once per napari session, off the interface thread).
        self._device.when_known(self._start_models_load)
        self._refresh_gate()

    def _start_models_load(self) -> None:
        if self._models_worker is not None:
            self._controls.set_status("The canonical models are already loading.")
            return
        self._get_models.hide()
        self._models_load_id += 1
        load_id = self._models_load_id
        self._run_id += 1
        self._models = None
        self._clear_result_layers()
        self._invalidate_result()
        self._pick_checkpoint.setEnabled(False)
        self._checkpoint_label.setText(
            f"<b>Models:</b> loading {SEG_DEFAULT_ALIAS}, {SEG_SOMA_DEFAULT_ALIAS}, "
            f"{BUD_DEFAULT_ALIAS} and {AGE_DEFAULT_ALIAS}..."
        )
        self._checkpoint_label.setToolTip(
            f"To install a missing model, {MODEL_INSTALL_INSTRUCTION}."
        )
        worker = as_thread_worker(load_tot_models_for_plugin)(
            device=self._device.load_device(),
        )
        self._models_worker = worker
        worker.returned.connect(
            lambda payload, current=load_id: self._on_models_loaded(payload, current)
        )
        worker.errored.connect(
            lambda exc, current=load_id: self._on_models_load_error(exc, current)
        )
        worker.finished.connect(
            lambda current=load_id: self._on_models_load_finished(current)
        )
        self._refresh_gate()
        worker.start()

    def _on_models_installed(self) -> None:
        """Some dock's Get models dialog installed models: load the ones missing here."""
        incomplete = self._models is None or bool(self._models.errors)
        if incomplete and self._models_worker is None and self._worker is None:
            self._on_retry_models()

    def _on_retry_models(self) -> None:
        self._errors.clear()
        self._start_models_load()

    def _on_device_changed(self) -> None:
        """Another device was chosen, or the check of the card ended.

        BUD and AGE load on the device, so a new device means new models.
        """
        self._refresh_gate()
        choice = self._device.choice_if_known()
        if choice is None or choice.device is None:
            return
        if self._worker is not None or self._models_worker is not None:
            return
        if self._models is not None and choice.device != str(self._models.device):
            self._start_models_load()

    def _on_cpu_retry(self) -> None:
        """The device is now the CPU and the models reload there: run once they are loaded."""
        if self._models_worker is not None:
            self._run_after_load = True
        else:
            self._on_run()

    def _model_line(self, models: TotModelLoad) -> str:
        if not models.errors:
            return _MODELS_LINE
        loaded = []
        if models.seg is not None:
            loaded.append(f"{SEG_DEFAULT_ALIAS} and {SEG_SOMA_DEFAULT_ALIAS}")
        if models.bud is not None:
            loaded.append(BUD_DEFAULT_ALIAS)
        if models.age is not None:
            loaded.append(AGE_DEFAULT_ALIAS)
        missing = ", ".join(alias for group in models.errors for alias in _STAGE_ALIASES[group])
        text = "<b>Models:</b> "
        if loaded:
            text += ", ".join(loaded) + " loaded. "
        return (
            text + f"<b>Not installed</b> — {missing}. To install them, "
            f"{MODEL_INSTALL_INSTRUCTION_HTML}."
        )

    def _on_models_loaded(self, payload: TotModelLoad, load_id: int) -> None:
        if load_id != self._models_load_id:
            return
        self._models = payload
        self._checkpoint_label.setText(self._model_line(payload))
        self._get_models.setVisible(bool(payload.errors))
        paths = []
        if payload.seg is not None:
            paths.extend([f"Membrane: {payload.seg.membrane.path}", f"Soma: {payload.seg.soma.path}"])
        if payload.bud is not None:
            paths.append(f"BUD: {payload.bud.path}")
        if payload.age is not None:
            paths.append(f"AGE: {payload.age.path}")
        self._checkpoint_label.setToolTip("\n".join(paths) or "No model loaded.")
        if payload.errors:
            lines = [f"{group}: {reason}" for group, reason in payload.errors.items()]
            self._errors.show_message("\n".join(lines) + "\n\n" + MODEL_INSTALL_STEPS)
        self._run_id += 1
        self._clear_result_layers()
        self._invalidate_result()
        self._refresh_training_relation()

    def _on_models_load_error(self, exc: BaseException, load_id: int) -> None:
        if load_id != self._models_load_id:
            return
        self._models = None
        self._checkpoint_label.setText(
            "<b>Models unavailable.</b> To install them, "
            f"{MODEL_INSTALL_INSTRUCTION_HTML}."
        )
        self._get_models.show()
        self._errors.show_message(f"{exc}\n\n{MODEL_INSTALL_STEPS}")

    def _on_models_load_finished(self, load_id: int) -> None:
        if load_id != self._models_load_id:
            return
        self._models_worker = None
        self._pick_checkpoint.setEnabled(True)
        self._refresh_gate()
        if self._models is not None and not self._controls._blocked_reason:
            self._controls.set_status("Ready for inference.")
        run_now, self._run_after_load = self._run_after_load, False
        if run_now and self._models is not None:
            self._on_run()  # the CPU retry that waited for this reload

    # ---------------------------------------------------------------- gate

    def _refresh_gate(self) -> None:
        # The device is read once per run and per load, so it cannot change under either.
        self._device.setEnabled(self._worker is None and self._models_worker is None)
        reason = ""
        stages = self._stages()
        if self._worker is not None:
            # One loaded model never runs two inferences at once (owner decision D58).
            reason = _RUNNING_REASON
        elif self._frames is None:
            reason = "Load a grayscale TYX movie."
        else:
            verdict = validate_tot_input(self._frames.shape, self._detected_axes)
            if not verdict.accepted:
                reason = verdict.reason
            elif verdict.requires_axis_assertion and not self._axis_assertion.isChecked():
                reason = "Confirm that the third axis is time before running."
            elif not stages:
                reason = "Tick at least one stage to run."
            elif not self._frame_range().accepted:
                reason = self._frame_range().reason
            elif self._device.blocked_reason():
                reason = self._device.blocked_reason()
            elif self._models_worker is not None:
                reason = "Loading the canonical SEG, BUD and AGE models in the background..."
            elif self._models is None:
                reason = (
                    "The canonical models are not loaded; retry under Advanced configuration."
                )
            else:
                missing = self._models.missing_for(stages)
                if missing:
                    group = next(iter(missing))
                    reason = (
                        f"TOT needs the canonical {group} model, which is not installed; "
                        f"{MODEL_INSTALL_INSTRUCTION}."
                    )
                elif self._memory is not None and self._memory.verdict is MemoryVerdict.REFUSE:
                    reason = self._memory.message
        previous = self._controls._blocked_reason
        self._controls.set_blocked(reason)
        # A cleared blocking reason (not the end of a run, whose failure or
        # cancellation message must stay) means the dock is ready.
        if (
            not reason
            and previous
            and previous != _RUNNING_REASON
            and self._worker is None
            and self._models is not None
        ):
            self._controls.set_status("Ready for inference.")

    # ----------------------------------------------------------------- run

    def _calibration(self) -> Tuple[Optional[float], Optional[Tuple[float, float]]]:
        interval = float(self._interval.value()) or None
        pixel = None
        if self._pixel_row.value() > 0 and self._pixel_column.value() > 0:
            pixel = (float(self._pixel_row.value()), float(self._pixel_column.value()))
        return interval, pixel

    def _set_result_actions_visible(self, visible: bool) -> None:
        self._postprocessing.setVisible(bool(visible))
        self._save.setVisible(bool(visible))

    def _invalidate_result(self) -> None:
        self._result = None
        self._result_range = None
        self._save.setEnabled(False)
        self._set_result_actions_visible(False)
        _qt.set_line(self._summary, None)
        self._set_saved_note(None)

    def _set_saved_note(self, text: Optional[str]) -> None:
        """The save line at the bottom of the dock, or nothing."""
        _qt.set_line(self._saved_note, text)

    def _on_run(self) -> None:
        if self._worker is not None:
            return  # one run at a time: the models are shared by every stage (D58)
        stages = self._stages()
        if self._frames is None or self._models is None or not stages:
            return
        if self._models.missing_for(stages):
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
        # Read once: the worker and the manifest both get this value.
        choice = self._device.choice()
        if choice.device is None:
            self._errors.show_message(choice.reason)
            return
        movie_name = self._movie_layer_name or movie_name_for_path(self._input_path)
        automatic_output: Optional[Path] = None
        if self._auto_save.isChecked() and self._input_path is not None:
            try:
                automatic_output = default_output_dir("tot", movie_name)
            except Exception as exc:
                self._errors.show_exception(exc)
                return
        interval, pixel = self._calibration()
        start = int(selected.start)
        digest = None
        if self._input_sha256 is not None and self._input_sha256[0] == self._input_path:
            digest = self._input_sha256[1]
        self._token = CancellationToken()
        self._run_id += 1
        self._run_settled = False
        self._pending_range = selected
        self._pending_stages = stages
        self._pending_device = choice.device
        self._automatic_output = (
            (self._run_id, automatic_output) if automatic_output is not None else None
        )
        self._stage_state = {}
        self._mark_stage(stages[0], "running")
        self._stage_status.show()
        _qt.set_line(self._summary, None)  # the previous run's summary and save line
        self._set_saved_note(None)
        self._controls.set_running(True)
        # Every stage sees the same slice and the same frame base (``start``);
        # the grey contrast is taken over every frame of the loaded movie, the
        # S10 rule. A partial soma run needs the frames before the slice to
        # reproduce the historical soma state.
        worker = as_thread_worker(tot_inference_steps)(
            frames=self._frames[selected.as_slice()],
            contrast_frames=self._frames,
            models=self._models,
            stages=stages,
            sequence_id=movie_name,
            source_path=self._input_path,
            frame_offset=start,
            frames_available=int(self._frames.shape[0]),
            soma_history=self._frames[:start] if start and "SEG" in stages else None,
            storage_axes=self._detected_axes or "TYX",
            axis_assertion=AxisAssertion(
                bool(self._axis_assertion.isChecked()), self._detected_axes, selected.count
            ),
            frame_interval_s=interval,
            pixel_size_um=pixel,
            input_sha256=digest,
            device=choice.device,
            run_id=self._run_id,
            token=self._token,
        )
        self._worker = worker
        run_id = self._run_id
        worker.yielded.connect(self._on_progress)
        worker.returned.connect(self._on_returned)
        worker.errored.connect(lambda exc, current=run_id: self._on_errored(exc, current))
        worker.aborted.connect(lambda current=run_id: self._on_aborted(current))
        worker.finished.connect(lambda current=run_id: self._on_finished(current))
        self._refresh_gate()
        worker.start()

    def _on_cancel(self) -> None:
        self._token.cancel()
        if self._worker is not None:
            self._worker.quit()
            stage = next(
                (name for name, state in self._stage_state.items() if state == "running"), ""
            )
            if stage == "TRACK":
                self._controls.set_status(
                    "Cancelling — TRACK's linking cannot be interrupted; waiting for it to end."
                )
            else:
                self._controls.set_status(f"Cancelling {stage or 'the run'} at its next safe point...")

    def _on_progress(self, event: Any) -> None:
        if not isinstance(event, TotProgress):
            return
        record = event.record
        if record.message == "cancelled":
            self._controls.set_status("Cancelling...")
            return
        self._controls.set_progress(record.completed, record.total, f"{event.stage}: {record.message}")
        self._mark_stage(event.stage, "running")

    def _on_returned(self, payload: Optional[TotRunResult]) -> None:
        if payload is None or payload.run_id != self._run_id:
            return  # stale worker
        self._run_settled = True
        self._result = payload
        self._result_range = self._pending_range
        self._result_device = self._pending_device
        if self._input_path is not None:
            self._input_sha256 = (self._input_path, payload.input_sha256)
        for stage in list(self._pending_stages) + [_RENDER]:
            self._stage_state[stage] = "done"
        self._render_stage_status()
        self._show_result(payload)
        self._save.setEnabled(False)
        _qt.set_line(self._summary, self._result_summary(payload))
        self._controls.set_status("Ready for inference.")
        destination = self._automatic_destination(payload.run_id)
        # Saved automatically, the picture file holds every plane, so neither the
        # plane export nor another copy is offered; a save that cannot start or
        # fails brings both back (_on_save_error).
        if destination is not None and self._start_save(
            destination, payload.run_id, automatic=True
        ):
            self._set_result_actions_visible(False)
        else:
            self._set_result_actions_visible(True)
            self._save.setEnabled(True)

    def _automatic_destination(self, run_id: int) -> Optional[Path]:
        """Where a finished run's results go, decided by the save box when the run ends.

        The box stays live during a run, in the default view, so its last state
        wins: unticked, nothing is written and Save output copy... is offered;
        ticked, the folder reserved at Run is used, or one is reserved now when
        the box was ticked during the run.
        """
        if not self._auto_save.isChecked() or self._input_path is None:
            return None
        if self._automatic_output is not None and self._automatic_output[0] == run_id:
            return self._automatic_output[1]
        try:
            return default_output_dir(
                "tot", self._movie_layer_name or movie_name_for_path(self._input_path)
            )
        except Exception as exc:
            self._errors.show_exception(exc)
            return None

    @staticmethod
    def _result_summary(result: TotRunResult) -> str:
        """``Done — 34 planes (frames 63 to 96); TRACK …; BUD …; AGE ….``

        TRACK counts its tip tracks, BUD its new-branch events, and AGE gives
        the mean age on the valid pixels of the SEG membrane mask, the pixels
        the picture colours (owner request, 2026-10-30).
        """
        planes = int(result.composite.shape[0])
        offset = result.frame_offset
        if result.age is not None:
            sources = np.asarray(result.age.result.source_frame_indices)
            first, last = int(sources[0]), int(sources[-1])
        else:
            first, last = offset, offset + planes - 1
        frames = f"frame {first}" if planes == 1 else f"frames {first} to {last}"
        parts = [f"Done — {_counted(planes, 'plane')} ({frames})"]
        if result.track is not None:
            tips = np.asarray(result.track.track_table("tip"))
            tracks = int(np.unique(tips[:, 0]).size) if tips.size else 0
            parts.append(f"TRACK {_counted(tracks, 'tip track')}")
        if result.bud is not None:
            parts.append(f"BUD {_counted(len(result.bud.result.events), 'event')}")
        if result.age is not None and result.seg is not None and result.seg.binary is not None:
            age = result.age.result
            mean = membrane_mean_age(
                age.age_frames,
                age.validity_mask,
                age.source_frame_indices,
                result.seg.binary,
                result.frame_indices,
            )
            parts.append(
                "AGE no age on the membrane" if mean is None
                else f"AGE mean {mean:.1f} frames along the membrane"
            )
        return "; ".join(parts) + "."

    def _on_errored(self, exc: BaseException, run_id: Optional[int] = None) -> None:
        if run_id is not None and run_id != self._run_id:
            return
        self._run_settled = True
        exc = worker_error(exc)
        if isinstance(exc, TotInferenceCancelled) or self._token.cancelled:
            self._on_aborted(run_id)
            return
        stage = getattr(exc, "stage", "TOT")
        if stage in self._stage_state:
            self._mark_stage(stage, "failed")
        self._errors.show_exception(exc)
        # Not "<STAGE> failed": RunControls clears a status that starts with a
        # module name once the gate opens again, and this one must stay.
        self._controls.reset(f"Failed at {stage} — nothing was written.")
        if self._pending_device == "cuda" and stage != "TRACK":  # TRACK computes on the CPU
            self._device.offer_cpu_retry()

    def _on_aborted(self, run_id: Optional[int] = None) -> None:
        if run_id is not None and run_id != self._run_id:
            return
        self._run_settled = True
        self._worker = None
        self._controls.reset("Cancelled — nothing was written.")
        self._refresh_gate()

    def _on_finished(self, run_id: Optional[int] = None) -> None:
        if run_id is not None and run_id != self._run_id:
            return
        if not self._run_settled:
            # Cancelled after the last progress record: the worker returned with
            # its abort flag set, so neither returned nor aborted was emitted.
            self._on_aborted(run_id)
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
        values = np.asarray(array)
        if values.dtype == bool:
            values = values.astype(np.uint8)
        return self._viewer.add_labels(
            values, name=name, opacity=0.75,
            metadata={"branch_role": role, "source_movie": self._movie_layer_name or "movie"},
            **kwargs,
        )

    def _add_tracks_layer(self, name: str, table: np.ndarray, role: str, **kwargs: Any) -> Any:
        if self._viewer is None:
            return None
        if name in self._viewer.layers:
            del self._viewer.layers[name]
        return self._viewer.add_tracks(
            np.asarray(table, dtype=np.float64),
            name=name,
            metadata={"branch_role": role, "source_movie": self._movie_layer_name or "movie"},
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
        return f"{movie_name} — TOT {result_name}"

    def _current_scale(self) -> Tuple[float, float, float]:
        interval, pixel = self._calibration()
        return layer_scale(pixel, interval)

    def _picture_offset(self, result: TotRunResult) -> int:
        """Source frame of the picture's first plane: 63 later when AGE ran."""
        return result.frame_offset + (AGE_TEMPORAL_HISTORY - 1 if result.age is not None else 0)

    def _show_result(self, result: TotRunResult) -> None:
        """The picture, visible; each stage's own output under it, hidden."""
        if self._viewer is None:
            return
        self._clear_result_layers()
        scale = self._current_scale()
        offset = result.frame_offset
        frames_translate = plane_translate(scale, offset)
        picture_translate = (
            age_translate(scale, offset) if result.age is not None else frames_translate
        )
        picture_name = self._result_layer_name("overall dynamics")
        picture = self._add_image_layer(
            picture_name,
            result.composite,
            rgb=True,
            visible=True,
            opacity=1.0,
            contrast_limits=(0, 255),
            scale=scale,
            translate=picture_translate,
            metadata={
                "branch_role": "tot_overall_dynamics",
                "source_movie": self._movie_layer_name or "movie",
                "stages": list(result.stages),
                "render_record": result.render_record,
            },
        )
        self._owned_result_layer_names.add(picture_name)

        if result.seg is not None:
            for label, values, role in (
                ("membrane mask", result.seg.binary, "membrane_mask"),
                ("skeleton", result.seg.skeleton, "skeleton"),
            ):
                if values is None:
                    continue
                name = self._result_layer_name(label)
                self._add_labels_layer(
                    name, values, role, visible=False, scale=scale, translate=frames_translate
                )
                self._owned_result_layer_names.add(name)
            if result.seg.soma_mask is not None:
                name = self._result_layer_name("soma mask")
                self._add_labels_layer(
                    name,
                    np.asarray(result.seg.soma_mask).astype(np.uint8) * np.uint8(SOMA_LABEL_VALUE),
                    "soma_mask_historical",
                    visible=False,
                    scale=scale,
                    translate=frames_translate,
                )
                self._owned_result_layer_names.add(name)

        if result.track is not None:
            frame_indices = getattr(getattr(result.track, "metadata", None), "frame_indices", None)
            for kind, label in (("tip", "tip trajectories"), ("basis", "basis trajectories")):
                name = self._result_layer_name(label)
                # Absolute frames: a tracks layer takes no translate.
                table = absolute_track_table(result.track.track_table(kind), frame_indices, offset)
                self._add_tracks_layer(
                    name, table, f"track_{kind}_trajectories", visible=False, scale=scale
                )
                self._owned_result_layer_names.add(name)

        if result.bud is not None:
            name = self._result_layer_name("bud event labels")
            self._add_labels_layer(
                name,
                np.asarray(result.bud.result.event_labels, dtype=np.uint32),
                "event_labels",
                visible=False,
                scale=scale,
                translate=transition_translate(scale, offset),
            )
            self._owned_result_layer_names.add(name)

        if result.age is not None:
            name = self._result_layer_name("age map")
            self._add_image_layer(
                name,
                np.asarray(result.age.result.age_frames, dtype=np.float32),
                colormap=AGE_COLORMAP_NAME,
                contrast_limits=(0.0, float(MAX_AGE_FRAMES)),
                visible=False,
                scale=scale,
                translate=age_translate(scale, offset),
                metadata={
                    "branch_role": "age_map",
                    "source_movie": self._movie_layer_name or "movie",
                    "units": "frames",
                    "age_range": [0, MAX_AGE_FRAMES],
                    "terminal_class_is_right_censored": True,
                },
            )
            self._owned_result_layer_names.add(name)
        self._activate_picture(picture, self._picture_offset(result))

    def _activate_picture(self, layer: Any, step: int) -> None:
        if self._viewer is None or layer is None:
            return
        layer.visible = True
        try:
            self._viewer.layers.selection.active = layer
        except (AttributeError, RuntimeError):
            pass
        try:
            # The picture starts at its first plane's source frame: 63 frames
            # into the range when AGE ran, the range's first frame otherwise.
            self._viewer.dims.set_current_step(0, int(step))
        except (AttributeError, IndexError, RuntimeError, ValueError):
            pass

    # --------------------------------------------------------------- export

    def _on_export_plane(self) -> None:
        """Write the picture plane shown in the viewer as an RGB TIFF."""
        if self._result is None:
            return
        self._errors.clear()
        planes = int(self._result.composite.shape[0])
        start = self._picture_offset(self._result)
        index = 0
        if self._viewer is not None:
            try:
                step = int(self._viewer.dims.current_step[0])
                index = max(0, min(step - start, planes - 1))
            except (AttributeError, IndexError, TypeError, ValueError):
                index = 0
        chosen = _qt.pick_directory(self, "Choose a folder for the overall-dynamics image")
        if not chosen:
            return
        source_frame = start + index
        target = Path(chosen).expanduser().resolve() / (
            f"{self._movie_layer_name or 'movie'}__overall_dynamics_frame_{source_frame}.tif"
        )
        try:
            import tifffile

            tifffile.imwrite(
                str(target), np.ascontiguousarray(self._result.composite[index]), photometric="rgb"
            )
        except (OSError, ValueError) as exc:
            self._errors.show_exception(exc)
            return
        self._controls.set_status(
            f"Overall dynamics for source frame {source_frame} written to {target}"
        )

    # ---------------------------------------------------------------- save

    def _on_save(self) -> None:
        if self._result is None or self._input_path is None:
            return
        self._errors.clear()
        try:
            suggested = default_output_dir(
                "tot", self._movie_layer_name or movie_name_for_path(self._input_path)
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

    def _start_save(self, destination: Path, run_id: int, *, automatic: bool) -> bool:
        """Start writing the results to ``destination``; whether a save started."""
        if self._result is None or self._models is None or self._input_path is None:
            return False
        if self._save_worker is not None:
            self._controls.set_status("A save is already in progress.")
            return False
        frame_range = (
            self._result_range.to_dict() if self._result_range is not None else {}
        )
        worker = as_thread_worker(save_tot_run)(
            result=self._result,
            output_directory=destination,
            models=self._models,
            frame_range=frame_range,
            input_path=self._input_path,
            movie_name=self._movie_layer_name or movie_name_for_path(self._input_path),
            frames_available=0 if self._frames is None else int(self._frames.shape[0]),
            device=self._result_device or self._device.load_device(),
            overwrite=False,
        )
        self._save_worker = worker
        self._save.setEnabled(False)
        action = "Automatically saving" if automatic else "Saving"
        self._set_saved_note(f"{action} to {destination}...")
        worker.returned.connect(
            lambda written, current=run_id: self._on_save_returned(written, current, automatic)
        )
        worker.errored.connect(
            lambda exc, current=run_id: self._on_save_error(exc, current, automatic)
        )
        worker.finished.connect(lambda current=run_id: self._on_save_finished(current))
        worker.start()
        return True

    def _on_save_returned(self, written: Path, run_id: int, automatic: bool) -> None:
        self._last_output_path = Path(written)
        if run_id != self._run_id:
            return
        prefix = "Analysis and image output automatically saved" if automatic else "Saved"
        self._set_saved_note(f"{prefix} to {written}")
        self._open_results.set_folder(written)

    def _on_save_error(self, exc: BaseException, run_id: int, automatic: bool) -> None:
        self._errors.show_exception(exc)
        if run_id == self._run_id:
            prefix = "Automatic save failed" if automatic else "Save failed"
            self._set_saved_note(None)
            self._controls.set_status(f"{prefix}; the results remain visible.")
            if self._result is not None:
                self._set_result_actions_visible(True)  # export or save elsewhere

    def _on_save_finished(self, run_id: int) -> None:
        self._save_worker = None
        if run_id == self._run_id and self._result is not None:
            self._save.setEnabled(True)

    # --------------------------------------------------------------- close

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt naming
        self._on_cancel()
        for worker in (self._models_worker, self._save_worker):
            if worker is not None:
                worker.quit()
        super().closeEvent(event)
