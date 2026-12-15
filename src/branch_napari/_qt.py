"""Qt chrome for the BRANCH Napari widgets.

Everything here needs a Qt binding; nothing here makes scientific decisions.
Imported only from the widget modules, which napari itself imports lazily, so a
base environment without Qt can still use :mod:`branch_napari._core` and
:mod:`branch_napari._worker`.

Uses ``qtpy`` so the plugin does not pin a specific Qt binding.
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Callable, List, Optional, Sequence

from qtpy.QtCore import QEvent, QObject, QTimer, QUrl, Qt, Signal
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import _device
from ._core import (
    FRAME_RANGE_ENTIRE_TEXT,
    TRAINING_RELATION_TITLE,
    format_gigabytes,
    notify_models_installed,
    results_folder,
    set_results_folder,
    movie_frame_count_text,
    MemoryEstimate,
    MemoryVerdict,
    ProvenanceStatement,
    memory_alert_needed,
    TrainingRelationReport,
    Verification,
)


def _wrap(label: QLabel) -> QLabel:
    label.setWordWrap(True)
    label.setMinimumWidth(0)
    label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
    return label


def allow_horizontal_shrink(widget: QWidget) -> QWidget:
    """Let a text-bearing control yield width to a narrowed Napari dock."""
    policy = widget.sizePolicy()
    policy.setHorizontalPolicy(QSizePolicy.Ignored)
    widget.setSizePolicy(policy)
    widget.setMinimumWidth(0)
    return widget


def wrapped_label(text: str = "") -> QLabel:
    """Create a word-wrapped label that does not impose a dock minimum width."""
    return _wrap(QLabel(text))


def model_line_label(text: str = "") -> QLabel:
    """The dock's **Model** line: a wrapped label whose links open in the browser.

    When a model is missing, the line links to the models ZIP of the Zenodo
    record; the link opens with the system browser.
    """
    label = wrapped_label(text)
    label.setOpenExternalLinks(True)
    return label


def note_label(text: str = "") -> QLabel:
    """A muted, word-wrapped note: what was loaded, or a profile that is fixed.

    One style for the three widgets' descriptive lines, so they read as
    information rather than as controls.
    """
    label = wrapped_label(text)
    label.setStyleSheet("color: palette(mid);")
    return label


def summary_label() -> QLabel:
    """A run's summary line, in normal ink, hidden until a run succeeds.

    With the saved note under it, the last lines of every dock's result (owner
    requests, 2026-10-30): the status line above Run returns to readiness.
    """
    label = wrapped_label()
    label.setToolTip("What the last run produced.")
    label.hide()
    return label


def saved_note_label() -> QLabel:
    """Where the last run's results were saved, a muted line, hidden until a save."""
    label = note_label()
    label.setToolTip("Where the results of the last run were saved.")
    label.hide()
    return label


def set_line(label: QLabel, text: Optional[str]) -> None:
    """Show ``text`` on ``label``, or hide the label when there is none."""
    if text:
        label.setText(text)
        label.show()
    else:
        label.clear()
        label.hide()


def compact_form_layout() -> QFormLayout:
    """Return a form that wraps rows instead of keeping the dock artificially wide."""
    form = QFormLayout()
    form.setRowWrapPolicy(QFormLayout.WrapLongRows)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setHorizontalSpacing(8)
    form.setVerticalSpacing(4)
    return form


def parameter_label(text: str, tooltip: str = "") -> QLabel:
    """A parameter *name*, which must never be clipped, wrapped, or elided.

    Deliberately the opposite of :func:`wrapped_label`. Status and path labels
    take ``QSizePolicy.Ignored`` so a narrowed dock can squeeze them; doing that
    to a parameter name hides the name itself, and an unnamed spin box is not a
    control an operator can use. So this pins the label's minimum width to the
    width its text actually needs.

    That does not force the dock wide. ``compact_form_layout`` sets
    ``WrapLongRows``, so once the dock is too narrow for name-beside-field, Qt
    moves the name onto its own full-width row above the field instead of
    truncating it.
    """
    label = QLabel(text)
    label.setWordWrap(False)
    label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
    label.setMinimumWidth(label.sizeHint().width())
    if tooltip:
        label.setToolTip(tooltip)
    return label


def movie_picker_row(combo: QComboBox, button: QPushButton, tooltip: str) -> QHBoxLayout:
    """The catalog picker and its Browse button on one row, under one name.

    The name is a parameter label (never clipped) buddied to the combo, and
    both share the tooltip, like every other named control. The combo must be
    allowed to shrink: its items are long acquisition names, and a combo sizes
    itself to its widest entry, which would otherwise set a ~1080px minimum on
    the whole dock. The button keeps its own short width.
    """
    label = parameter_label("Movie", tooltip)
    label.setBuddy(combo)
    combo.setToolTip(tooltip)
    allow_horizontal_shrink(combo)
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    row.addWidget(label)
    row.addWidget(combo, 1)
    row.addWidget(button)
    return row


def add_form_row(
    form: QFormLayout,
    label_text: str,
    control: QWidget,
    tooltip: str,
) -> QLabel:
    """Add a form option whose label and control expose the same help text.

    ``tooltip`` is the parameter's user-facing definition and is required: it is
    attached to both the name and the control, so hovering either explains the
    parameter without leaving Napari.
    """
    if not str(tooltip).strip():
        raise ValueError(f"Advanced parameter {label_text!r} needs a definition tooltip")
    label = parameter_label(label_text, tooltip)
    label.setBuddy(control)
    control.setToolTip(tooltip)
    form.addRow(label, control)
    return label


def add_form_check(form: QFormLayout, control: QCheckBox, tooltip: str) -> QCheckBox:
    """Add a self-labelling checkbox row, keeping its own text fully visible."""
    if not str(tooltip).strip():
        raise ValueError(f"Advanced parameter {control.text()!r} needs a definition tooltip")
    control.setToolTip(tooltip)
    control.setMinimumWidth(control.sizeHint().width())
    form.addRow(control)
    return control


def populate_clip_selector(
    combo: QComboBox,
    clips: Sequence[Any],
    minimum_frames: int = 1,
    *,
    current: Optional[Any] = None,
    default_directory: Optional[str] = None,
) -> int:
    """Fill a movie picker from a clip list. One implementation for all widgets.

    Each entry shows its frame count, because that decides whether the module can
    run at all, and carries its provenance note as the item tooltip.

    ``current`` is the path of the movie actually loaded. Honouring it is not
    cosmetic: re-populating the list -- which AGE does whenever a checkpoint
    finishes loading, to relabel entries against the new splits -- otherwise snaps
    the combo back to the default entry while the loaded movie stays put, leaving
    the picker naming a movie that is not the one in the viewer.

    Returns the selected index, or -1 when there is nothing to select. Signals are
    blocked throughout, so populating never triggers a load.
    """
    from pathlib import Path as _Path

    combo.blockSignals(True)
    try:
        combo.clear()
        if not clips:
            combo.addItem("No catalog movies available")
            combo.setEnabled(False)
            return -1
        chosen = 0
        for index, clip in enumerate(clips):
            combo.addItem(
                f"{clip.directory}  —  "
                f"{movie_frame_count_text(clip.path, minimum_frames)}"
            )
            combo.setItemData(index, clip.note, Qt.ToolTipRole)
            if current is not None and _Path(clip.path) == _Path(current):
                chosen = index
            elif (
                current is None
                and default_directory is not None
                and clip.directory == default_directory
            ):
                chosen = index
        combo.setEnabled(True)
        combo.setCurrentIndex(chosen)
        return chosen
    finally:
        combo.blockSignals(False)


class FrameRangeSelector(QWidget):
    """Entire movie or a time interval, with the interval's inclusive span beside it.

    The choice is two radio buttons; the span field is live only while "Time
    interval" is selected. :meth:`text` renders the choice in the vocabulary
    :func:`parse_frame_range` already speaks (``-1`` for the entire movie, else
    the typed span), so the widgets resolve, gate and record the range exactly
    as before, and :meth:`setText` is the inverse, so a widget puts the selector
    back to a movie's default with one call.

    The default is the module's interval, never the entire movie (owner decision
    2026-10-30): a first run is a short preview whatever the movie's length, and
    processing everything is an explicit choice. Choosing "Entire movie" greys
    the span out but keeps it for when the interval is chosen again.
    """

    changed = Signal()

    def __init__(
        self, default_interval: str, tooltip: str, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self._interval = QRadioButton("Time interval")
        self._interval.setToolTip(
            "Process the inclusive zero-based span typed beside this, such as 10-20, "
            "or one frame, such as 15."
        )
        self._entire = QRadioButton("Entire movie")
        self._entire.setToolTip("Process every frame of the loaded movie.")
        group = QButtonGroup(self)
        group.addButton(self._interval)
        group.addButton(self._entire)
        self._field = QLineEdit()
        self._field.setText(str(default_interval))
        self._field.setPlaceholderText("10-20")
        self._field.setToolTip(tooltip)
        # The span yields width to a narrowed dock (it takes the row's stretch
        # otherwise); the radio buttons keep their natural width so their text
        # is never clipped.
        allow_horizontal_shrink(self._field)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(self._interval)
        row.addWidget(self._field, 1)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(row)
        layout.addWidget(self._entire)
        self.setLayout(layout)
        self.setToolTip(tooltip)
        self._interval.setChecked(True)
        self._interval.toggled.connect(self._on_mode_toggled)
        self._field.textChanged.connect(lambda _: self.changed.emit())

    def _on_mode_toggled(self, interval: bool) -> None:
        self._field.setEnabled(bool(interval))
        self.changed.emit()

    def entire_selected(self) -> bool:
        return self._entire.isChecked()

    def set_entire(self, entire: bool) -> None:
        (self._entire if entire else self._interval).setChecked(True)

    def interval_text(self) -> str:
        """The span in the field, whichever button is selected."""
        return self._field.text()

    def text(self) -> str:
        """What :func:`parse_frame_range` receives for the current choice."""
        return FRAME_RANGE_ENTIRE_TEXT if self._entire.isChecked() else self._field.text()

    def setText(self, text: str) -> None:
        """``-1`` selects the entire movie; anything else fills and selects the interval."""
        raw = str(text).strip()
        if raw == FRAME_RANGE_ENTIRE_TEXT:
            self._entire.setChecked(True)
            return
        self._field.setText(raw)
        self._interval.setChecked(True)


class CollapsibleSection(QWidget):
    """A compact, collapsed-by-default section for nonessential controls."""

    def __init__(
        self,
        title: str,
        tooltip: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._toggle = QToolButton(self)
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(False)
        self._toggle.setArrowType(Qt.RightArrow)
        self._toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._toggle.setToolTip(tooltip)
        allow_horizontal_shrink(self._toggle)
        self._content = QWidget(self)
        self._content.hide()
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        layout.addWidget(self._toggle)
        layout.addWidget(self._content)
        self.setLayout(layout)
        allow_horizontal_shrink(self)
        self._toggle.toggled.connect(self.set_expanded)

    @property
    def content(self) -> QWidget:
        return self._content

    def set_content_layout(self, layout: Any) -> None:
        if self._content.layout() is not None:
            raise RuntimeError("Advanced section content layout is already set")
        self._content.setLayout(layout)

    def set_expanded(self, expanded: bool) -> None:
        value = bool(expanded)
        if self._toggle.isChecked() != value:
            self._toggle.setChecked(value)
        self._toggle.setArrowType(Qt.DownArrow if value else Qt.RightArrow)
        self._content.setVisible(value)

    def is_expanded(self) -> bool:
        return self._toggle.isChecked()


class ErrorPanel(QGroupBox):
    """Render exceptions in the widget instead of letting them escape.

    ``DataPathError``, ``ValueError`` and ``RuntimeError`` are ordinary outcomes
    here (missing dataset, bad axes, absent checkpoint) and must be readable
    without a terminal.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("Errors", parent)
        self._text = QTextEdit()
        self._text.setReadOnly(True)
        self._text.setMaximumHeight(140)
        layout = QVBoxLayout()
        layout.addWidget(self._text)
        self.setLayout(layout)
        allow_horizontal_shrink(self)
        self.hide()

    def clear(self) -> None:
        self._text.clear()
        self.hide()

    def show_message(self, message: str) -> None:
        self._text.setPlainText(message)
        self.show()

    def show_exception(self, exc: BaseException) -> None:
        detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        self.show_message(f"{detail}\n\n{traceback.format_exc()}" if exc.__traceback__ else detail)


class ProvenanceBanner(QGroupBox):
    """Non-dismissable provenance strip built from checkpoint metadata.

    Driven by field values, never by file names or directory layout, so it
    collapses on its own once a properly promoted checkpoint replaces a
    provisional one. ``unknown`` is styled distinctly from a clean value: a
    missing field must never read as a reassuring ``false``.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("Model provenance", parent)
        self._layout = QVBoxLayout()
        self._layout.setContentsMargins(8, 6, 8, 6)
        self._layout.setSpacing(3)
        self.setLayout(self._layout)
        allow_horizontal_shrink(self)
        self._placeholder = _wrap(QLabel("No checkpoint selected."))
        self._layout.addWidget(self._placeholder)

    def set_statements(self, statements: Sequence[ProvenanceStatement]) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        if not statements:
            self._layout.addWidget(_wrap(QLabel("No checkpoint selected.")))
            return
        for statement in statements:
            label = _wrap(QLabel(f"<b>{statement.label}:</b> {statement.value}"))
            if statement.warning:
                label.setStyleSheet("color: #b35c00;")
            if statement.verification is Verification.UNKNOWN:
                label.setToolTip("Field absent from the artifact -- not the same as a negative result.")
            self._layout.addWidget(label)


class TrainingRelationBox(QGroupBox):
    """The one place any widget answers "did this model see this movie?".

    Lives under Advanced configuration in all three widgets, below the model
    actions, because the answer is a property of the movie *and* the model
    together; the default view carries only an alert line for a warning verdict.

    Hidden until both are selected. An empty box would read as "nothing to worry
    about", which is the one thing it must never do.

    ``title`` is the group-box caption; AGE passes an empty one, because in the
    napari theme the caption overlapped the verdict line (owner request,
    2026-10-30). The tooltip states the question either way.
    """

    def __init__(
        self, parent: Optional[QWidget] = None, *, title: str = TRAINING_RELATION_TITLE
    ) -> None:
        super().__init__(title, parent)
        self.setToolTip(
            "Whether the selected movie belongs to the data that trained or selected "
            "the currently loaded model."
        )
        self._headline = _wrap(QLabel())
        self._evidence = _wrap(QLabel())
        self._evidence.setStyleSheet("color: palette(mid);")
        layout = QVBoxLayout()
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(2)
        layout.addWidget(self._headline)
        layout.addWidget(self._evidence)
        self.setLayout(layout)
        allow_horizontal_shrink(self)
        self.hide()

    def set_report(self, report: Optional[TrainingRelationReport]) -> None:
        if report is None:
            self._headline.clear()
            self._evidence.clear()
            self.hide()
            return
        self._headline.setText(f"<b>{report.headline}</b>")
        self._headline.setStyleSheet("color: #b35c00;" if report.warning else "")
        self._evidence.setText(report.evidence)
        self._evidence.setVisible(bool(report.evidence))
        self.show()

    def headline_text(self) -> str:
        return self._headline.text()

    def evidence_text(self) -> str:
        return self._evidence.text()


class RelationAlert(QLabel):
    """The default view's one-line warning that the movie is not held out.

    Shown only for a warning verdict: inside the training data, inside the
    model-selection data, or unknown. The box with every verdict, including
    "outside" and AGE's measured metric, lives under Advanced configuration.
    Hidden therefore means "nothing to warn about", never "verified outside";
    that answer is in the box.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("", parent)
        self.setWordWrap(True)
        self.setStyleSheet("color: #b35c00;")
        self.setToolTip(
            "The selected movie belongs to the data that trained or selected the loaded "
            "model, or that cannot be verified. The full relation is under Advanced "
            "configuration."
        )
        allow_horizontal_shrink(self)
        self.hide()

    def set_report(self, report: Optional[TrainingRelationReport]) -> None:
        if report is None or not report.warning:
            self.clear()
            self.hide()
            return
        text = f"<b>{report.headline}</b>"
        if report.evidence:
            text = f"{text} {report.evidence}"
        self.setText(text)
        self.show()


class RunControls(QWidget):
    """Run/Cancel pair, progress bar, and status line with one state machine.

    Emits :attr:`run_requested` and :attr:`cancel_requested`; the owning widget
    decides what those mean. Enabled state is owned here so there is exactly one
    place that can get it wrong.
    """

    run_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._run = QPushButton("Run inference")
        self._cancel = QPushButton("Cancel")
        self._run_tooltip = (
            "Run inference over the resolved frame range with the loaded movie and model."
        )
        self._run.setToolTip(self._run_tooltip)
        self._cancel.setToolTip("Request cancellation at the next safe inference checkpoint.")
        allow_horizontal_shrink(self._run)
        allow_horizontal_shrink(self._cancel)
        self._cancel.setEnabled(False)
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setToolTip("Progress through the frames selected for this run.")
        self._status = _wrap(QLabel("Idle."))
        self._blocked_reason = ""
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(6)
        buttons.addWidget(self._run)
        buttons.addWidget(self._cancel)
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        # Status first. It carries readiness ("Ready for inference."), the reason
        # Run is disabled, and the running progress message -- all of which are
        # things to read *before* pressing the button, not after it.
        layout.addWidget(self._status)
        layout.addLayout(buttons)
        layout.addWidget(self._progress)
        self.setLayout(layout)
        self._run.clicked.connect(self.run_requested.emit)
        self._cancel.clicked.connect(self._on_cancel)

    def _on_cancel(self) -> None:
        self._cancel.setEnabled(False)
        self._status.setText("Cancelling at the next tile batch...")
        self.cancel_requested.emit()

    def set_blocked(self, reason: str) -> None:
        """Disable Run with an actionable reason rather than failing mid-run."""
        self._blocked_reason = reason
        self._run.setEnabled(not reason)
        self._run.setToolTip(reason or self._run_tooltip)
        if reason:
            self._status.setText(reason)
        elif self._status.text().startswith(("Cannot", "Refusing", "AGE ", "BUD ", "SEG ", "TOT ")):
            self._status.setText("Ready.")

    def set_running(self, running: bool) -> None:
        self._run.setEnabled(not running and not self._blocked_reason)
        self._cancel.setEnabled(running)
        if running:
            self._progress.setValue(0)

    def set_progress(self, completed: int, total: int, message: str = "") -> None:
        self._progress.setRange(0, max(int(total), 1))
        self._progress.setValue(int(completed))
        if message:
            self._status.setText(message)

    def set_status(self, message: str) -> None:
        self._status.setText(message)

    def reset(self, message: str = "Idle.") -> None:
        self.set_running(False)
        self._progress.setValue(0)
        self._status.setText(message)


class MemoryNotice(QLabel):
    """Show the RAM estimate only as an alert.

    Owner request, 2026-10-30: the line appears only when the run needs more than
    20% of the available RAM (:func:`memory_alert_needed`), in orange, or in red
    when the run is refused. The text is kept up to date while hidden.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("", parent)
        self.setWordWrap(True)
        allow_horizontal_shrink(self)
        self.hide()

    def set_estimate(self, estimate: Optional[MemoryEstimate]) -> None:
        if estimate is None:
            self.hide()
            return
        self.setText(estimate.message)
        refused = estimate.verdict is MemoryVerdict.REFUSE
        self.setStyleSheet("color: #b00020;" if refused else "color: #b35c00;")
        self.setVisible(memory_alert_needed(estimate))


def confirm(parent: Optional[QWidget], title: str, message: str) -> bool:
    """Modal yes/no confirmation."""
    answer = QMessageBox.question(
        parent, title, message, QMessageBox.Yes | QMessageBox.No, QMessageBox.No
    )
    return answer == QMessageBox.Yes


def confirm_trust(parent: Optional[QWidget], message: str) -> bool:
    """Confirm before deserializing a checkpoint from outside the model roots.

    Both loaders execute arbitrary Python, so this must precede the load, not
    follow it. Hashing afterwards does not mitigate code that already ran.
    """
    return confirm(parent, "Trust this checkpoint?", message)


def pick_file(parent: Optional[QWidget], caption: str, filter_text: str) -> Optional[str]:
    path, _ = QFileDialog.getOpenFileName(parent, caption, "", filter_text)
    return path or None


def pick_directory(parent: Optional[QWidget], caption: str) -> Optional[str]:
    path = QFileDialog.getExistingDirectory(parent, caption)
    return path or None


class _GpuCheck(QObject):
    """Tells the interface thread that the check of the graphics card has ended."""

    done = Signal()


_gpu_check: Optional[_GpuCheck] = None
_gpu_check_thread: Optional[threading.Thread] = None


def _start_gpu_check() -> _GpuCheck:
    """Start the one check of this process, off the interface thread: it takes a few seconds."""
    global _gpu_check, _gpu_check_thread
    if _gpu_check is None:
        relay = _GpuCheck()

        def _run() -> None:
            _device.cached_probe()
            try:
                relay.done.emit()
            except RuntimeError:  # the application closed meanwhile
                pass

        # Not a daemon: a process that ends during the check waits for it instead of
        # tearing the driver down in the middle of its start.
        thread = threading.Thread(target=_run, name="branch-gpu-check")
        _gpu_check, _gpu_check_thread = relay, thread
        thread.start()
    return _gpu_check


def _wait_for_gpu_check() -> "_device.DeviceProbe":
    """The outcome of the check, waiting for it when it is still running."""
    thread = _gpu_check_thread
    if thread is not None and thread.is_alive():
        thread.join()
    return _device.cached_probe()


_DEVICE_LABELS = {_device.AUTO: "Automatic", _device.CPU: "CPU", _device.CUDA: "GPU"}
_NO_CARD = _device.DeviceProbe(False, False, "this PyTorch sees no NVIDIA card")


class DeviceSelector(QComboBox):
    """Automatic, CPU or GPU, and the device a run will really use.

    ``torch.cuda.is_available()`` is not trusted: the card is checked with a
    real computation (:mod:`branch_napari._device`), once per process and off
    the interface thread. Automatic takes the GPU only when that check passes
    and the PyTorch build is one BRANCH was measured with (owner decision,
    2026-12-14). The selector owns the pieces a dock places:

    * itself, for the Advanced form;
    * ``note``, the device in use and why, under Advanced;
    * ``alert``, the same sentence in the default view, shown only when it is a warning;
    * ``diagnostics_button``, under Advanced;
    * ``retry_button``, hidden until a run fails on the GPU.

    ``resolved`` is emitted when the device a run would use may have changed:
    another choice, or the end of the check.
    """

    resolved = Signal()
    cpu_retry_requested = Signal()

    def __init__(self, devices: Sequence[str], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._has_card = _device.CUDA in devices
        # A processor-only PyTorch cannot see a card that is there. The driver is then
        # asked, in the same background check, so that the person can be told.
        self._ask_driver = not self._has_card and _device.torch_build()[1] is None
        self._queued: List[Callable[[], None]] = []
        for request in _device.CHOICES:
            if request != _device.CUDA or self._has_card:
                self.addItem(_DEVICE_LABELS[request], request)
        self.note = note_label()
        self.note.setToolTip("The device the next run uses, and why.")
        self.alert = wrapped_label()
        self.alert.setToolTip(
            "Why the next run does not use the device that was asked for, or uses it with a reservation."
        )
        # It can hold a line to type: let the person select and copy it.
        self.alert.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.alert.hide()
        # A narrow dock cuts a long command on screen: this copies it whole.
        self.copy_line_button = QPushButton("Copy that line")
        self.copy_line_button.setToolTip(
            "Copy the line given above to the clipboard, to paste into a terminal once napari is closed."
        )
        allow_horizontal_shrink(self.copy_line_button)
        self.copy_line_button.clicked.connect(self._copy_line)
        self.copy_line_button.hide()
        self.diagnostics_button = QPushButton("Copy diagnostics")
        self.diagnostics_button.setToolTip(
            "Copy a description of this installation to the clipboard, to paste into a message: versions, "
            "graphics card, the device in use and why. Nothing is sent, and no personal folder name is included."
        )
        allow_horizontal_shrink(self.diagnostics_button)
        self.diagnostics_button.clicked.connect(self._copy_diagnostics)
        self.retry_button = QPushButton("Run again on the CPU")
        self.retry_button.setToolTip(
            "The last run failed on the GPU. This sets the inference device to CPU and runs the same "
            "analysis again from the start; nothing of the failed run is kept."
        )
        allow_horizontal_shrink(self.retry_button)
        self.retry_button.clicked.connect(self._on_retry)
        self.retry_button.hide()
        self.currentIndexChanged.connect(lambda _index: self._on_changed())
        if (self._has_card or self._ask_driver) and _device.probe_if_known() is None:
            _start_gpu_check().done.connect(self._on_check_done)
            if _device.probe_if_known() is not None:
                # The check ended between the two lines above, so its signal was missed.
                QTimer.singleShot(0, self._on_check_done)
        self._refresh_texts()

    # ------------------------------------------------------------- the request

    def request(self) -> str:
        return str(self.currentData())

    def set_request(self, request: str) -> None:
        index = self.findData(request)
        if index < 0:
            raise ValueError(f"this installation offers no device {request!r}")
        self.setCurrentIndex(index)

    # -------------------------------------------------------------- the answer

    def _probe_if_known(self) -> Optional["_device.DeviceProbe"]:
        if self.request() == _device.CPU or not (self._has_card or self._ask_driver):
            return _NO_CARD  # the card is not asked for, or PyTorch would see one: nothing to wait for
        return _device.probe_if_known()

    def pending(self) -> bool:
        """Whether the request cannot be answered yet: the check of the card is still running."""
        return self._probe_if_known() is None

    def choice_if_known(self) -> Optional["_device.DeviceChoice"]:
        probe = self._probe_if_known()
        return None if probe is None else _device.choose_device(self.request(), probe)

    def choice(self) -> "_device.DeviceChoice":
        """What a run uses. Waits for the check when it is still running (a few seconds, once)."""
        probe = self._probe_if_known()
        if probe is None:
            probe = _wait_for_gpu_check()
        return _device.choose_device(self.request(), probe)

    def device(self) -> Optional[str]:
        """``"cpu"`` or ``"cuda"``; ``None`` when the GPU was asked for and cannot compute."""
        return self.choice().device

    def load_device(self) -> str:
        """Where to load a model: the run device, or the CPU while the request cannot be met."""
        return self.device() or _device.CPU

    def blocked_reason(self) -> str:
        """Why Run must wait, or nothing. Never waits for the check."""
        if self._queued:
            return "Checking the graphics card before loading the models..."
        choice = self.choice_if_known()
        return choice.reason if choice is not None and choice.device is None else ""

    # ------------------------------------------------- waiting for the check

    def when_known(self, action: Callable[[], None]) -> None:
        """Do ``action`` now, or when the check of the card has ended."""
        if self.pending():
            self._queued.append(action)
        else:
            action()

    def _on_check_done(self) -> None:
        try:
            self._on_changed()
        except RuntimeError:  # the dock was closed while the card was checked
            pass

    def _on_changed(self) -> None:
        self.withdraw_cpu_retry()
        self._refresh_texts()
        if not self.pending():
            queued, self._queued = self._queued, []
            for action in queued:
                action()
        self.resolved.emit()

    def _refresh_texts(self) -> None:
        choice = self.choice_if_known()
        if choice is None:
            self.note.setText("Checking the graphics card...")
            self.alert.hide()
            self.copy_line_button.hide()
            return
        self.note.setText(choice.reason)
        self.alert.setText(choice.reason)
        self.alert.setStyleSheet("color: #b00020;" if choice.device is None else "color: #b35c00;")
        self.alert.setVisible(bool(choice.alert))
        self.copy_line_button.setVisible(bool(choice.alert and choice.command))

    # ----------------------------------------------------------- CPU retry

    def offer_cpu_retry(self) -> None:
        """After a run that failed on the GPU: offer the same run on the CPU."""
        self.retry_button.show()

    def withdraw_cpu_retry(self) -> None:
        self.retry_button.hide()

    def _on_retry(self) -> None:
        self.set_request(_device.CPU)  # withdraws the offer and lets the dock reload its models
        self.cpu_retry_requested.emit()

    # --------------------------------------------------------- diagnostics

    def diagnostics_text(self) -> str:
        checked = self._has_card or self._ask_driver
        return _device.diagnostics(self.choice(), _device.probe_if_known() if checked else _NO_CARD)

    def _copy_line(self) -> None:
        choice = self.choice_if_known()
        line = choice.command if choice is not None else ""
        if not line:
            return
        clipboard = QApplication.clipboard()
        clipboard.setText(line)
        if clipboard.text() == line:
            self.copy_line_button.setText("Line copied")
            QTimer.singleShot(2500, self._restore_copy_line_text)
        else:
            self._show_diagnostics(line, "The line to type")

    def _restore_copy_line_text(self) -> None:
        try:
            self.copy_line_button.setText("Copy that line")
        except RuntimeError:  # the dock was closed meanwhile
            pass

    def _copy_diagnostics(self) -> None:
        text = self.diagnostics_text()
        clipboard = QApplication.clipboard()
        clipboard.setText(text)
        if clipboard.text() == text:
            self.diagnostics_button.setText("Diagnostics copied")
            QTimer.singleShot(2500, self._restore_diagnostics_text)
        else:
            # Another program holds the clipboard: show the text so it can be selected and copied.
            self._show_diagnostics(text)

    def _show_diagnostics(self, text: str, title: str = "BRANCH diagnostics") -> None:
        dialog = QDialog(self.window())
        dialog.setWindowTitle(title)
        note = _wrap(QLabel("The clipboard is not available. Select the text below and copy it."))
        body = QTextEdit()
        body.setReadOnly(True)
        body.setPlainText(text)
        close = QPushButton("Close")
        close.clicked.connect(dialog.accept)
        layout = QVBoxLayout()
        for widget in (note, body, close):
            layout.addWidget(widget)
        dialog.setLayout(layout)
        dialog.setMinimumSize(520, 360)
        self._diagnostics_dialog = dialog  # kept, or the window would close at once
        dialog.show()

    def _restore_diagnostics_text(self) -> None:
        try:
            self.diagnostics_button.setText("Copy diagnostics")
        except RuntimeError:  # the dock was closed meanwhile
            pass


def device_selector(devices: Sequence[str]) -> DeviceSelector:
    return DeviceSelector(devices)


def open_folder(path: Any) -> bool:
    """Show a folder in the system's file manager."""
    return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))))


class OpenResultsButton(QPushButton):
    """"Open results folder": appears with the saved-results line and leaves with it."""

    def __init__(self, saved_note: QLabel, parent: Optional[QWidget] = None) -> None:
        super().__init__("Open results folder", parent)
        self._folder: Optional[str] = None
        self.setToolTip("Show the folder of the last saved run in the file manager.")
        allow_horizontal_shrink(self)
        self.clicked.connect(self._open)
        saved_note.installEventFilter(self)
        self.hide()

    def set_folder(self, folder: Any) -> None:
        self._folder = str(folder)
        self.setToolTip(f"Show {self._folder} in the file manager.")
        self.show()

    def folder(self) -> Optional[str]:
        return self._folder

    def _open(self) -> None:
        if self._folder is not None:
            open_folder(self._folder)

    def eventFilter(self, watched: Any, event: Any) -> bool:  # noqa: N802 (Qt name)
        # Hide when the line is on screen, HideToParent when its dock is not shown yet.
        if event.type() in (QEvent.Hide, QEvent.HideToParent):
            self._folder = None
            self.hide()
        return False


def change_results_folder(parent: QWidget, errors: "ErrorPanel") -> bool:
    """Ask for a results folder, check it can be written to, and use it for every dock of this session."""
    chosen = pick_directory(parent, "Choose the folder that receives the results")
    if not chosen:
        return False
    try:
        set_results_folder(chosen)
    except OSError as exc:
        errors.show_message(str(exc))
        return False
    return True


def change_results_button() -> QPushButton:
    button = QPushButton("Change results folder...")
    button.setToolTip(
        "Choose where runs are saved. The choice holds for every BRANCH dock until napari is closed; "
        "a folder that cannot be written to is refused here, before any run."
    )
    allow_horizontal_shrink(button)
    return button


class GetModelsDialog(QDialog):
    """Download the published models, or install them from a ZIP the person already has.

    The dock stays compact: everything a person should read before a 2.4 GB
    download (what it is, the licence, the size, the folder and its free space)
    is here, shown only when asked for. Nothing starts before a button is
    pressed. The archive is verified against its published checksums and every
    model against the registry before it is installed; an interrupted download
    is kept and resumed.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("BRANCH models")
        self.installed = False
        self._worker: Any = None
        self._token: Any = None
        self._text = _wrap(QLabel())
        self._text.setOpenExternalLinks(True)
        self._text.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self._space = _wrap(QLabel())
        self._progress = QProgressBar()
        self._progress.setRange(0, 1000)
        self._progress.hide()
        self._status = _wrap(QLabel())
        self._download = QPushButton()
        self._import = QPushButton("Import a ZIP...")
        self._import.setToolTip("Install the models from a copy of the archive that is already on this computer.")
        self._stop = QPushButton("Stop")
        self._stop.setToolTip("Stop the download. What was received is kept and the next download resumes it.")
        self._stop.hide()
        self._remove = QPushButton()
        self._remove.setToolTip("Delete the downloaded archive. The installed models are not touched.")
        self._remove.hide()
        self._close = QPushButton("Close")
        buttons = QHBoxLayout()
        for button in (self._download, self._import, self._stop, self._remove, self._close):
            buttons.addWidget(button)
        layout = QVBoxLayout()
        for widget in (self._text, self._space, self._progress, self._status):
            layout.addWidget(widget)
        layout.addLayout(buttons)
        self.setLayout(layout)
        self.setMinimumWidth(520)
        self._download.clicked.connect(self._on_download)
        self._import.clicked.connect(self._on_import)
        self._stop.clicked.connect(self._on_stop)
        self._remove.clicked.connect(self._on_remove)
        self._close.clicked.connect(self.accept)
        self.refresh()

    # ------------------------------------------------------------- state

    def refresh(self) -> None:
        """Read the model folder again and describe what a download would do."""
        from branch.models.snapshot import plan_snapshot

        self._plan = plan = plan_snapshot()
        identity = plan.identity
        # A link colour that reads on napari's dark and light themes alike.
        link = 'style="color: #4da3ff;"'
        self._text.setText(
            "<b>Pretrained BRANCH models</b><br>"
            "Four models: membrane and soma segmentation (SEG), new-branch detection (BUD) and "
            "branch age (AGE). They are published with the BRANCH record on Zenodo, "
            f'<a {link} href="{identity.record_url}">DOI {identity.doi}</a>.<br>'
            f'Licence: <a {link} href="{identity.license_url}">{identity.license_name}</a> '
            "(attribution, non-commercial use). For another use, contact the authors through the record page."
        )
        # A long path has no space to wrap at: allow a break after each separator.
        folder = str(plan.root).replace("\\", "\\\u200b").replace("/", "/\u200b")
        lines = [f"Folder: {folder}"]
        if plan.complete:
            lines.append("All four models are installed.")
        else:
            lines.append("Missing: " + ", ".join(plan.missing_aliases) + ".")
            if plan.archive_present:
                lines.append("The archive is already downloaded; only the installation remains.")
            elif plan.bytes_already_downloaded:
                lines.append(
                    f"Already received: {format_gigabytes(plan.bytes_already_downloaded)}; the download resumes."
                )
            lines.append(
                f"To download: {format_gigabytes(plan.bytes_to_download)}. Space needed in that folder: "
                f"{format_gigabytes(plan.bytes_needed)} (the archive and the models). "
                f"Free: {format_gigabytes(plan.free_bytes)}."
            )
            if not plan.enough_space:
                lines.append("<b>Not enough free space in that folder.</b> Free some, or set another "
                             "model folder with the VALIDATION_MODEL_ROOT variable before starting napari.")
        self._space.setText("<br>".join(lines))
        self._download.setText(
            "Install from the downloaded archive" if plan.archive_present
            else f"Download and install ({format_gigabytes(plan.bytes_to_download)})"
        )
        self._download.setEnabled(not plan.complete and plan.enough_space)
        self._import.setEnabled(not plan.complete)
        archive_there = plan.archive.is_file()
        self._remove.setVisible(plan.complete and archive_there)
        self._remove.setText(f"Delete the downloaded archive ({format_gigabytes(identity.byte_size)})")

    def _set_running(self, running: bool) -> None:
        for button in (self._download, self._import, self._close, self._remove):
            button.setEnabled(not running)
        self._stop.setVisible(running and self._token is not None)
        self._stop.setEnabled(True)
        self._progress.setVisible(running)

    # ------------------------------------------------------------ actions

    def _start(self, archive: Optional[str]) -> None:
        from ._worker import CancellationToken, as_thread_worker, get_models_steps

        self._token = CancellationToken() if archive is None else None
        self._progress.setValue(0)
        self._status.setText("Installing from the archive..." if archive else "Starting the download...")
        self._set_running(True)
        worker = as_thread_worker(get_models_steps)(archive=archive, cancelled=self._token)
        self._worker = worker
        worker.yielded.connect(self._on_progress)
        worker.returned.connect(self._on_returned)
        worker.errored.connect(self._on_error)
        worker.finished.connect(self._on_finished)
        worker.start()

    def _on_download(self) -> None:
        self._start(None)

    def _on_import(self) -> None:
        path = pick_file(self, "Choose the models archive", "ZIP archive (*.zip)")
        if path:
            self._start(path)

    def _on_stop(self) -> None:
        if self._token is not None:
            self._token.cancel()
            self._stop.setEnabled(False)
            self._status.setText("Stopping...")

    def _on_remove(self) -> None:
        try:
            self._plan.archive.unlink()
            self._status.setText("The downloaded archive was deleted. The installed models are unchanged.")
        except OSError as exc:
            self._status.setText(f"The archive could not be deleted: {exc}")
        self.refresh()

    def _on_progress(self, record: Any) -> None:
        done, total = record
        if total:
            self._progress.setValue(int(1000 * done / total))
            self._status.setText(
                f"Downloading: {format_gigabytes(done)} of {format_gigabytes(total)}"
                if done < total else "Verifying the archive and installing the models..."
            )

    def _on_returned(self, results: Any) -> None:
        names = ", ".join(item.alias for item in results or ())
        self.installed = True
        self._status.setText(f"<b>Installed and verified:</b> {names}. The open BRANCH docks are reloading them.")
        notify_models_installed()

    def _on_error(self, exc: BaseException) -> None:
        from ._worker import worker_error

        exc = worker_error(exc)
        detail = "".join(traceback.format_exception_only(type(exc), exc)).strip().split(": ", 1)[-1]
        self._status.setText(f"<b>Not installed.</b> {detail}")

    def _on_finished(self) -> None:
        self._worker = None
        self._token = None
        self._set_running(False)
        self.refresh()

    def reject(self) -> None:  # Escape or the window's close button
        if self._worker is not None:
            self._on_stop()
            return
        super().reject()


def get_models(parent: Optional[QWidget] = None) -> bool:
    """Open the dialog; return whether models were installed while it was open."""
    dialog = GetModelsDialog(parent)
    dialog.exec_()
    return dialog.installed


def get_models_button(parent: QWidget) -> QPushButton:
    """The dock's "Get models..." button: hidden until a model is found missing."""
    from ._worker import GET_MODELS_BUTTON_TEXT

    button = QPushButton(GET_MODELS_BUTTON_TEXT)
    button.setToolTip(
        "Download the pretrained models from the BRANCH record on Zenodo (2.4 GB), "
        "or install them from a ZIP you already have."
    )
    allow_horizontal_shrink(button)
    button.clicked.connect(lambda: get_models(parent))
    button.hide()
    return button


def separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line


__all__ = [
    "CollapsibleSection", "ErrorPanel", "FrameRangeSelector", "MemoryNotice",
    "ProvenanceBanner", "RelationAlert", "RunControls", "TrainingRelationBox",
    "add_form_check", "add_form_row", "allow_horizontal_shrink",
    "DeviceSelector", "GetModelsDialog", "compact_form_layout", "confirm", "confirm_trust",
    "device_selector",
    "OpenResultsButton", "change_results_button", "change_results_folder",
    "get_models", "get_models_button", "open_folder", "results_folder",
    "movie_picker_row", "note_label", "parameter_label",
    "pick_directory", "pick_file", "populate_clip_selector",
    "separator", "wrapped_label",
    # re-exported Qt pieces the widgets build with
    "QCheckBox", "QComboBox", "QDoubleSpinBox", "QFormLayout", "QGridLayout", "QGroupBox",
    "QHBoxLayout", "QLabel", "QLineEdit", "QPushButton", "QSpinBox", "QTimer",
    "QToolButton", "QVBoxLayout", "QWidget", "Qt",
]
