"""Qt chrome for the BRANCH Napari widgets.

Everything here needs a Qt binding; nothing here makes scientific decisions.
Imported only from the widget modules, which napari itself imports lazily, so a
base environment without Qt can still use :mod:`branch_napari._core` and
:mod:`branch_napari._worker`.

Uses ``qtpy`` so the plugin does not pin a specific Qt binding.
"""

from __future__ import annotations

import traceback
from typing import Any, Optional, Sequence

from qtpy.QtCore import QTimer, Qt, Signal
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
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

from ._core import (
    FRAME_RANGE_ENTIRE_TEXT,
    TRAINING_RELATION_TITLE,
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


def device_selector(devices: Sequence[str]) -> QComboBox:
    box = QComboBox()
    box.addItems(list(devices))
    if "cuda" in devices:
        box.setCurrentText("cuda")
    return box


def separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.HLine)
    line.setFrameShadow(QFrame.Sunken)
    return line


__all__ = [
    "CollapsibleSection", "ErrorPanel", "FrameRangeSelector", "MemoryNotice",
    "ProvenanceBanner", "RelationAlert", "RunControls", "TrainingRelationBox",
    "add_form_check", "add_form_row", "allow_horizontal_shrink",
    "compact_form_layout", "confirm", "confirm_trust", "device_selector",
    "movie_picker_row", "note_label", "parameter_label",
    "pick_directory", "pick_file", "populate_clip_selector",
    "separator", "wrapped_label",
    # re-exported Qt pieces the widgets build with
    "QCheckBox", "QComboBox", "QDoubleSpinBox", "QFormLayout", "QGridLayout", "QGroupBox",
    "QHBoxLayout", "QLabel", "QLineEdit", "QPushButton", "QSpinBox", "QTimer",
    "QToolButton", "QVBoxLayout", "QWidget", "Qt",
]
