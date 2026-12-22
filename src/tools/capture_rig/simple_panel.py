"""Simple mode for the Capture Rig: a five-step guided shell (#16849, P0a).

:class:`ModeShell` stacks the guided :class:`SimplePanel` and the Advanced tile
in one ``QStackedWidget`` over the *same* ``CaptureRigWidget`` controller, so a
mode switch flips the visible page and never rebinds a camera. The mode is kept
in ``QSettings`` under :data:`MODE_KEY`.

P0b interface (#16850, the only coupling): ``set_step_widget(step, widget)``
installs Record / Review; ``go_to`` / ``current_step`` navigate;
``report_error(message, details)`` feeds the banner. Steps 2-3 (#16854) are
:class:`AssignStep` and :class:`CalibrateStep`, driven by the pure logic in
:mod:`.simple_steps`; the Simple-mode action labels follow in a later slice.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from enum import Enum, IntEnum
from typing import Any

from PyQt6.QtCore import QSettings, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.core.contracts import require
from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import styling
from .flow_layout import FlowLayout
from .layout_model import SourceRef
from .multiview import bgr_to_pixmap
from .preview import CameraState, PreviewPanel
from .session import SessionMedia
from .simple_steps import (
    AssignmentRow,
    CalibrationEvidence,
    CalibrationVerdict,
    CameraAssignment,
    SimpleStepsError,
    SimpleStepsSettings,
    assignment_rows,
    calibration_evidence,
    duplicate_roles,
    load_simple_steps_settings,
    resolve_calibration_verdict,
    verdict_label,
    verdict_may_report_pass,
)


class Mode(str, Enum):
    SIMPLE = "simple"
    ADVANCED = "advanced"


Step = IntEnum("Step", "CONNECT ASSIGN CALIBRATE RECORD REVIEW", start=0)


MODE_KEY = "capture_rig/mode"
DEFAULT_MODE = Mode.SIMPLE
BIND_TIMEOUT_S = 45.0  # bounded wait for a live camera before offering a rescan
NO_CAMERAS_TEXT = "No cameras found - Rescan"
DETAIL_LINES = 40  # recent command output kept for "Show details"
STEP_TITLES = ("Connect", "Assign views and exposure", "Calibrate", "Record", "Review")
_CHIP_KIND = dict(zip(CameraState, ("ok", "warning", "neutral"), strict=True))
_THUMB_WIDTH = 160


def _button_row(
    labels: Mapping[Any, str], on_click: Callable[[Any], None]
) -> tuple[QWidget, dict[Any, QPushButton]]:
    """A wrapping row of buttons (wraps, so it never widens the tile)."""
    row = QWidget()
    flow = FlowLayout(row, spacing=LayoutMetrics.SPACING_SM)
    buttons: dict[Any, QPushButton] = {}
    for key, label in labels.items():
        buttons[key] = QPushButton(label)
        buttons[key].clicked.connect(lambda _=False, k=key: on_click(k))
        flow.addWidget(buttons[key])
    return row, buttons


def _page(*widgets: QWidget) -> QWidget:
    page = QWidget()
    layout = QVBoxLayout(page)
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch(1)
    return page


class ErrorBanner(QFrame):
    """One persistent inline banner; failures stack, nothing auto-clears."""

    def __init__(self) -> None:
        super().__init__()
        self._count = 0
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.PlainText)  # messages carry raw errors
        self.label.setStyleSheet(styling.chip_style("record"))
        self.details_button = QPushButton("Show details")
        self.details_button.setCheckable(True)
        dismiss = QPushButton("Dismiss")
        dismiss.clicked.connect(self.clear)
        self.detail_view = QPlainTextEdit()
        self.detail_view.setReadOnly(True)
        self.detail_view.hide()
        self.details_button.toggled.connect(self.detail_view.setVisible)
        row = QHBoxLayout()
        for widget in (self.label, self.details_button, dismiss):
            row.addWidget(widget, 1 if widget is self.label else 0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addWidget(self.detail_view)
        self.hide()

    def report(self, message: str, details: str = "") -> None:
        """Show ``message``. Precondition: it is not blank."""
        require(message.strip() != "", "an error banner needs a message")
        self._count += 1
        suffix = f" ({self._count} failures)" if self._count > 1 else ""
        self.label.setText(message + suffix)
        self.detail_view.appendPlainText(f"{message}\n{details}".rstrip())
        self.show()

    def clear(self) -> None:
        """Only the operator clears the banner (Dismiss)."""
        self._count = 0
        self.detail_view.clear()
        self.details_button.setChecked(False)
        self.hide()

    def text(self) -> str:
        """The banner's one-line message."""
        return self.label.text()

    def details(self) -> str:
        """The banner's expandable details text."""
        return self.detail_view.toPlainText()


class CameraChips(QWidget):
    """Thumbnails with Live / Stalled / Missing chips from the stall detector.

    No polling of its own: it redraws on the preview's ``state_changed`` and
    ``cameras_changed`` signals; one single-shot timer bounds the bind wait.
    """

    def __init__(self, preview: PreviewPanel) -> None:
        super().__init__()
        self._preview = preview
        self._chips: dict[str, QLabel] = {}
        self._thumbs: dict[str, QLabel] = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(int(BIND_TIMEOUT_S * 1000))
        self._timer.timeout.connect(self._bind_timed_out)
        self._cells = QWidget()
        self._flow = FlowLayout(self._cells, spacing=LayoutMetrics.SPACING_SM)
        self.rescan = QPushButton(NO_CAMERAS_TEXT)
        self.rescan.hide()
        self.hud = preview.new_hud()  # live frame rate, drops, sync, verdict
        layout = QVBoxLayout(self)
        layout.addWidget(self.hud)
        layout.addWidget(self._cells)
        layout.addWidget(self.rescan)
        preview.state_changed.connect(lambda _active: self.refresh())
        preview.cameras_changed.connect(self.refresh)

    def set_bind_timeout(self, seconds: float) -> None:
        """Set how long binding may take before a chip reads as failed."""
        require(seconds > 0, "bind timeout must be positive", seconds)
        self._timer.setInterval(int(seconds * 1000))

    def begin_bind(self) -> None:
        """Start the bounded wait for at least one live camera."""
        self.rescan.hide()
        self._timer.start()

    def _bind_timed_out(self) -> None:
        if CameraState.LIVE not in self.states().values():
            self.rescan.show()

    def states(self) -> dict[str, CameraState]:
        """``{view: state}`` of every camera, from the preview."""
        return self._preview.camera_states()

    def chip_text(self, view: str) -> str:
        """The text on ``view``'s chip."""
        return self._chips[view].text()

    def refresh(self) -> None:
        """Add a chip for any new view and update every chip from its state."""
        states = self.states()
        for view, state in states.items():
            if view not in self._chips:
                self._add(view)
            self._chips[view].setText(f"{view}: {state.value}")
            self._chips[view].setStyleSheet(styling.chip_style(_CHIP_KIND[state]))
            frame = self._preview.frame_for(SourceRef(kind="live", view=view))
            if frame is not None:
                thumb = bgr_to_pixmap(frame).scaledToWidth(_THUMB_WIDTH)
                self._thumbs[view].setPixmap(thumb)
        if CameraState.LIVE in states.values():
            self._timer.stop()
            self.rescan.hide()

    def _add(self, view: str) -> None:
        cell = QWidget()
        column = QVBoxLayout(cell)
        self._thumbs[view], self._chips[view] = QLabel(), QLabel()
        self._chips[view].setTextFormat(Qt.TextFormat.PlainText)
        column.addWidget(self._thumbs[view])
        column.addWidget(self._chips[view])
        self._flow.addWidget(cell)


class AssignStep(QWidget):
    """Step 2: one angle dropdown (FO/DTL/OH) and auto-exposure toggle per camera.

    Display text and validation come from :mod:`.simple_steps` (DRY): the
    widgets only hold the operator's choices and read them back out as
    :class:`~.simple_steps.CameraAssignment` rows.
    """

    def __init__(self, settings: SimpleStepsSettings) -> None:
        super().__init__()
        require(settings is not None, "AssignStep needs validated step settings")
        self._settings = settings
        self._order: list[str] = []
        self._roles: dict[str, QComboBox] = {}
        self._auto: dict[str, QCheckBox] = {}
        self._row_widgets: list[QWidget] = []
        self._rows_box = QVBoxLayout()
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setTextFormat(Qt.TextFormat.PlainText)
        self.warning.setStyleSheet(styling.chip_style("warning"))
        self.warning.hide()
        layout = QVBoxLayout(self)
        layout.addLayout(self._rows_box)
        layout.addWidget(self.warning)
        layout.addStretch(1)

    def set_cameras(self, views: Sequence[str]) -> None:
        """Show one row per ``views`` entry, preserving choices already made."""
        previous = {
            a.camera_id: (a.role, bool(a.auto_exposure)) for a in self.assignments()
        }
        self._order = list(views)
        # Each row lives in a container widget (like CameraChips._add):
        # deleting the container deletes its label/combo/check children,
        # so repeated visits cannot leak QLabel children onto this step.
        for old_combo in self._roles.values():
            with suppress(TypeError):
                old_combo.currentIndexChanged.disconnect()
        for old_check in self._auto.values():
            with suppress(TypeError):
                old_check.toggled.disconnect()
        for row_widget in self._row_widgets:
            self._rows_box.removeWidget(row_widget)
            row_widget.deleteLater()
        self._row_widgets = []
        self._roles, self._auto = {}, {}
        for view in self._order:
            cell = QWidget()
            row = QHBoxLayout(cell)
            combo = QComboBox()
            combo.addItem(self._settings.unavailable_text, "")
            for role_key, label in self._settings.role_items():
                combo.addItem(label, role_key)
            combo.currentIndexChanged.connect(lambda _i: self._refresh_warning())
            check = QCheckBox(self._settings.auto_exposure_label)
            check.toggled.connect(lambda _on: self._refresh_warning())
            self._roles[view] = combo
            self._auto[view] = check
            if view in previous:
                role, auto = previous[view]
                combo.blockSignals(True)
                check.blockSignals(True)
                self._select(combo, role or "")
                check.setChecked(auto)
                combo.blockSignals(False)
                check.blockSignals(False)
            row.addWidget(QLabel(view))
            row.addWidget(combo)
            row.addWidget(check)
            self._rows_box.addWidget(cell)
            self._row_widgets.append(cell)
        self._refresh_warning()

    @staticmethod
    def _select(combo: QComboBox, role_key: str) -> None:
        """Select the combo entry whose data is ``role_key``."""
        for index in range(combo.count()):
            if combo.itemData(index) == role_key:
                combo.setCurrentIndex(index)
                return
        raise AssertionError(f"combo has no entry for role {role_key!r}")

    def _row(self, camera_id: str) -> tuple[QComboBox, QCheckBox]:
        """Return the widgets for ``camera_id``; precondition: it is shown."""
        require(camera_id in self._roles, "camera not shown in Step 2", camera_id)
        return self._roles[camera_id], self._auto[camera_id]

    def set_role(self, camera_id: str, role_key: str) -> None:
        """Assign angle ``role_key`` (FO/DTL/OH) to ``camera_id``."""
        require(role_key in self._settings.roles, "unknown angle role", role_key)
        combo, _check = self._row(camera_id)
        self._select(combo, role_key)
        self._refresh_warning()

    def set_auto_exposure(self, camera_id: str, on: bool) -> None:
        """Set ``camera_id``'s auto-exposure toggle to ``on``."""
        require(isinstance(on, bool), "auto-exposure toggle must be a bool", on)
        _combo, check = self._row(camera_id)
        check.setChecked(on)
        self._refresh_warning()

    def assignments(self) -> list[CameraAssignment]:
        """The operator's choices as Step 2 assignment rows, in shown order."""
        result: list[CameraAssignment] = []
        for view in self._order:
            combo, check = self._roles[view], self._auto[view]
            role = str(combo.currentData() or "") or None
            result.append(
                CameraAssignment(
                    camera_id=view,
                    role=role,
                    auto_exposure=check.isChecked(),
                    exposure=None,
                )
            )
        return result

    def rows(self) -> list[AssignmentRow]:
        """Display rows for the current choices (shared Step 2 formatting)."""
        return assignment_rows(self.assignments(), self._settings)

    def warning_text(self) -> str:
        """The duplicate-angle warning, or ``""`` when no angle is shared."""
        return self.warning.text()

    def _refresh_warning(self) -> None:
        """Recompute the duplicate-role warning from the current choices."""
        shared = duplicate_roles(self.assignments())
        text = "; ".join(
            f"Same angle ({role}) assigned to: {', '.join(ids)}"
            for role, ids in shared.items()
        )
        self.warning.setText(text)
        self.warning.setVisible(bool(text))


_VERDICT_CHIP = {
    CalibrationVerdict.PASS: "ok",
    CalibrationVerdict.FAIL: "record",
    CalibrationVerdict.PREVIEW_ONLY: "warning",
}


class CalibrateStep(QWidget):
    """Step 3: calibration status plus a preview-only way onward.

    The verdict is resolved by :func:`.simple_steps.resolve_calibration_verdict`,
    so an unknown or preview calibration can never read as a pass. Continue
    is blocked only on FAIL; every other verdict emits ``continue_requested``
    carrying the verdict, and the panel stamps preview-only takes as such.
    """

    continue_requested = pyqtSignal(object)

    def __init__(self, settings: SimpleStepsSettings) -> None:
        super().__init__()
        require(settings is not None, "CalibrateStep needs validated step settings")
        self._settings = settings
        self._verdict = CalibrationVerdict.PREVIEW_ONLY
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.continue_button = QPushButton(settings.continue_for_preview_label)
        self.continue_button.clicked.connect(
            lambda: self.continue_requested.emit(self._verdict)
        )
        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addWidget(self.continue_button)
        layout.addStretch(1)
        self.set_evidence(None)

    def set_evidence(self, evidence: CalibrationEvidence | None) -> None:
        """Show the verdict for ``evidence`` (``None`` means not calibrated)."""
        self._verdict = resolve_calibration_verdict(evidence)
        self.status.setText(verdict_label(self._verdict, self._settings))
        self.status.setStyleSheet(styling.chip_style(_VERDICT_CHIP[self._verdict]))
        self.continue_button.setEnabled(self._verdict is not CalibrationVerdict.FAIL)

    def verdict(self) -> CalibrationVerdict:
        """The calibration verdict Step 3 currently shows."""
        return self._verdict

    def status_text(self) -> str:
        """The calibration status text shown to the operator."""
        return self.status.text()


class SimplePanel(QWidget):
    """The five guided steps over the shared ``CaptureRigWidget`` controller.

    Uses only the rig's public ``preview``, ``runner``, ``journey`` and
    ``toggle_preview``.
    """

    def __init__(self, rig: Any) -> None:
        super().__init__()
        self._rig = rig
        self._output: list[str] = []
        self.preview_only = True  # uncalibrated until Step 3 evidence says PASS
        self._steps_settings: SimpleStepsSettings | None = None
        self._steps_error = ""
        try:
            self._steps_settings = load_simple_steps_settings()
        except SimpleStepsError as exc:  # Steps 2-3 degrade to a labelled page
            self._steps_error = str(exc)
        self.assign_step: AssignStep | None = None
        self.calibrate_step: CalibrateStep | None = None
        self.banner = ErrorBanner()
        self.steps = QStackedWidget()
        stepper, self.step_buttons = _button_row(
            dict(zip(Step, STEP_TITLES, strict=True)), self.go_to
        )
        self.chips = CameraChips(rig.preview)
        self.chips.rescan.clicked.connect(self._connect_cameras)
        for page in self._pages():
            self.steps.addWidget(page)
        layout = QVBoxLayout(self)
        for widget in (stepper, self.banner, self.steps):
            layout.addWidget(widget, 1 if widget is self.steps else 0)
        rig.runner.output.connect(self._remember_output)
        rig.journey.failure_noticed.connect(self._on_failure)
        self.go_to(Step.CONNECT)

    def _pages(self) -> list[QWidget]:
        connect = QPushButton("Connect cameras")
        connect.clicked.connect(self._connect_cameras)
        later = "{}: use Advanced mode until {} lands."
        if self._steps_settings is None:
            unavailable = QLabel(f"Steps 2-3 unavailable: {self._steps_error}")
            assign: QWidget = _page(unavailable)
            calibrate: QWidget = _page(QLabel(unavailable.text()))
            self.assign_step = None
            self.calibrate_step = None
        else:
            self.assign_step = AssignStep(self._steps_settings)
            self.calibrate_step = CalibrateStep(self._steps_settings)
            self.calibrate_step.continue_requested.connect(self._on_continue_preview)
            assign, calibrate = self.assign_step, self.calibrate_step
        return [
            _page(connect, self.chips),
            assign,
            calibrate,
            _page(QLabel(later.format("Record", "#16850"))),
            _page(QLabel(later.format("Review", "#16850"))),
        ]

    # -- P0b interface --------------------------------------------------------
    def set_step_widget(self, step: Step, widget: QWidget) -> None:
        """Replace the page of ``step`` (P0b installs Record and Review)."""
        old = self.steps.widget(step)
        self.steps.insertWidget(step, widget)
        if old is not None:
            self.steps.removeWidget(old)
            old.deleteLater()

    def set_calibration_evidence(self, evidence: CalibrationEvidence | None) -> None:
        """Feed Step 3 the latest calibration evidence (``None`` = unknown)."""
        step = self.calibrate_step
        require(step is not None, "Step 3 is unavailable (settings failed to load)")
        assert step is not None  # require() already raised otherwise
        step.set_evidence(evidence)
        self.preview_only = not verdict_may_report_pass(step.verdict())

    def refresh_calibration(self, media: SessionMedia | None) -> None:
        """Re-derive Step 3 from the session's applied calibration (#16854).

        A session without usable intrinsics keeps the preview-only stamp; the
        stamp clears only when the evidence resolves to ``PASS``. Degrades to
        a no-op when Steps 2-3 are unavailable (settings failed to load), so
        the tile's session refresh never crashes on the labelled page.
        """
        if self.calibrate_step is None:
            return
        self.set_calibration_evidence(calibration_evidence(media))

    def _on_continue_preview(self, verdict: object) -> None:
        """Advance from Step 3 to Record, stamping uncalibrated takes preview-only."""
        require(
            isinstance(verdict, CalibrationVerdict),
            "Step 3 continue needs a calibration verdict",
            verdict,
        )
        require(
            verdict is not CalibrationVerdict.FAIL,
            "cannot continue past a failed calibration",
            verdict,
        )
        assert isinstance(verdict, CalibrationVerdict)  # require() already raised
        self.preview_only = not verdict_may_report_pass(verdict)
        self.go_to(Step.RECORD)

    def go_to(self, step: Step) -> None:
        """Show ``step``; the error banner is deliberately left as it is."""
        if step is Step.ASSIGN and self.assign_step is not None:
            self.assign_step.set_cameras(list(self.chips.states()))
        self.steps.setCurrentIndex(step)
        for key, button in self.step_buttons.items():
            button.setCheckable(True)
            button.setChecked(key == step)

    def current_step(self) -> Step:
        """The Simple-mode step shown now."""
        return Step(self.steps.currentIndex())

    def report_error(self, message: str, details: str = "") -> None:
        """Show ``message`` (and ``details``) in the error banner."""
        self.banner.report(message, details)

    # -- events ---------------------------------------------------------------
    def _connect_cameras(self) -> None:
        self.chips.begin_bind()
        self._rig.toggle_preview(on=True)

    def _remember_output(self, text: str) -> None:
        self._output = (self._output + text.splitlines())[-DETAIL_LINES:]

    def _on_failure(self, message: str) -> None:
        self.report_error(message, "\n".join(self._output))


class ModeShell(QWidget):
    """Simple and Advanced pages in one stack over one shared controller."""

    def __init__(self, rig: Any, *, advanced: Sequence[QWidget]) -> None:
        """The mode is kept in the rig's own settings store (``layout_store``)."""
        super().__init__(rig)
        self._settings: QSettings = rig.layout_store.settings
        self.simple = SimplePanel(rig)
        advanced_page = QWidget()
        column = QVBoxLayout(advanced_page)
        column.setContentsMargins(0, 0, 0, 0)
        for widget in advanced:
            column.addWidget(widget, 1 if widget is advanced[-1] else 0)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.simple)
        self.stack.addWidget(advanced_page)
        self.toggle = QPushButton()
        self.toggle.clicked.connect(lambda: self.set_mode(self._other()))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toggle)
        layout.addWidget(self.stack, 1)
        saved = str(self._settings.value(MODE_KEY, DEFAULT_MODE.value))
        self.set_mode(Mode(saved) if saved in {m.value for m in Mode} else DEFAULT_MODE)

    def refresh_calibration(self, media: SessionMedia | None) -> None:
        """Forward the session's applied calibration to the Simple page."""
        self.simple.refresh_calibration(media)

    def mode(self) -> Mode:
        """Which mode, Simple or Advanced, is shown."""
        return Mode.SIMPLE if self.stack.currentIndex() == 0 else Mode.ADVANCED

    def _other(self) -> Mode:
        return Mode.ADVANCED if self.mode() is Mode.SIMPLE else Mode.SIMPLE

    def set_mode(self, mode: Mode) -> None:
        """Flip the visible page and remember it; never touches the cameras."""
        self.stack.setCurrentIndex(0 if mode is Mode.SIMPLE else 1)
        other = self._other().value.title()
        self.toggle.setText(f"{mode.value.title()} mode (switch to {other})")
        self._settings.setValue(MODE_KEY, mode.value)
        self._settings.sync()
