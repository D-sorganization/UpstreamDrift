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

P0b wiring: Step 4 is a :class:`~.simple_steps.RecordStep` and Step 5 a
:class:`~.simple_steps.ReviewStep`; Step 2's choices re-resolve the plan, and
:meth:`SimplePanel.resume_capture` lands a returning session on Record only
through :func:`~.simple_steps.resume_session`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from enum import Enum, IntEnum
from typing import Any

from PyQt6.QtCore import QSettings, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.core.contracts import require
from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import control_tips, styling
from .flow_layout import FlowLayout
from .layout_presets import LayoutStore
from .live_pictures import LiveGrid, LivePicture
from .plan_resolver import (
    ANGLES,
    DEFAULT_CATALOG,
    CameraAssignment as PlanCameraAssignment,
    CameraHealth,
    CameraStatus,
    PlanCatalog,
    PlanResolution,
    SavedSession,
    SimpleStep,
    TakeVerdict,
)
from .next_bar import NextBar
from .preview import CameraState, PreviewPanel
from .session import SessionMedia
from .simple_steps import (
    AssignmentRow,
    CalibrationEvidence,
    CalibrationIdentity,
    CalibrationVerdict,
    CameraAssignment,
    CaptureRecord,
    RecordStep,
    ReviewStep,
    SimpleStepsError,
    SimpleStepsSettings,
    assignment_rows,
    calibration_evidence,
    capture_identity,
    duplicate_roles,
    load_simple_steps_settings,
    resolve_calibration_verdict,
    resume_session,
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
STEP_TITLES = (
    "1. Connect",
    "2. Assign views and exposure",
    "3. Calibrate",
    "4. Record",
    "5. Review",
)
CONNECT_WAITS_TEXT = "Needs a live picture from at least one camera"


def _next_bar(step: Step, tip: str) -> NextBar:
    """The way on to ``step``, named by the stepper's own title."""
    return NextBar(f"Next: {STEP_TITLES[step].partition('. ')[2]}", tip)


_CHIP_KIND = dict(zip(CameraState, ("ok", "warning", "neutral"), strict=True))
#: The chips and the plan resolver name the same three camera states.
_CAMERA_HEALTH = {state: CameraHealth[state.name] for state in CameraState}
_ROW_PICTURE = QSize(240, 135)  # beside each camera in Step 2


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


def _page(
    *widgets: QWidget, fill: QWidget | None = None, foot: QWidget | None = None
) -> QWidget:
    """A step page: ``widgets``, ``fill`` in the room left, ``foot`` at the bottom."""
    page = QWidget()
    layout = QVBoxLayout(page)
    for widget in widgets:
        if isinstance(widget, QPushButton):
            layout.addWidget(widget, 0, Qt.AlignmentFlag.AlignLeft)
        else:
            layout.addWidget(widget)
    if fill is None:
        layout.addStretch(1)
    else:
        layout.addWidget(fill, 1)
    if foot is not None:
        layout.addWidget(foot)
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
        self.dismiss_button = QPushButton("Dismiss")
        self.dismiss_button.clicked.connect(self.clear)
        control_tips.apply_tips(self, control_tips.BANNER_TIPS)
        self.detail_view = QPlainTextEdit()
        self.detail_view.setReadOnly(True)
        control_tips.describe(
            self.detail_view, control_tips.DETAILS_TIP, name="Error details"
        )
        self.detail_view.hide()
        self.details_button.toggled.connect(self.detail_view.setVisible)
        row = QHBoxLayout()
        for widget in (self.label, self.details_button, self.dismiss_button):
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
    """Live pictures with Live / Stalled / Missing chips from the stall detector.

    The chips do no polling of their own: they redraw on the preview's
    ``state_changed`` and ``cameras_changed`` signals; one single-shot timer bounds the bind wait.
    """

    def __init__(self, preview: PreviewPanel) -> None:
        super().__init__()
        self._preview = preview
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(int(BIND_TIMEOUT_S * 1000))
        self._timer.timeout.connect(self._bind_timed_out)
        self.pictures = LiveGrid(preview)
        self.rescan = QPushButton(NO_CAMERAS_TEXT)
        self.rescan.hide()
        control_tips.apply_tips(self, control_tips.CHIP_TIPS)
        self.hud = preview.new_hud()  # live frame rate, drops, sync, verdict
        layout = QVBoxLayout(self)
        layout.addWidget(self.hud)
        layout.addWidget(self.rescan)
        layout.addWidget(self.pictures, 1)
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
        return self.pictures.caption(view).text()

    def refresh(self) -> None:
        """Show every planned camera and update every chip from its state."""
        states = self.states()
        self.pictures.sync()
        for view, state in states.items():
            chip = self.pictures.caption(view)
            chip.setText(f"{view}: {state.value}")
            chip.setStyleSheet(styling.chip_style(_CHIP_KIND[state]))
        if CameraState.LIVE in states.values():
            self._timer.stop()
            self.rescan.hide()


class AssignStep(QWidget):
    """Step 2: one angle dropdown (FO/DTL/OH) and auto-exposure toggle per camera.

    Display text and validation come from :mod:`.simple_steps` (DRY): the
    widgets only hold the operator's choices and read them back out as
    :class:`~.simple_steps.CameraAssignment` rows.
    """

    assignment_changed = pyqtSignal()

    def __init__(
        self, settings: SimpleStepsSettings, preview: PreviewPanel | None = None
    ) -> None:
        """``preview`` adds each camera's live picture to its row."""
        super().__init__()
        self._preview = preview
        require(settings is not None, "AssignStep needs validated step settings")
        self._settings = settings
        self._order: list[str] = []
        self._roles: dict[str, QComboBox] = {}
        self._auto: dict[str, QCheckBox] = {}
        self._row_widgets: list[QWidget] = []
        rows = QWidget()
        rows_column = QVBoxLayout(rows)
        rows_column.setContentsMargins(0, 0, 0, 0)
        self._rows_box = QVBoxLayout()
        rows_column.addLayout(self._rows_box)
        rows_column.addStretch(1)
        self._scroll = QScrollArea()  # many cameras scroll, not grow the window
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidget(rows)
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setTextFormat(Qt.TextFormat.PlainText)
        self.warning.setStyleSheet(styling.chip_style("warning"))
        self.warning.hide()
        layout = QVBoxLayout(self)
        self.next_bar = _next_bar(Step.CALIBRATE, control_tips.NEXT_CALIBRATE_TIP)
        layout.addWidget(self.warning)
        layout.addWidget(self._scroll, 1)
        layout.addWidget(self.next_bar)
        self._refresh_next()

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
            combo.addItem(self._settings.choose_angle_text, "")
            for role_key, label in self._settings.role_items():
                combo.addItem(label, role_key)
            combo.currentIndexChanged.connect(lambda _i: self._refresh_warning())
            check = QCheckBox(self._settings.auto_exposure_label)
            check.toggled.connect(lambda _on: self._refresh_warning())
            control_tips.explain(combo, control_tips.ANGLE_TIP)
            control_tips.explain(check, control_tips.AUTO_EXPOSURE_TIP)
            combo.setAccessibleName(f"Angle of {view}")
            check.setAccessibleName(f"{check.text()}, {view}")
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
            if self._preview is not None:
                picture = LivePicture(self._preview, view)
                picture.pin(_ROW_PICTURE)
                row.addWidget(picture)
            row.addWidget(QLabel(view))
            row.addWidget(combo)
            row.addWidget(check)
            row.addStretch(1)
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

    @property
    def role_keys(self) -> tuple[str, ...]:
        """The angle role keys the settings offer."""
        return tuple(self._settings.roles)

    def warning_text(self) -> str:
        """The duplicate-angle warning, or ``""`` when no angle is shared."""
        return self.warning.text()

    def _refresh_next(self) -> None:
        """Open the way on once every camera has an angle, or name those without."""
        rows = self.assignments()
        missing = ", ".join(row.camera_id for row in rows if row.role is None)
        if not rows:
            self.next_bar.wait_for("There are no cameras in the plan")
        else:
            self.next_bar.wait_for(f"Choose an angle for {missing}" if missing else "")

    def _refresh_warning(self) -> None:
        """Recompute the duplicate-role warning from the current choices."""
        shared = duplicate_roles(self.assignments())
        text = "; ".join(
            f"Same angle ({role}) assigned to: {', '.join(ids)}"
            for role, ids in shared.items()
        )
        self.warning.setText(text)
        self.warning.setVisible(bool(text))
        self._refresh_next()
        self.assignment_changed.emit()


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
        self.continue_button = QPushButton()
        control_tips.apply_tips(self, control_tips.CALIBRATE_TIPS)
        self.continue_button.clicked.connect(
            lambda: self.continue_requested.emit(self._verdict)
        )
        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addWidget(self.continue_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        self.set_evidence(None)

    def set_evidence(self, evidence: CalibrationEvidence | None) -> None:
        """Show the verdict for ``evidence`` (``None`` means not calibrated)."""
        self._verdict = resolve_calibration_verdict(evidence)
        self.status.setText(verdict_label(self._verdict, self._settings))
        self.status.setStyleSheet(styling.chip_style(_VERDICT_CHIP[self._verdict]))
        preview = self._verdict is CalibrationVerdict.PREVIEW_ONLY
        self.continue_button.setText(
            self._settings.continue_for_preview_label
            if preview
            else self._settings.continue_label
        )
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
    ``toggle_preview``. ``layout_store`` and ``catalog`` are injectable so
    tests never read the operator's layouts or guess a plan.

    The controller talks to this page only through the take seams:
    :meth:`connect_take` routes Record's Start and Stop out, and
    :meth:`take_acknowledged`, :meth:`take_aborted` and :meth:`take_finalized`
    report back. Review is admitted only for a finalized take, and Record only
    when the calibration verdict is not ``FAIL``.
    """

    record_requested = pyqtSignal(str)

    def __init__(
        self,
        rig: Any,
        *,
        layout_store: LayoutStore | None = None,
        catalog: PlanCatalog = DEFAULT_CATALOG,
    ) -> None:
        super().__init__()
        if not isinstance(catalog, PlanCatalog):
            raise TypeError("catalog must be a PlanCatalog")
        self._rig = rig
        self._layout_store = layout_store
        self._catalog = catalog
        self._output: list[str] = []
        self._resuming = False
        self._capture_verdict = CalibrationVerdict.PREVIEW_ONLY
        self._evidence_identity: CalibrationIdentity | None = None
        self._finalized: SessionMedia | None = None
        self._steps_settings: SimpleStepsSettings | None = None
        self._steps_error = ""
        try:
            self._steps_settings = load_simple_steps_settings()
        except SimpleStepsError as exc:  # Steps 2-3 degrade to a labelled page
            self._steps_error = str(exc)
        self.assign_step: AssignStep | None = None
        self.calibrate_step: CalibrateStep | None = None
        self.record_step: RecordStep | None = None
        self.review_step: ReviewStep | None = None
        self.banner = ErrorBanner()
        self.steps = QStackedWidget()
        stepper, self.step_buttons = _button_row(
            dict(zip(Step, STEP_TITLES, strict=True)), self.go_to
        )
        for button, tip in zip(
            self.step_buttons.values(), control_tips.STEP_TIPS, strict=True
        ):
            control_tips.explain(button, tip)
        self.chips = CameraChips(rig.preview)
        self.chips.rescan.clicked.connect(self._connect_cameras)
        self.connect_next = _next_bar(Step.ASSIGN, control_tips.NEXT_ASSIGN_TIP)
        self.connect_next.requested.connect(lambda: self.go_to(Step.ASSIGN))
        rig.preview.cameras_changed.connect(self._on_cameras)
        rig.preview.state_changed.connect(lambda _active: self._on_cameras())
        self._refresh_connect_next()
        for page in self._pages():
            self.steps.addWidget(page)
        if self.assign_step is not None:
            self.assign_step.assignment_changed.connect(self._refresh_record_plan)
            self._refresh_record_plan()
        layout = QVBoxLayout(self)
        for widget in (stepper, self.banner, self.steps):
            layout.addWidget(widget, 1 if widget is self.steps else 0)
        rig.runner.output.connect(self._remember_output)
        rig.journey.failure_noticed.connect(self._on_failure)
        self.go_to(Step.CONNECT)

    def _pages(self) -> list[QWidget]:
        self.connect_button = QPushButton("Connect cameras")
        self.connect_button.clicked.connect(self._connect_cameras)
        control_tips.explain(self.connect_button, control_tips.CONNECT_TIP)
        if self._steps_settings is None:
            unavailable = QLabel(f"Steps 2-3 unavailable: {self._steps_error}")
            assign: QWidget = _page(unavailable)
            calibrate: QWidget = _page(QLabel(unavailable.text()))
            self.assign_step = None
            self.calibrate_step = None
        else:
            self.assign_step = AssignStep(self._steps_settings, self._rig.preview)
            self.assign_step.next_bar.requested.connect(
                lambda: self.go_to(Step.CALIBRATE)
            )
            self.calibrate_step = CalibrateStep(self._steps_settings)
            self.calibrate_step.continue_requested.connect(self._on_continue_preview)
            assign, calibrate = self.assign_step, self.calibrate_step
        record = RecordStep(catalog=self._catalog)
        record.record_requested.connect(self._on_record_requested)
        review = ReviewStep(layout_store=self._layout_store)
        review.bind_host(self)
        self.record_step, self.review_step = record, review
        self.record_pictures = LiveGrid(self._rig.preview)
        self._rig.preview.cameras_changed.connect(self.record_pictures.sync)
        self._rig.preview.state_changed.connect(
            lambda _active: self.record_pictures.sync()
        )
        record.show_pictures(self.record_pictures)
        return [
            _page(self.connect_button, fill=self.chips, foot=self.connect_next),
            assign,
            calibrate,
            record,
            review,
        ]

    def _on_cameras(self) -> None:
        """Follow the preview's cameras on the steps that wait for them.

        Advanced mode can change the plan while Assign is the open step, and
        coming back does not enter the step again, so its rows follow here.
        """
        self._refresh_connect_next()
        assign = self.assign_step
        if assign is None or self.current_step() is not Step.ASSIGN:
            return
        planned = list(self.chips.states())
        if planned != [row.camera_id for row in assign.assignments()]:
            assign.set_cameras(planned)

    def _refresh_connect_next(self) -> None:
        """Open Step 1's way on while at least one camera delivers pictures."""
        live = CameraState.LIVE in self.chips.states().values()
        self.connect_next.wait_for("" if live else CONNECT_WAITS_TEXT)

    # -- P0b interface --------------------------------------------------------
    def set_step_widget(self, step: Step, widget: QWidget) -> None:
        """Replace the page of ``step`` (P0b installs Record and Review)."""
        old = self.steps.widget(step)
        self.steps.insertWidget(step, widget)
        if old is not None:
            self.steps.removeWidget(old)
            old.deleteLater()

    def set_calibration_evidence(
        self,
        evidence: CalibrationEvidence | None,
        identity: CalibrationIdentity | None = None,
    ) -> None:
        """Feed Step 3 the latest calibration evidence (``None`` = unknown).

        ``identity`` is the capture that evidence describes. It is kept only
        while the evidence resolves to ``PASS``: a verdict that authorizes
        nothing carries nothing forward, and a later take can inherit an
        admitting identity only from a pass that stands now.
        """
        step = self.calibrate_step
        require(step is not None, "Step 3 is unavailable (settings failed to load)")
        assert step is not None  # require() already raised otherwise
        if identity is not None and not isinstance(identity, CalibrationIdentity):
            raise TypeError("identity must be a CalibrationIdentity or None")
        step.set_evidence(evidence)
        self._capture_verdict = step.verdict()
        self._evidence_identity = (
            identity if self._capture_verdict is CalibrationVerdict.PASS else None
        )

    @property
    def preview_only(self) -> bool:
        """Whether the next take may not claim a calibrated pass."""
        return not verdict_may_report_pass(self._capture_verdict)

    @property
    def capture_verdict(self) -> CalibrationVerdict:
        """The calibration verdict a take started now would carry."""
        return self._capture_verdict

    def _admitted_identity(
        self, media: SessionMedia | None
    ) -> CalibrationIdentity | None:
        """The (plan, devices, view) identity of the capture Step 2 admits now.

        ``None`` while Step 2 holds no camera: with nothing admitted there is no
        capture for a document to agree or disagree with. Raises
        ``SimpleStepsError`` when Step 2 admits a camera the session binds to no
        view, because that capture cannot be identified at all.
        """
        if media is None or self.assign_step is None:
            return None
        devices = [row.camera_id for row in self.assign_step.assignments()]
        return capture_identity(media, devices)

    def refresh_calibration(self, media: SessionMedia | None) -> None:
        """Re-derive Step 3 from the session's applied calibration (#16854, #17000).

        A session without usable intrinsics keeps the preview-only stamp; the
        stamp clears only when the evidence resolves to ``PASS`` for the capture
        Step 2 actually admits, so a document covering another plan, another
        camera set or another camera unit never reads as a pass. Degrades to
        a no-op when Steps 2-3 are unavailable (settings failed to load), so
        the tile's session refresh never crashes on the labelled page.
        """
        if self.calibrate_step is None:
            return
        try:
            admitted = self._admitted_identity(media)
        except SimpleStepsError:
            # A capture Step 2 admits but the session cannot identify proves
            # nothing, so the reading is withheld rather than taken ungated.
            self.set_calibration_evidence(None, None)
            return
        self.set_calibration_evidence(calibration_evidence(media, admitted), admitted)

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
        self._capture_verdict = verdict
        self.go_to(Step.RECORD)

    def go_to(self, step: Step) -> None:
        """Show ``step``; the error banner is deliberately left as it is.

        Entering Record or Review is admitted by the same rule as a normal
        advance: a failed calibration refuses Record, and Review needs a
        finalized take. A refusal reports why and leaves the panel on the step
        that owns the decision.
        """
        if step in (Step.RECORD, Step.REVIEW) and not self._admit(step):
            return
        self._show_step(step)

    def _admit(self, step: Step) -> bool:
        """Admission control for Record and Review; ``False`` means refused."""
        if step is Step.RECORD and self._capture_verdict is CalibrationVerdict.FAIL:
            self._show_step(Step.CALIBRATE)
            self.report_error(
                "Calibration failed - fix Step 3 before recording",
                self._calibration_reason(),
            )
            return False
        if step is Step.REVIEW and self._finalized is None:
            self.report_error(
                "No finalized take to review",
                "Record a take and wait for Stop to finish it; Review opens "
                "only when the recorder has written a playable session.",
            )
            return False
        return True

    def _calibration_reason(self) -> str:
        """Step 3's own verdict text, or why it is unknown."""
        step = self.calibrate_step
        return step.status_text() if step is not None else "calibration is unavailable"

    def _show_step(self, step: Step) -> None:
        """Move the stack and the stepper to ``step`` (no admission checks)."""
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

    # -- P0b wiring: Record, Review and resume --------------------------------
    def _require_assign_step(self) -> AssignStep:
        step = self.assign_step
        require(step is not None, "Step 2 is unavailable (settings failed to load)")
        assert step is not None  # require() already raised otherwise
        return step

    def _require_record_step(self) -> RecordStep:
        step = self.record_step
        require(step is not None, "Step 4 is not installed")
        assert step is not None  # require() already raised otherwise
        return step

    def _require_review_step(self) -> ReviewStep:
        step = self.review_step
        require(step is not None, "Step 5 is not installed")
        assert step is not None  # require() already raised otherwise
        return step

    def _refresh_record_plan(self) -> None:
        """Re-resolve Record's plan from Step 2 (never a nearest match)."""
        if self._resuming or self.assign_step is None or self.record_step is None:
            return
        rows = self.assign_step.assignments()
        unknown = sorted(
            {
                row.role
                for row in rows
                if row.role is not None and row.role not in ANGLES
            }
        )
        if unknown:
            self.record_step.set_resolution(
                PlanResolution.blocked(
                    f"Unknown angle role(s) {', '.join(unknown)} in the Step 2 settings."
                )
            )
            return
        self.record_step.set_assignments(
            tuple(PlanCameraAssignment(row.camera_id, row.role) for row in rows)
        )

    def take_metadata(self, base: Mapping[str, object]) -> dict[str, object]:
        """``base`` plus the selected plan; raises if no plan is selected."""
        return self._require_record_step().take_metadata(base)

    def capture_record(self) -> CaptureRecord:
        """The record to persist with the take now being recorded.

        Precondition: Record has a selected plan. The assignments come from
        Step 2, the step that owns them (never read through a widget by the
        controller), and the verdict is the one Step 3 last resolved for the
        capture Step 2 still admits -- a pass whose recorded cameras no longer
        match the admission describes another capture and stamps nothing.
        """
        record = self._require_record_step()
        resolution = record.take_resolution
        require(
            resolution.record_allowed,
            f"no plan is selected: {resolution.reason}",
            resolution.reason,
        )
        rows = tuple(
            PlanCameraAssignment(row.camera_id, row.role)
            for row in self._require_assign_step().assignments()
        )
        verdict, identity = self._admitting_verdict(rows)
        return CaptureRecord(
            plan_id=str(resolution.plan_id),
            verdict=verdict,
            assignments=rows,
            identity=identity,
        )

    def _admitting_verdict(
        self, rows: tuple[PlanCameraAssignment, ...]
    ) -> tuple[CalibrationVerdict, CalibrationIdentity | None]:
        """The verdict a take started now may carry, and the capture it came from."""
        identity = self._evidence_identity
        if identity is None or self._capture_verdict is not CalibrationVerdict.PASS:
            return self._capture_verdict, identity
        if identity.devices != tuple(sorted({row.device_id for row in rows})):
            return CalibrationVerdict.PREVIEW_ONLY, None
        return self._capture_verdict, identity

    def take_acknowledged(self) -> None:
        """The recorder reported it is streaming; only now may REC show."""
        self._require_record_step().acknowledge_started()

    def take_aborted(self, message: str) -> None:
        """The recorder stopped without a reviewable take: report it, stay on Record."""
        require(message.strip() != "", "a failed take needs a message", message)
        self._require_record_step().abort_take()
        self.report_error(message, "\n".join(self._output))

    def take_finalized(self, media: SessionMedia, verdict: TakeVerdict) -> None:
        """The recorder stopped and the session reloads: Review shows it.

        Precondition (the Review admission): ``media`` was loaded by the
        session path and has at least one playable view, and no recorder is
        still running. A take with no playable recording is refused loudly;
        Review is never entered with an empty artefact.
        """
        require(
            isinstance(media, SessionMedia),
            "Review needs the session the recorder wrote",
            type(media).__name__,
        )
        require(
            any(view.playable is not None for view in media.views),
            "Review needs at least one playable recording",
            str(media.root),
        )
        if not isinstance(verdict, TakeVerdict):
            raise TypeError(f"verdict must be a TakeVerdict, got {verdict!r}")
        record = self._require_record_step()
        require(
            record.recording and not record.starting,
            "a finalized take needs an acknowledged take that is still on screen",
        )
        review = self._require_review_step()
        review.load(media)
        review.set_verdict(verdict)
        record.finish_recording()
        self._finalized = media
        self._show_step(Step.REVIEW)

    def resume_capture(self, saved: SavedSession) -> Step:
        """Reopen a saved session at Record only when every camera re-verifies.

        Step 2 keeps every camera it already shows and gains the saved ones, so
        a camera assigned here but absent from ``saved`` stays visible and the
        resume check refuses it instead of recording on a truncated plan. An
        angle the operator already chose is never overwritten, so a remapped
        camera is refused (never silently corrected). Returns the step landed
        on after admission control: a saved take that cannot be admitted keeps
        the operator on Step 3 instead of Record.
        """
        if not isinstance(saved, SavedSession):
            raise TypeError("saved must be a SavedSession")
        assign, record = self._require_assign_step(), self._require_record_step()
        shown = [row.camera_id for row in assign.assignments()]
        assign.set_cameras(
            shown
            + [
                item.device_id
                for item in saved.assignments
                if item.device_id not in shown
            ]
        )
        current = {row.camera_id: row.role for row in assign.assignments()}
        for item in saved.assignments:
            if item.angle is not None and current.get(item.device_id) is None:
                if item.angle in assign.role_keys:
                    assign.set_role(item.device_id, item.angle)
        current = {row.camera_id: row.role for row in assign.assignments()}
        states = self.chips.states()
        cameras = tuple(
            CameraStatus(
                camera_id,
                _CAMERA_HEALTH[states.get(camera_id, CameraState.MISSING)],
                role,
            )
            for camera_id, role in current.items()
        )
        # go_to(ASSIGN) repopulates Step 2 from the chips and would re-resolve
        # the plan; during resume the resume decision must win.
        self._resuming = True
        try:
            resume_session(self, record, saved, cameras, self._catalog)
        finally:
            self._resuming = False
        return self.current_step()

    def go_to_step(self, step: SimpleStep) -> None:
        """Show ``step`` (the :class:`SimpleStepHost` navigation method)."""
        if not isinstance(step, SimpleStep):
            raise TypeError(f"step must be a SimpleStep, got {step!r}")
        self.go_to(Step[step.name])

    def show_error(self, summary: str, details: str) -> None:
        """Show an error in the persistent banner (the host method)."""
        self.report_error(summary, details)

    def _on_record_requested(self, plan_id: str) -> None:
        """Relay Record's start so the rig can launch the take."""
        require(plan_id.strip() != "", "a take needs the selected plan's id", plan_id)
        self.record_requested.emit(plan_id)

    def connect_take(
        self, start: Callable[[str], None], stop: Callable[[], None]
    ) -> None:
        """Route Record's Start and Stop to the controller that owns the recorder.

        Postcondition: Start asks ``start`` (the panel then waits for
        :meth:`take_acknowledged`) and Stop asks ``stop`` (Review waits for
        :meth:`take_finalized`). Nothing here starts or stops a recorder.
        """
        self.record_requested.connect(start)
        self._require_record_step().stop_requested.connect(stop)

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
        self._advanced_only: list[QWidget] = []
        advanced_page = QWidget()
        column = QVBoxLayout(advanced_page)
        column.setContentsMargins(0, 0, 0, 0)
        for widget in advanced:
            column.addWidget(widget, 1 if widget is advanced[-1] else 0)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.simple)
        self.stack.addWidget(advanced_page)
        self.toggle = QPushButton()
        control_tips.apply_tips(self, control_tips.SHELL_TIPS)
        self.toggle.clicked.connect(lambda: self.set_mode(self._other()))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignRight)
        layout.addWidget(self.stack, 1)
        saved = str(self._settings.value(MODE_KEY, DEFAULT_MODE.value))
        self.set_mode(Mode(saved) if saved in {m.value for m in Mode} else DEFAULT_MODE)

    def refresh_calibration(self, media: SessionMedia | None) -> None:
        """Forward the session's applied calibration to the Simple page."""
        self.simple.refresh_calibration(media)

    def show_in_advanced(self, widget: QWidget) -> None:
        """Show ``widget``, which lives outside the shell, in Advanced mode only."""
        self._advanced_only.append(widget)
        widget.setVisible(self.mode() is Mode.ADVANCED)

    def mode(self) -> Mode:
        """Which mode, Simple or Advanced, is shown."""
        return Mode.SIMPLE if self.stack.currentIndex() == 0 else Mode.ADVANCED

    def _other(self) -> Mode:
        return Mode.ADVANCED if self.mode() is Mode.SIMPLE else Mode.SIMPLE

    def set_mode(self, mode: Mode) -> None:
        """Flip the visible page and remember it; never touches the cameras."""
        self.stack.setCurrentIndex(0 if mode is Mode.SIMPLE else 1)
        for widget in self._advanced_only:
            widget.setVisible(mode is Mode.ADVANCED)
        other = self._other().value.title()
        self.toggle.setText(f"{mode.value.title()} mode (switch to {other})")
        self._settings.setValue(MODE_KEY, mode.value)
        self._settings.sync()
