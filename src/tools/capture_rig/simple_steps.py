"""Simple mode Step 4 Record and Step 5 Review, plus resume-at-Record (#16850).

Plan logic lives in :mod:`.plan_resolver` (no Qt); these widgets only show
it. Record is enabled only when the resolver has selected exactly one plan;
otherwise a visible reason (and, for a shared view set, a plan picker) says
why. While a take runs, a large REC indicator shows the elapsed time and Stop
stays on screen and enabled. Review reuses :class:`~.playback.PlaybackPanel`
and shows the take's verdict; a preview-only take warns but never blocks
"Record next swing".

**Interface for P0a (#16849).** ``simple_panel.py`` owns the stepper, the
shared error banner and Steps 1-3. It needs only to:

1. implement :class:`SimpleStepHost` (``go_to_step`` and ``show_error``);
2. add :class:`RecordStep` and :class:`ReviewStep` as its Step 4 and 5 pages;
3. call :meth:`RecordStep.set_assignments` whenever Step 2 changes, and
   :func:`resume_session` when a saved session is reopened;
4. start the recorder on :attr:`RecordStep.record_requested` (the plan id is
   the argument), stop it on :attr:`RecordStep.stop_requested`, and write
   :meth:`RecordStep.take_metadata` into the take.

Nothing here imports ``simple_panel``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import styling
from .layout_presets import LayoutStore
from .plan_resolver import (
    DEFAULT_CATALOG,
    CameraAssignment,
    CameraStatus,
    PlanCatalog,
    PlanResolution,
    ResolutionStatus,
    SavedSession,
    SimpleStep,
    TakeVerdict,
    choose_plan,
    resolve_plan,
    resume_step,
    stamp_plan_id,
)
from .playback import PlaybackPanel
from .record_bar import TICK_MS, clock_text
from .session import SessionMedia

__all__ = [
    "RecordStep",
    "ReviewStep",
    "SimpleStepHost",
    "SimpleStepSettings",
    "resume_session",
]

ASSIGNMENT_SUMMARY = "Check camera assignments"
NO_PLAN_YET = "Assign an angle to each camera in Step 2 to choose a plan."
PICK_PROMPT = "Choose a plan…"
VERDICT_TEXT = {
    TakeVerdict.CALIBRATED: "Calibrated take: ready for analysis.",
    TakeVerdict.PREVIEW_ONLY: (
        "Preview only: this take is not calibrated. You can keep recording; "
        "calibrate before using it for analysis."
    ),
}
VERDICT_CHIP = {TakeVerdict.CALIBRATED: "ok", TakeVerdict.PREVIEW_ONLY: "warning"}


@runtime_checkable
class SimpleStepHost(Protocol):
    """What Steps 4 and 5 need from P0a's Simple panel."""

    def go_to_step(self, step: SimpleStep) -> None:
        """Show ``step`` in the stepper."""

    def show_error(self, summary: str, details: str) -> None:
        """Put ``summary`` in the persistent banner with ``details`` behind it."""


def _require_host(host: object) -> SimpleStepHost:
    if not isinstance(host, SimpleStepHost):
        raise TypeError(
            f"host must implement SimpleStepHost, got {type(host).__name__}"
        )
    return host


@dataclass(frozen=True)
class SimpleStepSettings:
    """Tunables for the Record and Review steps.

    ``rec_font_scale`` multiplies the application font for the REC indicator
    and elapsed time; ``tick_ms`` is the elapsed-time refresh period;
    ``screenshot_size`` is the evidence capture size (width, height).
    """

    rec_font_scale: float = 3.0
    tick_ms: int = TICK_MS
    screenshot_size: tuple[int, int] = field(default=(1600, 900))

    def __post_init__(self) -> None:
        scale = self.rec_font_scale
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise TypeError("rec_font_scale must be a number")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"rec_font_scale must be finite and > 0: {scale!r}")
        for name, value in (("tick_ms", self.tick_ms), *self._size_items()):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int: {value!r}")
            if value <= 0:
                raise ValueError(f"{name} must be > 0: {value!r}")

    def _size_items(self) -> tuple[tuple[str, object], ...]:
        size = self.screenshot_size
        if not isinstance(size, tuple) or len(size) != len(("width", "height")):
            raise ValueError(f"screenshot_size must be (width, height): {size!r}")
        return tuple(zip(("width", "height"), size, strict=True))


def _scaled_font_label(scale: float) -> QLabel:
    label = QLabel("")
    font = label.font()
    font.setPointSizeF(font.pointSizeF() * scale)
    font.setBold(True)
    label.setFont(font)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label


class RecordStep(QWidget):
    """Step 4: Record only with a selected plan; REC, elapsed time and Stop."""

    record_requested = pyqtSignal(str)
    stop_requested = pyqtSignal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        catalog: PlanCatalog = DEFAULT_CATALOG,
        settings: SimpleStepSettings | None = None,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(parent)
        if not isinstance(catalog, PlanCatalog):
            raise TypeError("catalog must be a PlanCatalog")
        self.settings = settings if settings is not None else SimpleStepSettings()
        if not isinstance(self.settings, SimpleStepSettings):
            raise TypeError("settings must be a SimpleStepSettings")
        self._catalog, self._now = catalog, now
        self._resolution = PlanResolution.blocked(NO_PLAN_YET)
        self._offer: PlanResolution | None = None
        self._take: PlanResolution | None = None
        self._started: float | None = None
        scale = self.settings.rec_font_scale
        self.rec_indicator = _scaled_font_label(scale)
        self.rec_indicator.setObjectName("simpleRecIndicator")
        self.elapsed_label = _scaled_font_label(scale)
        self.plan_label = QLabel("")
        self.reason_label = QLabel("")
        self.reason_label.setWordWrap(True)
        self.plan_picker = QComboBox()
        self.plan_picker.currentIndexChanged.connect(self._picked)
        self.record_button = QPushButton("●  Record")
        self.record_button.clicked.connect(self._record_clicked)
        self.stop_button = QPushButton("■  Stop")
        self.stop_button.clicked.connect(self._stop_clicked)
        self._timer = QTimer(self)
        self._timer.setInterval(self.settings.tick_ms)
        self._timer.timeout.connect(self.tick)
        self._build()
        styling.connect_theme_changed(self.restyle)
        self.restyle()
        self._render()

    def _build(self) -> None:
        clock = QHBoxLayout()
        clock.addStretch(1)
        clock.addWidget(self.rec_indicator)
        clock.addWidget(self.elapsed_label)
        clock.addStretch(1)
        buttons = QHBoxLayout()
        for button in (self.record_button, self.stop_button):
            button.setMinimumHeight(LayoutMetrics.TRANSPORT_BUTTON_HEIGHT)
            buttons.addWidget(button)
        column = QVBoxLayout(self)
        column.setSpacing(LayoutMetrics.SPACING_MD)
        column.addLayout(clock)
        column.addWidget(self.plan_label)
        column.addWidget(self.reason_label)
        column.addWidget(self.plan_picker)
        column.addStretch(1)
        column.addLayout(buttons)

    # -- state --------------------------------------------------------------------
    @property
    def resolution(self) -> PlanResolution:
        """The plan resolution Record is currently showing."""
        return self._resolution

    @property
    def recording(self) -> bool:
        """True while a take is being recorded."""
        return self._started is not None

    def set_assignments(self, assignments: tuple[CameraAssignment, ...]) -> None:
        """Re-resolve the plan from Step 2's current choices."""
        self.set_resolution(resolve_plan(assignments, self._catalog))

    def set_resolution(self, resolution: PlanResolution) -> None:
        """Show ``resolution``; a ``CHOOSE`` verdict fills the plan picker."""
        if not isinstance(resolution, PlanResolution):
            raise TypeError("resolution must be a PlanResolution")
        self._offer = (
            resolution if resolution.status is ResolutionStatus.CHOOSE else None
        )
        self._resolution = resolution
        if not self.recording:
            self._take = None
        self._fill_picker()
        self._render()

    def take_metadata(self, base: Mapping[str, object]) -> dict[str, object]:
        """``base`` plus the plan of the take just recorded (or about to be).

        Raises ``ValueError`` when no plan is selected.
        """
        return stamp_plan_id(base, self._take or self._resolution)

    # -- actions ------------------------------------------------------------------
    def _fill_picker(self) -> None:
        self.plan_picker.blockSignals(True)
        self.plan_picker.clear()
        if self._offer is not None:
            self.plan_picker.addItem(PICK_PROMPT, None)
            for plan_id in self._offer.candidates:
                self.plan_picker.addItem(plan_id, plan_id)
        self.plan_picker.blockSignals(False)

    def _picked(self, index: int) -> None:
        plan_id = self.plan_picker.itemData(index)
        if self._offer is None:
            return
        self._resolution = choose_plan(self._offer, plan_id) if plan_id else self._offer
        self._render()

    def _record_clicked(self) -> None:
        if self.recording or not self._resolution.record_allowed:
            return
        self._take = self._resolution
        self._started = self._now()
        self._timer.start()
        self._render()
        self.record_requested.emit(str(self._resolution.plan_id))

    def _stop_clicked(self) -> None:
        if self.recording:
            self.finish_recording()
            self.stop_requested.emit()

    def finish_recording(self) -> None:
        """The recorder has stopped (by Stop or by itself)."""
        self._timer.stop()
        self._started = None
        self._render()

    def tick(self) -> None:
        """Refresh the elapsed-time readout (driven by the recording timer)."""
        self._render()

    # -- view ---------------------------------------------------------------------
    def restyle(self, *_theme: object) -> None:
        """Re-apply theme styles to the REC chip, reason chip and buttons."""
        self.rec_indicator.setStyleSheet(styling.chip_style("record"))
        self.reason_label.setStyleSheet(styling.chip_style("warning"))
        for button, stop in ((self.record_button, False), (self.stop_button, True)):
            active = styling.record_button_style(stop)
            idle = styling.rail_action_style(False)
            button.setStyleSheet(active if button.isEnabled() else idle)

    def _render(self) -> None:
        resolution, running = self._resolution, self.recording
        self.rec_indicator.setText("● REC")
        self.rec_indicator.setVisible(running)
        elapsed = self._now() - self._started if self._started is not None else 0.0
        self.elapsed_label.setText(clock_text(max(0.0, elapsed)))
        self.elapsed_label.setVisible(running)
        plan = resolution.plan_id if resolution.record_allowed else "none selected"
        self.plan_label.setText(f"Plan: {plan}")
        self.reason_label.setText(resolution.reason)
        self.reason_label.setVisible(not resolution.record_allowed)
        self.plan_picker.setVisible(self._offer is not None)
        self.plan_picker.setEnabled(not running)
        self.record_button.setEnabled(resolution.record_allowed and not running)
        self.record_button.setToolTip(resolution.reason or "Start a take")
        self.stop_button.setEnabled(running)
        self.restyle()


class ReviewStep(QWidget):
    """Step 5: replay the take, show its verdict, and offer the next swing."""

    record_next_requested = pyqtSignal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        layout_store: LayoutStore | None = None,
    ) -> None:
        super().__init__(parent)
        self._host: SimpleStepHost | None = None
        self._verdict: TakeVerdict | None = None
        self.playback = PlaybackPanel(layout_store=layout_store)
        self.verdict_banner = QLabel("")
        self.verdict_banner.setObjectName("simpleVerdictBanner")
        self.verdict_banner.setWordWrap(True)
        self.verdict_banner.setVisible(False)
        self.next_button = QPushButton("Record next swing")
        self.next_button.setMinimumHeight(LayoutMetrics.TRANSPORT_BUTTON_HEIGHT)
        self.next_button.clicked.connect(self._next_clicked)
        column = QVBoxLayout(self)
        column.setSpacing(LayoutMetrics.SPACING_MD)
        column.addWidget(self.verdict_banner)
        column.addWidget(self.playback, 1)
        column.addWidget(self.next_button)
        styling.connect_theme_changed(self.restyle)
        self.restyle()

    def bind_host(self, host: SimpleStepHost) -> None:
        """Attach the step host that Record Next navigates through."""
        self._host = _require_host(host)

    def load(self, media: SessionMedia) -> None:
        """Show the take in the shared playback panel."""
        self.playback.load(media)

    def set_verdict(self, verdict: TakeVerdict) -> None:
        """Show the take's verdict; a preview-only take warns but never blocks."""
        if not isinstance(verdict, TakeVerdict):
            raise TypeError(f"verdict must be a TakeVerdict, got {verdict!r}")
        self._verdict = verdict
        self.verdict_banner.setText(VERDICT_TEXT[verdict])
        self.verdict_banner.setVisible(True)
        self.restyle()

    def restyle(self, *_theme: object) -> None:
        """Re-apply theme styles to the verdict banner and Record Next button."""
        kind = VERDICT_CHIP[self._verdict] if self._verdict is not None else "neutral"
        self.verdict_banner.setStyleSheet(styling.chip_style(kind))
        self.next_button.setStyleSheet(styling.rail_action_style(True))

    def _next_clicked(self) -> None:
        self.record_next_requested.emit()
        if self._host is not None:
            self._host.go_to_step(SimpleStep.RECORD)


def resume_session(
    host: SimpleStepHost,
    record_step: RecordStep,
    saved: SavedSession,
    cameras: tuple[CameraStatus, ...],
    catalog: PlanCatalog = DEFAULT_CATALOG,
) -> SimpleStep:
    """Land a reopened session on Record if every camera re-verifies, else Step 2.

    Step 2 is reached with the reason in the host's error banner, and Record
    stays disabled with that same reason. Returns the step landed on.
    """
    checked = _require_host(host)
    if not isinstance(record_step, RecordStep):
        raise TypeError("record_step must be a RecordStep")
    decision = resume_step(saved, cameras, catalog)
    if decision.resolution is not None:
        record_step.set_resolution(decision.resolution)
    else:
        record_step.set_resolution(PlanResolution.blocked(decision.reason))
        checked.show_error(ASSIGNMENT_SUMMARY, decision.reason)
    checked.go_to_step(decision.step)
    return decision.step
