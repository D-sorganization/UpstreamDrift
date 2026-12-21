"""Simple mode Steps 2-5 plus resume-at-Record (#16854, #16850).

Steps 2 and 3 logic (pure, Qt-free) resolves view assignments into display
rows and calibration evidence into a verdict that never reports a preview or
unknown pass state as a pass; ``calibration_evidence`` derives that evidence
from a session's applied intrinsics document so Step 3 follows the calibration
the operator actually ran. Step 4 Record and Step 5 Review widgets show
:mod:`.plan_resolver` results: Record is enabled only when the resolver has
selected exactly one plan, a shared view set gets a plan picker, and Review
reuses :class:`~.playback.PlaybackPanel` with the take verdict. ``resume_session``
lands a reopened session on Record only when every camera re-verifies.

Nothing here imports ``simple_panel``. The resolver's ``CameraAssignment`` is
imported as ``PlanCameraAssignment``; the name ``CameraAssignment`` in this
module is the Step 2 assignment row type from #16854.
"""

from __future__ import annotations

import json
import math
import numbers
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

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

if TYPE_CHECKING:
    from src.motion_capture.reconstruct.intrinsics import IntrinsicsRecord

from . import styling
from .layout_presets import LayoutStore
from .plan_resolver import (
    DEFAULT_CATALOG,
    CameraAssignment as PlanCameraAssignment,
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
    "SETTINGS_PATH",
    "CalibrationEvidence",
    "CalibrationRefusal",
    "CalibrationVerdict",
    "CameraAssignment",
    "AssignmentRow",
    "RecordStep",
    "ReviewStep",
    "SimpleStepHost",
    "SimpleStepSettings",
    "SimpleStepsError",
    "SimpleStepsSettings",
    "assignment_rows",
    "calibration_evidence",
    "duplicate_roles",
    "load_simple_steps_settings",
    "resolve_calibration_verdict",
    "resume_session",
    "verdict_label",
    "verdict_may_report_pass",
]

SETTINGS_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "capture_rig_simple_steps.json"
)
_SCHEMA = "capture_rig_simple_steps.v1"


class SimpleStepsError(ValueError):
    """A setting or input violated its contract."""


class CalibrationVerdict(Enum):
    """Outcome of Step 3. Only ``PASS`` may ever be reported as a pass."""

    PASS = "PASS"
    FAIL = "FAIL"
    PREVIEW_ONLY = "PREVIEW_ONLY"


@dataclass(frozen=True)
class SimpleStepsSettings:
    """Validated labels and role names from the settings file."""

    unavailable_text: str
    auto_exposure_label: str
    exposure_unit_label: str
    roles: Mapping[str, str]
    verdict_labels: Mapping[str, str]
    continue_for_preview_label: str

    def role_items(self) -> tuple[tuple[str, str], ...]:
        """Configured ``(role key, label)`` pairs in settings-file order.

        Precondition: ``roles`` is non-empty (enforced at load time).
        Callers iterate this instead of reaching through ``roles``.
        """
        if not self.roles:
            raise SimpleStepsError("roles must be a non-empty object")
        return tuple(self.roles.items())


@dataclass(frozen=True)
class CameraAssignment:
    """One camera's assigned angle and exposure reading (``None`` means unknown)."""

    camera_id: str
    role: str | None
    auto_exposure: bool | None
    exposure: float | None


@dataclass(frozen=True)
class AssignmentRow:
    """Display text for one camera in Step 2."""

    camera_id: str
    role_label: str
    exposure_text: str


@dataclass(frozen=True)
class CalibrationRefusal:
    """One camera's calibration refused, with the reason the operator can act on."""

    camera_id: str
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise SimpleStepsError(
                f"refusal camera_id must be a non-empty string, got {self.camera_id!r}"
            )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise SimpleStepsError(
                f"refusal reason must be a non-empty string, got {self.reason!r}"
            )

    def __str__(self) -> str:
        return f"{self.camera_id}: {self.reason}"


@dataclass(frozen=True)
class CalibrationEvidence:
    """What is known about a calibration; ``passed`` ``None`` means unknown.

    ``refusals`` names every camera whose calibration is not admissible for
    this session. A refused calibration never carries a pass.
    """

    is_preview: bool
    passed: bool | None
    reprojection_error_px: float | None = None
    refusals: tuple[CalibrationRefusal, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.refusals, tuple) or not all(
            isinstance(refusal, CalibrationRefusal) for refusal in self.refusals
        ):
            raise SimpleStepsError("refusals must be a tuple of CalibrationRefusal")
        if self.refusals and self.passed is not False:
            raise SimpleStepsError(
                f"a refused calibration cannot carry passed={self.passed!r}"
            )

    @property
    def refusal_text(self) -> str:
        """Every refusal as ``camera: reason``, joined for the operator."""
        return "; ".join(str(refusal) for refusal in self.refusals)


def _text(container: Mapping[str, Any], key: str, where: str) -> str:
    value = container.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SimpleStepsError(
            f"{where}: {key} must be a non-empty string, got {value!r}"
        )
    return value


def _label_map(container: Mapping[str, Any], key: str, where: str) -> dict[str, str]:
    value = container.get(key)
    if not isinstance(value, dict) or not value:
        raise SimpleStepsError(f"{where}: {key} must be a non-empty object")
    for name in value:
        if not isinstance(name, str) or not name.strip():
            raise SimpleStepsError(f"{where}: {key} must not have an empty name")
    return {name: _text(value, name, f"{where}: {key}") for name in value}


def load_simple_steps_settings(path: Path = SETTINGS_PATH) -> SimpleStepsSettings:
    """Load and validate the settings; raise ``SimpleStepsError`` naming the file."""
    where = Path(path).name
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SimpleStepsError(f"{where}: not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise SimpleStepsError(f"{where}: must be a JSON object")
    if raw.get("schema_version") != _SCHEMA:
        raise SimpleStepsError(f"{where}: schema_version must be {_SCHEMA!r}")
    roles = _label_map(raw, "roles", where)
    verdicts = _label_map(raw, "verdict_labels", where)
    expected = {v.value for v in CalibrationVerdict}
    if set(verdicts) != expected:
        raise SimpleStepsError(
            f"{where}: verdict_labels must name exactly {sorted(expected)}"
        )
    if len(set(verdicts.values())) != len(verdicts):
        raise SimpleStepsError(f"{where}: verdict_labels must be distinct")
    return SimpleStepsSettings(
        unavailable_text=_text(raw, "unavailable_text", where),
        auto_exposure_label=_text(raw, "auto_exposure_label", where),
        exposure_unit_label=_text(raw, "exposure_unit_label", where),
        roles=MappingProxyType(roles),
        verdict_labels=MappingProxyType(verdicts),
        continue_for_preview_label=_text(raw, "continue_for_preview_label", where),
    )


def _real_or_none(
    value: object, name: str, *, non_negative: bool = False
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise SimpleStepsError(
            f"{name} must be a real number, got {type(value).__name__}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise SimpleStepsError(f"{name} must be finite, got {value!r}")
    if non_negative and number < 0.0:
        raise SimpleStepsError(f"{name} must be >= 0, got {value!r}")
    return number


def _bool_or_none(value: object, name: str) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise SimpleStepsError(
            f"{name} must be a bool or None, got {type(value).__name__}"
        )
    return value


def _checked_assignments(cameras: object) -> list[CameraAssignment]:
    if isinstance(cameras, (str, bytes)) or not isinstance(cameras, Sequence):
        raise SimpleStepsError("cameras must be a sequence of CameraAssignment")
    if not all(isinstance(camera, CameraAssignment) for camera in cameras):
        raise SimpleStepsError("cameras must contain only CameraAssignment")
    return list(cameras)


def _validate_assignment(
    camera: CameraAssignment, settings: SimpleStepsSettings
) -> float | None:
    """Validate one assignment and return its finite exposure (or ``None``)."""
    if not isinstance(camera.camera_id, str) or not camera.camera_id.strip():
        raise SimpleStepsError(
            f"camera_id must be a non-empty string, got {camera.camera_id!r}"
        )
    where = f"camera {camera.camera_id!r}"
    if camera.role is not None and camera.role not in settings.roles:
        raise SimpleStepsError(
            f"{where}: role {camera.role!r} not in {sorted(settings.roles)}"
        )
    auto = _bool_or_none(camera.auto_exposure, f"{where}: auto_exposure")
    exposure = _real_or_none(camera.exposure, f"{where}: exposure")
    if auto and exposure is not None:
        raise SimpleStepsError(
            f"{where}: auto exposure cannot also carry a manual value"
        )
    return exposure


def assignment_rows(
    cameras: Sequence[CameraAssignment], settings: SimpleStepsSettings
) -> list[AssignmentRow]:
    """Return Step 2 display rows in input order; unknown readings read ``Unavailable``."""
    rows: list[AssignmentRow] = []
    for camera in _checked_assignments(cameras):
        exposure = _validate_assignment(camera, settings)
        if camera.auto_exposure:
            exposure_text = settings.auto_exposure_label
        elif exposure is None:
            exposure_text = settings.unavailable_text
        else:
            exposure_text = f"{exposure:g} {settings.exposure_unit_label}"
        role_label = (
            settings.unavailable_text
            if camera.role is None
            else settings.roles[camera.role]
        )
        rows.append(AssignmentRow(camera.camera_id, role_label, exposure_text))
    return rows


def duplicate_roles(cameras: Sequence[CameraAssignment]) -> dict[str, tuple[str, ...]]:
    """Return ``{role: camera ids}`` for each role assigned to more than one camera."""
    by_role: dict[str, list[str]] = {}
    for camera in _checked_assignments(cameras):
        if camera.role is not None:
            by_role.setdefault(camera.role, []).append(camera.camera_id)
    return {role: tuple(ids) for role, ids in by_role.items() if len(ids) > 1}


def resolve_calibration_verdict(
    evidence: CalibrationEvidence | None,
) -> CalibrationVerdict:
    """Resolve calibration evidence into a verdict.

    ``None`` evidence, a preview, or an unknown pass state is ``PREVIEW_ONLY``: it is
    never a pass, whatever the other fields say.
    """
    if evidence is None:
        return CalibrationVerdict.PREVIEW_ONLY
    if not isinstance(evidence, CalibrationEvidence):
        raise SimpleStepsError("evidence must be a CalibrationEvidence or None")
    if not isinstance(evidence.is_preview, bool):
        raise SimpleStepsError("is_preview must be a bool")
    passed = _bool_or_none(evidence.passed, "passed")
    _real_or_none(
        evidence.reprojection_error_px, "reprojection_error_px", non_negative=True
    )
    if evidence.is_preview or passed is None:
        return CalibrationVerdict.PREVIEW_ONLY
    return CalibrationVerdict.PASS if passed else CalibrationVerdict.FAIL


def _checked_verdict(verdict: object) -> CalibrationVerdict:
    if not isinstance(verdict, CalibrationVerdict):
        raise SimpleStepsError(f"verdict must be a CalibrationVerdict, got {verdict!r}")
    return verdict


def verdict_may_report_pass(verdict: CalibrationVerdict) -> bool:
    """True only for ``PASS``; a preview-only verdict never reports a pass."""
    return _checked_verdict(verdict) is CalibrationVerdict.PASS


def verdict_label(verdict: CalibrationVerdict, settings: SimpleStepsSettings) -> str:
    """Return the settings label for ``verdict``."""
    return settings.verdict_labels[_checked_verdict(verdict).value]


def _frame_size(size: object) -> tuple[int, int] | None:
    """``size`` as a positive ``(width, height)`` int pair, or ``None``."""
    if (
        isinstance(size, tuple)
        and len(size) == 2
        and all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0
            for value in size
        )
    ):
        return size
    return None


def _refuse_camera(
    camera_id: str,
    records: Sequence[IntrinsicsRecord],
    frame_size: object,
) -> CalibrationRefusal | None:
    """Why ``camera_id`` has no admissible record in this session, if it does not."""
    if not records:
        return CalibrationRefusal(
            camera_id, "no intrinsics record for this session camera"
        )
    if len(records) > 1:
        return CalibrationRefusal(
            camera_id,
            f"{len(records)} intrinsics records for one camera; "
            "exactly one is admissible",
        )
    size = _frame_size(frame_size)
    if size is None:
        return CalibrationRefusal(
            camera_id,
            f"captured frame size {frame_size!r} is unknown; "
            "the calibration cannot be verified",
        )
    reason = records[0].refusal(size)
    return None if reason is None else CalibrationRefusal(camera_id, reason)


def calibration_evidence(media: SessionMedia | None) -> CalibrationEvidence | None:
    """Derive the Step 3 evidence from the session's applied intrinsics document.

    ``None`` -- no session, no intrinsics, an unreadable or malformed
    document, or no active camera to verify -- means unknown: it resolves to
    ``PREVIEW_ONLY`` and can never read as a pass. The records must match this
    session's active cameras (views with a usable recording) one-to-one by
    camera id, and each record must be admissible for the captured frame size
    (:meth:`IntrinsicsRecord.refusal`, which also carries the shared
    frame-count and RMS standard). A missing, duplicated, stale or unusable
    record is a named refusal, never a pass.
    """
    if media is not None and not isinstance(media, SessionMedia):
        raise SimpleStepsError("media must be a SessionMedia or None")
    path = media.intrinsics if media is not None else None
    if path is None:
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):  # unreadable file, bad encoding, bad JSON
        return None
    records = payload.get("cameras") if isinstance(payload, dict) else payload
    if not isinstance(records, list) or not records:
        return None
    from src.motion_capture.reconstruct.intrinsics import IntrinsicsRecord

    try:
        parsed = [IntrinsicsRecord.model_validate(item) for item in records]
    except (TypeError, ValueError):  # ValidationError subclasses ValueError
        return None
    assert media is not None  # a session is needed to know the active cameras
    required = {
        view.view: view.frame_size for view in media.views if view.recording is not None
    }
    if not required:
        return None
    by_camera: dict[str, list[IntrinsicsRecord]] = {}
    for record in parsed:
        by_camera.setdefault(record.camera_id, []).append(record)
    refusals = [
        refusal
        for camera_id, size in required.items()
        if (refusal := _refuse_camera(camera_id, by_camera.get(camera_id, ()), size))
        is not None
    ]
    refusals.extend(
        CalibrationRefusal(
            camera_id, "record is for a camera that is not active in this session"
        )
        for camera_id in sorted(set(by_camera) - set(required))
    )
    errors = [
        record.rms_px
        for camera_id in required
        for record in by_camera.get(camera_id, ())
        if math.isfinite(record.rms_px) and record.rms_px >= 0.0
    ]
    return CalibrationEvidence(
        is_preview=False,
        passed=not refusals,
        reprojection_error_px=max(errors, default=None),
        refusals=tuple(refusals),
    )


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

    def set_assignments(self, assignments: tuple[PlanCameraAssignment, ...]) -> None:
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
