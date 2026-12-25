"""Simple mode Steps 2-5 plus resume-at-Record (#16854, #16850).

Steps 2 and 3 logic (pure, Qt-free) resolves view assignments into display
rows and calibration evidence into a verdict that never reports a preview or
unknown pass state as a pass; ``calibration_evidence`` derives that evidence
from a session's applied intrinsics document so Step 3 follows the calibration
the operator actually ran, and reads it by identity -- the immutable
:class:`CalibrationIdentity` triple of active plan, camera set and camera-unit
views -- so a document that merely has rows in it is never mistaken for
agreement with the admitted selection. Step 4 Record and Step 5 Review widgets
show :mod:`.plan_resolver` results: Record is enabled only when the resolver has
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
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from src.shared.python.core.contracts import require
from src.shared.python.theme.layout_metrics import LayoutMetrics

from . import styling
from .control_tips import describe
from .layout_presets import LayoutStore
from .plan_resolver import (
    DEFAULT_CATALOG,
    PLAN_ID_KEY,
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
    "CAPTURE_RECORD_FILE",
    "SETTINGS_PATH",
    "CalibrationEvidence",
    "CalibrationIdentity",
    "CalibrationVerdict",
    "CameraAssignment",
    "AssignmentRow",
    "CaptureRecord",
    "RecordStep",
    "ReviewStep",
    "SimpleStepHost",
    "SimpleStepSettings",
    "SimpleStepsError",
    "SimpleStepsSettings",
    "assignment_rows",
    "calibration_evidence",
    "capture_identity",
    "duplicate_roles",
    "evidence_for_verdict",
    "load_capture_record",
    "load_simple_steps_settings",
    "resolve_calibration_verdict",
    "resume_session",
    "save_capture_record",
    "verdict_label",
    "verdict_may_report_pass",
]

SETTINGS_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "capture_rig_simple_steps.json"
)
_SCHEMA = "capture_rig_simple_steps.v1"
#: The capture record a finalized Simple-mode take writes beside its bundle.
CAPTURE_RECORD_FILE = "simple_capture.json"
_CAPTURE_SCHEMA = "capture_rig_simple_capture.v2"
_VERDICT_KEY = "calibration_verdict"
_ASSIGNMENTS_KEY = "assignments"
_IDENTITY_KEY = "calibration_identity"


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
    choose_angle_text: str
    auto_exposure_label: str
    exposure_unit_label: str
    roles: Mapping[str, str]
    verdict_labels: Mapping[str, str]
    continue_for_preview_label: str
    continue_label: str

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
class CalibrationEvidence:
    """What is known about a calibration; ``passed`` ``None`` means unknown."""

    is_preview: bool
    passed: bool | None
    reprojection_error_px: float | None = None


def _name(label: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise SimpleStepsError(
            f"{label} must be a non-blank unpadded string, got {value!r}"
        )
    return value


def _names(label: str, value: object) -> tuple[str, ...]:
    """``value`` as a tuple of names in the caller's order; repeats allowed."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SimpleStepsError(f"{label} must be a sequence of names")
    return tuple(_name(label, name) for name in value)


def _name_set(label: str, value: object) -> tuple[str, ...]:
    """``value`` as a canonical tuple of names: sorted, distinct, non-blank."""
    return tuple(sorted(set(_names(label, value))))


@dataclass(frozen=True)
class CalibrationIdentity:
    """The ``(plan, devices, view)`` capture a calibration verdict belongs to.

    One immutable triple, never three separate facts: a verdict agrees with an
    admitted selection only when the active plan, the exact camera set and the
    identities of the units those cameras were recorded on all name the same
    capture. Rows being present is not agreement — a document that covers part
    of a take, belongs to another plan, or predates a re-jack proves nothing
    about this capture, and must never authorize one.

    ``devices`` are the camera ids the calibration covers, canonical (sorted,
    distinct, non-blank). ``view`` names the unit behind each of those cameras,
    one entry per camera in ``devices`` order: the pairing, never a bare set of
    serials, so the same two serials on the same two ports in the other order is
    another capture and cannot inherit this one's pass.
    """

    plan: str
    devices: tuple[str, ...]
    view: tuple[str, ...]

    def __post_init__(self) -> None:
        _name("plan", self.plan)
        if not isinstance(self.devices, tuple) or any(
            not isinstance(name, str) for name in self.devices
        ):
            raise SimpleStepsError("devices must be a tuple of camera names")
        if list(self.devices) != sorted(set(self.devices)):
            raise SimpleStepsError("devices must be sorted and distinct")
        if not isinstance(self.view, tuple) or any(
            not isinstance(name, str) for name in self.view
        ):
            raise SimpleStepsError("view must be a tuple of unit identities")
        if len(self.view) != len(self.devices):
            raise SimpleStepsError("view must name exactly one unit per camera")
        for name in self.view:
            _name("view", name)

    @classmethod
    def of(
        cls, plan: object, devices: object, view: object
    ) -> CalibrationIdentity | None:
        """The canonical triple for ``plan``, its cameras and their units.

        ``devices`` and ``view`` are paired by position — the unit at index ``i``
        is the one behind the camera at index ``i`` — and the pairs are then
        ordered by camera, so canonicalising never loses which unit sits on
        which camera. ``None`` when nothing is admitted yet: with no selection
        there is no identity for evidence to agree or disagree with.
        """
        cameras = _names("devices", devices)
        units = _names("view", view)
        if len(cameras) != len(units):
            raise SimpleStepsError(
                f"view must name one unit per camera: {len(cameras)} cameras, "
                f"{len(units)} units"
            )
        behind: dict[str, str] = {}
        for camera, unit in zip(cameras, units, strict=True):
            known = behind.setdefault(camera, unit)
            if known != unit:
                raise SimpleStepsError(
                    f"camera {camera!r} is named with two different units"
                )
        named = tuple(sorted(behind))
        if not named:
            return None
        return cls(
            _name("plan", plan), named, tuple(behind[camera] for camera in named)
        )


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
        choose_angle_text=_text(raw, "choose_angle_text", where),
        auto_exposure_label=_text(raw, "auto_exposure_label", where),
        exposure_unit_label=_text(raw, "exposure_unit_label", where),
        roles=MappingProxyType(roles),
        verdict_labels=MappingProxyType(verdicts),
        continue_for_preview_label=_text(raw, "continue_for_preview_label", where),
        continue_label=_text(raw, "continue_label", where),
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


def evidence_for_verdict(verdict: CalibrationVerdict) -> CalibrationEvidence:
    """The evidence that resolves back to ``verdict`` (:func:`resolve_calibration_verdict`)."""
    checked = _checked_verdict(verdict)
    if checked is CalibrationVerdict.PASS:
        return CalibrationEvidence(is_preview=False, passed=True)
    if checked is CalibrationVerdict.FAIL:
        return CalibrationEvidence(is_preview=False, passed=False)
    return CalibrationEvidence(is_preview=True, passed=None)


@dataclass(frozen=True)
class CaptureRecord:
    """What a take remembers: its plan, its capture-time verdict, its cameras.

    Invariants: ``plan_id`` is a non-blank, unpadded string; every camera has a
    distinct id; an angle, when set, is one Step 2 offers; ``identity`` is the
    ``(plan, devices, view)`` capture the verdict was read from, and its devices
    are exactly the cameras the take admitted — a verdict without a describable
    capture is stored with ``None`` and can never confirm anything later.
    ``saved`` is the one resume view of the record, so resume and persistence
    cannot drift apart.
    """

    plan_id: str
    verdict: CalibrationVerdict
    assignments: tuple[PlanCameraAssignment, ...]
    identity: CalibrationIdentity | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.plan_id, str)
            or not self.plan_id.strip()
            or self.plan_id != self.plan_id.strip()
        ):
            raise SimpleStepsError(
                f"plan_id must be non-blank and unpadded: {self.plan_id!r}"
            )
        _checked_verdict(self.verdict)
        if (
            not isinstance(self.assignments, tuple)
            or not self.assignments
            or not all(isinstance(a, PlanCameraAssignment) for a in self.assignments)
        ):
            raise SimpleStepsError(
                "a capture record needs a tuple of plan camera assignments"
            )
        ids = [a.device_id for a in self.assignments]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise SimpleStepsError(f"camera assigned twice: {', '.join(repeated)}")
        if self.identity is not None:
            if not isinstance(self.identity, CalibrationIdentity):
                raise SimpleStepsError("identity must be a CalibrationIdentity or None")
            if self.identity.devices != tuple(sorted(set(ids))):
                raise SimpleStepsError(
                    "the capture identity does not name the cameras the take admitted"
                )

    def saved(self) -> SavedSession:
        """The resume view of this record."""
        return SavedSession(self.plan_id, self.assignments)

    def to_json(self) -> dict[str, object]:
        """The record as the JSON object persisted beside the take."""
        payload: dict[str, object] = {
            "schema_version": _CAPTURE_SCHEMA,
            PLAN_ID_KEY: self.plan_id,
            _VERDICT_KEY: self.verdict.value,
            _ASSIGNMENTS_KEY: [
                {"camera_id": item.device_id, "angle": item.angle}
                for item in self.assignments
            ],
        }
        if self.identity is not None:
            payload[_IDENTITY_KEY] = {
                "plan": self.identity.plan,
                "devices": list(self.identity.devices),
                "view": list(self.identity.view),
            }
        return payload


def capture_identity(
    media: SessionMedia, calibrated: Sequence[str]
) -> CalibrationIdentity | None:
    """The ``(plan, devices, view)`` identity of the capture ``media`` holds.

    ``calibrated`` are the camera ids a document covers; each must be bound to a
    view, whose identity is the unit behind *that* camera, so the triple carries
    the camera-to-unit pairing. The same view names on re-jacked units yield a
    different identity, and so does swapping two units between two ports.
    ``None`` when nothing is calibrated.
    """
    if not isinstance(media, SessionMedia):
        raise SimpleStepsError("media must be a SessionMedia")
    devices = _name_set("devices", calibrated)
    if not devices:
        return None
    return CalibrationIdentity.of(media.plan_name, devices, _units(media, devices))


def _units(media: SessionMedia, calibrated: Sequence[str]) -> tuple[str, ...]:
    """The identity of the unit behind each camera in ``calibrated``, in order.

    A calibrated camera the session binds to no view has no unit to name, so it
    is refused rather than dropped: dropping it would leave that camera's unit
    axis unverifiable and let a partial document read as agreement.
    """
    bound = {view.view: view.identity for view in media.views}
    missing = [name for name in calibrated if name not in bound]
    if missing:
        raise SimpleStepsError(f"no session view is bound to camera {missing[0]!r}")
    return tuple(bound[name] for name in calibrated)


def calibration_evidence(
    media: SessionMedia | None, admitted: CalibrationIdentity | None = None
) -> CalibrationEvidence | None:
    """Derive the Step 3 evidence from the session's applied intrinsics document.

    ``None`` — no session, no intrinsics, an unreadable or malformed document,
    a non-finite RMS, or an ``admitted`` identity the document does not
    describe — means unknown: it resolves to ``PREVIEW_ONLY`` and can never read
    as a pass. ``passed`` reuses :attr:`IntrinsicsRecord.ok` (the shared
    frame-count and RMS standard), so the panel cannot drift from the
    calibration CLI's own verdict and no new threshold lives here.

    With ``admitted`` the reading is by identity, not presence: the document must
    cover exactly the admitted cameras of exactly the active plan on exactly the
    admitted camera units, or it proves nothing about this capture. A row short
    of the standard still reads ``FAIL`` whoever it belongs to — the identity
    gate only ever withholds a pass, never a refusal.
    """
    if media is None:
        return None
    if not isinstance(media, SessionMedia):
        raise SimpleStepsError("media must be a SessionMedia or None")
    if admitted is not None and not isinstance(admitted, CalibrationIdentity):
        raise SimpleStepsError("admitted must be a CalibrationIdentity or None")
    path = media.intrinsics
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
    errors = [float(record.rms_px) for record in parsed]
    if any(not math.isfinite(value) or value < 0.0 for value in errors):
        return None
    passed = all(record.ok for record in parsed)
    if passed and admitted is not None and not _describes(media, parsed, admitted):
        return None
    return CalibrationEvidence(
        is_preview=False,
        passed=passed,
        reprojection_error_px=max(errors),
    )


def _describes(
    media: SessionMedia, records: Sequence[Any], admitted: CalibrationIdentity
) -> bool:
    """Whether these calibrated rows name exactly the admitted capture.

    A row the identity rules reject (a blank camera name, a blank plan) describes
    no capture, so it agrees with nothing rather than raising: an unusable
    document stays unknown, never a pass and never a crash.
    """
    calibrated = tuple(str(record.camera_id) for record in records)
    try:
        return capture_identity(media, calibrated) == admitted
    except SimpleStepsError:
        return False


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
    """Step 4: Record only with a selected plan; REC, elapsed time and Stop.

    REC is honest: pressing Record only *asks* the recorder to start, and the
    indicator and the clock appear when :meth:`acknowledge_started` confirms
    the recorder is streaming. Stop is a request too: the take stays on screen
    until the controller finalizes or aborts it.
    """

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
        self._pending = False
        self._stopping = False
        scale = self.settings.rec_font_scale
        self.rec_indicator = _scaled_font_label(scale)
        self.rec_indicator.setObjectName("simpleRecIndicator")
        self.elapsed_label = _scaled_font_label(scale)
        self.plan_label = QLabel("")
        self.reason_label = QLabel("")
        self.reason_label.setWordWrap(True)
        self.plan_picker = QComboBox()
        describe(
            self.plan_picker,
            "Choose the capture plan this take records with.",
            name="Capture plan",
        )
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
        self._pictures = QVBoxLayout()
        column.addLayout(self._pictures, 1)
        column.addLayout(buttons)

    def show_pictures(self, pictures: QWidget) -> None:
        """Fill the room between the plan and the buttons with ``pictures``."""
        self._pictures.addWidget(pictures, 1)

    # -- state --------------------------------------------------------------------
    @property
    def resolution(self) -> PlanResolution:
        """The plan resolution Record is currently showing."""
        return self._resolution

    @property
    def take_resolution(self) -> PlanResolution:
        """The plan the take in flight (or the one about to start) records."""
        return self._take or self._resolution

    @property
    def recording(self) -> bool:
        """True while a started take is running."""
        return self._started is not None

    @property
    def starting(self) -> bool:
        """True while Start waits for the recorder's acknowledgement."""
        return self._pending

    @property
    def stopping(self) -> bool:
        """True while Stop waits for the recorder to finalize the take."""
        return self._stopping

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
        if not self.recording and not self._pending:
            self._take = None
        self._fill_picker()
        self._render()

    def take_metadata(self, base: Mapping[str, object]) -> dict[str, object]:
        """``base`` plus the plan of the take just recorded (or about to be).

        Raises ``ValueError`` when no plan is selected.
        """
        return stamp_plan_id(base, self.take_resolution)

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
        if self._pending or self.recording or not self._resolution.record_allowed:
            return
        self._take = self._resolution
        self._pending = True
        self._render()
        self.record_requested.emit(str(self._resolution.plan_id))

    def acknowledge_started(self) -> None:
        """The recorder confirmed it is streaming: REC and the clock start here.

        Precondition: a take was requested and has not been refused or
        finished. A violation raises, also under ``python -O``: an indicator
        that lies is worse than none.
        """
        require(self._pending, "no take is waiting for the recorder to start")
        assert self._pending  # require() already raised otherwise
        self._pending = False
        self._started = self._now()
        self._timer.start()
        self._render()

    def _stop_clicked(self) -> None:
        if not (self.recording or self._pending) or self._stopping:
            return
        self._stopping = True
        self._render()
        self.stop_requested.emit()

    def abort_take(self) -> None:
        """Discard a pending or running take that produced no reviewable session."""
        self._timer.stop()
        self._started = None
        self._pending = False
        self._stopping = False
        self._take = None
        self._render()

    def finish_recording(self) -> None:
        """The recorder has stopped (by Stop or by itself)."""
        self._timer.stop()
        self._started = None
        self._pending = False
        self._stopping = False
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
        status = self._status_text(resolution)
        self.reason_label.setText(status)
        self.reason_label.setVisible(bool(status))
        self.plan_picker.setVisible(self._offer is not None)
        self.plan_picker.setEnabled(not running and not self._pending)
        self.record_button.setEnabled(
            resolution.record_allowed and not running and not self._pending
        )
        describe(self.record_button, resolution.reason or "Start a take")
        self.stop_button.setEnabled((running or self._pending) and not self._stopping)
        describe(
            self.stop_button,
            "Waiting for the recorder to finish…"
            if self._stopping
            else "End the take, even while it is still starting",
        )
        self.restyle()

    def _status_text(self, resolution: PlanResolution) -> str:
        """What the step tells the operator beneath the plan line."""
        if self._stopping:
            return "Stopping: waiting for the recorder to finish the take…"
        if self._pending:
            return "Starting the recorder…"
        return resolution.reason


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
        describe(self.next_button, "Go back to Record and start the next swing.")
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


def save_capture_record(root: Path, record: CaptureRecord) -> Path:
    """Publish ``record`` in the session folder ``root`` atomically.

    Publication is all-or-nothing (#17000): the payload goes to a staging
    file, is validated by parsing that file back, and only then is moved onto
    the record name with :func:`os.replace`. A failure at any step publishes
    nothing and leaves a previously saved record intact. Postcondition:
    :func:`load_capture_record` reads back exactly ``record``, so resume
    never loads a session the writer could not describe. Raises
    ``TypeError``/``SimpleStepsError``/``OSError`` on a violation.
    """
    if not isinstance(record, CaptureRecord):
        raise TypeError("record must be a CaptureRecord")
    folder = Path(root)
    if not folder.is_dir():
        raise SimpleStepsError(f"{folder} is not a session folder")
    path = folder / CAPTURE_RECORD_FILE
    stage = folder / f".{path.name}.staging"
    try:
        stage.write_text(
            json.dumps(record.to_json(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if _read_record_payload(stage) != record:
            raise SimpleStepsError(f"{path.name}: did not read back as written")
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)
    return path


def _assignments_from_json(raw: object, where: str) -> tuple[PlanCameraAssignment, ...]:
    """Validate the persisted assignment list (one row per camera)."""
    if not isinstance(raw, list) or not raw:
        raise SimpleStepsError(f"{where}: {_ASSIGNMENTS_KEY} must be a non-empty list")
    rows: list[PlanCameraAssignment] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise SimpleStepsError(
                f"{where}: {_ASSIGNMENTS_KEY}[{index}] must be an object"
            )
        camera_id = item.get("camera_id")
        if not isinstance(camera_id, str) or not camera_id.strip():
            raise SimpleStepsError(
                f"{where}: {_ASSIGNMENTS_KEY}[{index}].camera_id must be a camera name"
            )
        angle = item.get("angle")
        if angle is not None and not isinstance(angle, str):
            raise SimpleStepsError(
                f"{where}: {_ASSIGNMENTS_KEY}[{index}].angle must be a string or null"
            )
        try:
            rows.append(PlanCameraAssignment(camera_id, angle))
        except (TypeError, ValueError) as exc:
            raise SimpleStepsError(f"{where}: {exc}") from exc
    return tuple(rows)


def _identity_from_json(raw: object, where: str) -> CalibrationIdentity:
    """Validate the persisted capture identity (one (plan, devices, view) triple)."""
    if not isinstance(raw, dict):
        raise SimpleStepsError(f"{where}: {_IDENTITY_KEY} must be an object")
    names: dict[str, list[str]] = {}
    for key in ("devices", "view"):
        value = raw.get(key)
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(name, str) and name.strip() for name in value)
        ):
            raise SimpleStepsError(
                f"{where}: {_IDENTITY_KEY}.{key} must be a non-empty list of names"
            )
        names[key] = list(value)
    try:
        # Taken verbatim: ``view`` is paired with ``devices`` by position, so
        # sorting one axis here would move units between cameras. The identity
        # itself refuses devices that are not sorted and distinct.
        return CalibrationIdentity(
            _text(raw, "plan", f"{where}: {_IDENTITY_KEY}"),
            tuple(names["devices"]),
            tuple(names["view"]),
        )
    except (SimpleStepsError, TypeError) as exc:
        raise SimpleStepsError(f"{where}: {_IDENTITY_KEY}: {exc}") from exc


def _read_record_payload(path: Path) -> CaptureRecord:
    """Parse and validate the capture record stored at ``path``.

    Failure messages name the file, never a directory: they reach the
    operator banner (bounded, #17000). Raises ``SimpleStepsError`` when the
    file is missing, unreadable, not the agreed schema, or breaks
    :class:`CaptureRecord`'s invariants.
    """
    where = path.name
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SimpleStepsError(
            f"{where}: this session has no capture record; record a take in "
            "Simple mode first"
        ) from exc
    except OSError as exc:
        raise SimpleStepsError(f"{where}: cannot be read") from exc
    except json.JSONDecodeError as exc:
        raise SimpleStepsError(f"{where}: not valid JSON") from exc
    if not isinstance(raw, dict):
        raise SimpleStepsError(f"{where}: must be a JSON object")
    if raw.get("schema_version") != _CAPTURE_SCHEMA:
        raise SimpleStepsError(f"{where}: schema_version must be {_CAPTURE_SCHEMA!r}")
    verdict_text = raw.get(_VERDICT_KEY)
    try:
        verdict = CalibrationVerdict(verdict_text)
    except ValueError as exc:
        raise SimpleStepsError(
            f"{where}: {_VERDICT_KEY} must be one of "
            f"{[v.value for v in CalibrationVerdict]}, got {verdict_text!r}"
        ) from exc
    return CaptureRecord(
        plan_id=_text(raw, PLAN_ID_KEY, where),
        verdict=verdict,
        assignments=_assignments_from_json(raw.get(_ASSIGNMENTS_KEY), where),
        identity=(
            None
            if _IDENTITY_KEY not in raw
            else _identity_from_json(raw[_IDENTITY_KEY], where)
        ),
    )


def load_capture_record(root: Path) -> CaptureRecord:
    """Read the record a finalized take wrote in ``root``.

    Raises ``SimpleStepsError`` naming the file when it is missing, is not the
    agreed schema, or breaks :class:`CaptureRecord`'s invariants: resume must
    be refused with a reason, never skipped silently.
    """
    return _read_record_payload(Path(root) / CAPTURE_RECORD_FILE)
