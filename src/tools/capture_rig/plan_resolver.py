"""Simple-mode plan resolution and resume routing, with no Qt (#16850).

The operator assigns an angle (face-on, down-the-line, overhead) to each
camera in Step 2. This module decides which built-in plan that assignment
means:

* exactly one built-in plan has **that view set** -> it is selected;
* several do -> the operator picks one of them (a picker, never a guess);
* none does, or an assignment is incomplete -> Record is blocked with a
  reason that names the offending camera(s).

Camera count alone never selects a plan, and there is no "nearest plan":
a plan is chosen only on an exact view-set match.

It also decides where a returning session lands. Step 4 Record is used only
after every saved camera is re-verified as Live and still on its saved angle,
and the saved plan still fits; anything else lands on Step 2.

Every contract raises explicitly (``PlanResolverError`` or ``TypeError``),
so it also holds under ``python -O``.

**Interface for P0a (#16849).** ``simple_panel.py`` hands Step 2's choices in
as :class:`CameraAssignment` tuples and its Live / Stalled / Missing chips as
:class:`CameraStatus` tuples, and reads :class:`SimpleStep` for navigation.
Nothing here imports ``simple_panel``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum, IntEnum, auto

__all__ = [
    "ANGLES",
    "DEFAULT_CATALOG",
    "PLAN_ID_KEY",
    "BuiltinPlan",
    "CameraAssignment",
    "CameraHealth",
    "CameraStatus",
    "PlanCatalog",
    "PlanResolution",
    "PlanResolverError",
    "ResolutionStatus",
    "ResumeDecision",
    "SavedSession",
    "SimpleStep",
    "TakeVerdict",
    "choose_plan",
    "resolve_plan",
    "resume_step",
    "stamp_plan_id",
]

#: Camera angles Step 2 offers: face-on, down-the-line, overhead.
ANGLES: tuple[str, ...] = ("FO", "DTL", "OH")
#: Key the selected plan is written under in a take's metadata.
PLAN_ID_KEY = "plan_id"
_JOIN = " + "
#: A picker is offered only when there is a real choice to make.
_MIN_PICKER_CHOICES = 2


class PlanResolverError(ValueError):
    """A plan, assignment, resolution or resume contract was violated."""


class SimpleStep(IntEnum):
    """The five Simple-mode steps, numbered as the stepper shows them."""

    CONNECT = auto()
    ASSIGN = auto()
    CALIBRATE = auto()
    RECORD = auto()
    REVIEW = auto()


class CameraHealth(Enum):
    """The P0a camera chip states."""

    LIVE = "live"
    STALLED = "stalled"
    MISSING = "missing"


class TakeVerdict(Enum):
    """Review verdict: calibrated, or usable only as a preview."""

    CALIBRATED = "calibrated"
    PREVIEW_ONLY = "preview_only"


class ResolutionStatus(Enum):
    SELECTED = "selected"
    CHOOSE = "choose"
    BLOCKED = "blocked"


def _name(label: str, value: object) -> str:
    """Return ``value`` if it is a non-blank, unpadded ``str``."""
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a str, got {type(value).__name__}")
    if not value.strip() or value != value.strip():
        raise PlanResolverError(f"{label} must be non-blank and unpadded: {value!r}")
    return value


def _angle(label: str, value: object) -> str:
    if _name(label, value) not in ANGLES:
        raise PlanResolverError(f"{label} must be one of {ANGLES}: {value!r}")
    return str(value)


def _tuple_of(label: str, value: object, kind: type) -> tuple[object, ...]:
    """Return ``value`` if it is a tuple whose items are all ``kind``."""
    if not isinstance(value, tuple) or not all(isinstance(v, kind) for v in value):
        raise TypeError(f"{label} must be a tuple of {kind.__name__}")
    return value


def _views(angles: frozenset[str]) -> str:
    """``FO + DTL`` in the order of :data:`ANGLES`."""
    return _JOIN.join(a for a in ANGLES if a in angles)


@dataclass(frozen=True)
class BuiltinPlan:
    """A built-in plan: an id, a title and the exact view set it records."""

    plan_id: str
    title: str
    angles: frozenset[str]

    def __post_init__(self) -> None:
        _name("plan_id", self.plan_id)
        _name("title", self.title)
        if not isinstance(self.angles, frozenset):
            raise TypeError("angles must be a frozenset")
        if not self.angles:
            raise PlanResolverError(f"plan {self.plan_id!r} needs at least one angle")
        for angle in self.angles:
            _angle(f"plan {self.plan_id!r} angle", angle)


@dataclass(frozen=True)
class PlanCatalog:
    """Plans the resolver may select; ids are unique."""

    plans: tuple[BuiltinPlan, ...]

    def __post_init__(self) -> None:
        _tuple_of("plans", self.plans, BuiltinPlan)
        if not self.plans:
            raise PlanResolverError("a plan catalog needs at least one plan")
        ids = [plan.plan_id for plan in self.plans]
        if len(set(ids)) != len(ids):
            raise PlanResolverError(f"plan ids must be unique: {ids}")

    def fitting(self, angles: frozenset[str]) -> tuple[BuiltinPlan, ...]:
        """Plans whose view set equals ``angles`` exactly."""
        return tuple(plan for plan in self.plans if plan.angles == angles)

    def of_size(self, count: int) -> tuple[BuiltinPlan, ...]:
        """Plans that use ``count`` cameras (shown to explain a blocker)."""
        return tuple(plan for plan in self.plans if len(plan.angles) == count)


FO, DTL, OH = ANGLES
#: The shipped plans. Every view set is distinct, so this catalog alone is
#: never ambiguous; extra catalogs (user or session plans) may be.
DEFAULT_CATALOG = PlanCatalog(
    (
        BuiltinPlan(
            "three_view", "Face-on, down-the-line and overhead", frozenset(ANGLES)
        ),
        BuiltinPlan("face_on_dtl", "Face-on and down-the-line", frozenset({FO, DTL})),
        BuiltinPlan("dtl_only", "Down-the-line only", frozenset({DTL})),
        BuiltinPlan("face_on_only", "Face-on only", frozenset({FO})),
    )
)


@dataclass(frozen=True)
class CameraAssignment:
    """Step 2's choice for one camera; ``angle`` is ``None`` until chosen."""

    device_id: str
    angle: str | None

    def __post_init__(self) -> None:
        _name("device_id", self.device_id)
        if self.angle is not None:
            _angle(f"angle of {self.device_id}", self.angle)

    def label(self) -> str:
        """Return ``device_id=angle``, the form used in resolver messages."""
        return f"{self.device_id}={self.angle}"


@dataclass(frozen=True)
class PlanResolution:
    """The resolver's verdict.

    Invariants: ``SELECTED`` has a ``plan_id`` that is the only candidate and
    no reason; ``CHOOSE`` has no ``plan_id``, two or more candidates and a
    reason; ``BLOCKED`` has no ``plan_id``, no candidates and a reason.
    """

    status: ResolutionStatus
    plan_id: str | None
    candidates: tuple[str, ...]
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.status, ResolutionStatus):
            raise TypeError("status must be a ResolutionStatus")
        _tuple_of("candidates", self.candidates, str)
        if not isinstance(self.reason, str):
            raise TypeError("reason must be a str")
        if self.status is ResolutionStatus.SELECTED:
            valid = self.candidates == (self.plan_id,) and not self.reason
        else:
            enough = len(self.candidates) >= _MIN_PICKER_CHOICES
            some = (
                enough
                if self.status is ResolutionStatus.CHOOSE
                else not self.candidates
            )
            valid = self.plan_id is None and some and bool(self.reason.strip())
        if not valid:
            raise PlanResolverError(f"inconsistent {self.status.value} resolution")

    @property
    def record_allowed(self) -> bool:
        """True only for a ``SELECTED`` resolution: Record needs exactly one plan."""
        return self.status is ResolutionStatus.SELECTED

    @classmethod
    def selected(cls, plan_id: str) -> PlanResolution:
        """Build the ``SELECTED`` verdict for ``plan_id`` (its only candidate)."""
        return cls(ResolutionStatus.SELECTED, plan_id, (plan_id,), "")

    @classmethod
    def blocked(cls, reason: str) -> PlanResolution:
        """Build the ``BLOCKED`` verdict; ``reason`` tells the user what to fix."""
        return cls(ResolutionStatus.BLOCKED, None, (), reason)


def _blocker(assignments: tuple[CameraAssignment, ...]) -> str:
    """Reason the assignment cannot be recorded yet, or ``""`` if it can."""
    if not assignments:
        return "No cameras are assigned. Assign an angle to each camera in Step 2."
    for item in assignments:
        if item.angle is None:
            return f"Camera {item.device_id} has no angle. Choose one in Step 2."
    owners: dict[str, list[str]] = {}
    for item in assignments:
        owners.setdefault(str(item.angle), []).append(item.device_id)
    for angle, devices in owners.items():
        if len(devices) > 1:
            return f"{angle} is assigned to {' and '.join(devices)}. Give each camera its own angle."
    return ""


def _no_fit(assignments: tuple[CameraAssignment, ...], catalog: PlanCatalog) -> str:
    angles = frozenset(str(a.angle) for a in assignments)
    used = frozenset().union(*(plan.angles for plan in catalog.plans))
    unused = [a for a in assignments if a.angle not in used]
    named = unused or list(assignments)
    same = catalog.of_size(len(assignments))
    offer = ", ".join(f"{p.plan_id} ({_views(p.angles)})" for p in same) or "none"
    return (
        f"No built-in plan records exactly {_views(angles)} "
        f"({', '.join(a.label() for a in named)}). "
        f"Plans for {len(assignments)} camera(s): {offer}. Change the angles in Step 2."
    )


def resolve_plan(
    assignments: tuple[CameraAssignment, ...],
    catalog: PlanCatalog = DEFAULT_CATALOG,
) -> PlanResolution:
    """Resolve Step 2's assignments to a plan, a picker, or a named blocker.

    Raises:
        TypeError: ``assignments`` is not a tuple of :class:`CameraAssignment`,
            or ``catalog`` is not a :class:`PlanCatalog`.
        PlanResolverError: A device appears twice.
    """
    _tuple_of("assignments", assignments, CameraAssignment)
    if not isinstance(catalog, PlanCatalog):
        raise TypeError("catalog must be a PlanCatalog")
    devices = [a.device_id for a in assignments]
    repeated = sorted({d for d in devices if devices.count(d) > 1})
    if repeated:
        raise PlanResolverError(f"device assigned twice: {', '.join(repeated)}")
    reason = _blocker(assignments)
    if reason:
        return PlanResolution.blocked(reason)
    angles = frozenset(str(a.angle) for a in assignments)
    fits = catalog.fitting(angles)
    if len(fits) == 1:
        return PlanResolution.selected(fits[0].plan_id)
    if not fits:
        return PlanResolution.blocked(_no_fit(assignments, catalog))
    return PlanResolution(
        ResolutionStatus.CHOOSE,
        None,
        tuple(plan.plan_id for plan in fits),
        f"{len(fits)} built-in plans record {_views(angles)}. Pick one to enable Record.",
    )


def choose_plan(resolution: PlanResolution, plan_id: str) -> PlanResolution:
    """Select ``plan_id`` from a picker resolution.

    Raises ``PlanResolverError`` unless ``resolution`` is a picker and
    ``plan_id`` is one of its candidates; there is no nearest match.
    """
    if not isinstance(resolution, PlanResolution):
        raise TypeError("resolution must be a PlanResolution")
    if resolution.status is not ResolutionStatus.CHOOSE:
        raise PlanResolverError("only a picker resolution accepts a choice")
    if plan_id not in resolution.candidates:
        raise PlanResolverError(
            f"{plan_id!r} is not one of the fitting plans {resolution.candidates}"
        )
    return PlanResolution.selected(plan_id)


def stamp_plan_id(
    metadata: Mapping[str, object], resolution: PlanResolution
) -> dict[str, object]:
    """A copy of ``metadata`` with :data:`PLAN_ID_KEY` set to the selected plan.

    Raises ``PlanResolverError`` if no plan is selected or ``metadata``
    already names a different plan. ``metadata`` is never mutated.
    """
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    if not isinstance(resolution, PlanResolution):
        raise TypeError("resolution must be a PlanResolution")
    if not resolution.record_allowed:
        raise PlanResolverError(f"no plan is selected: {resolution.reason}")
    existing = metadata.get(PLAN_ID_KEY, resolution.plan_id)
    if existing != resolution.plan_id:
        raise PlanResolverError(
            f"metadata {PLAN_ID_KEY} is {existing!r}, not {resolution.plan_id!r}"
        )
    return {**metadata, PLAN_ID_KEY: resolution.plan_id}


# -- resume -----------------------------------------------------------------------
@dataclass(frozen=True)
class CameraStatus:
    """A camera as P0a sees it now: its chip state and its current angle."""

    device_id: str
    health: CameraHealth
    angle: str | None

    def __post_init__(self) -> None:
        CameraAssignment(self.device_id, self.angle)
        if not isinstance(self.health, CameraHealth):
            raise TypeError("health must be a CameraHealth")


@dataclass(frozen=True)
class SavedSession:
    """What a session remembers: its plan and the assignment recorded with it."""

    plan_id: str
    assignments: tuple[CameraAssignment, ...]

    def __post_init__(self) -> None:
        _name("plan_id", self.plan_id)
        _tuple_of("assignments", self.assignments, CameraAssignment)
        if not self.assignments:
            raise PlanResolverError("a saved session needs its camera assignments")


@dataclass(frozen=True)
class ResumeDecision:
    """Where a returning session lands; Record carries the re-resolved plan."""

    step: SimpleStep
    reason: str
    resolution: PlanResolution | None = field(default=None)

    def __post_init__(self) -> None:
        at_record = self.step is SimpleStep.RECORD
        selected = self.resolution is not None and self.resolution.record_allowed
        if at_record != selected or at_record == bool(self.reason):
            raise PlanResolverError("Record needs a selected plan and no reason")


def _camera_problem(saved: SavedSession, cameras: tuple[CameraStatus, ...]) -> str:
    now = {camera.device_id: camera for camera in cameras}
    for item in saved.assignments:
        camera = now.get(item.device_id)
        if camera is None:
            return f"Camera {item.device_id} ({item.angle}) is not connected."
        if camera.health is not CameraHealth.LIVE:
            return f"Camera {item.device_id} ({item.angle}) is {camera.health.value}, not Live."
        if camera.angle != item.angle:
            return f"Camera {item.device_id} was {item.angle}, now {camera.angle}."
    known = {item.device_id for item in saved.assignments}
    extra = [c.device_id for c in cameras if c.device_id not in known and c.angle]
    if extra:
        return f"Camera {', '.join(extra)} was not in this session's assignment."
    return ""


def resume_step(
    saved: SavedSession,
    cameras: tuple[CameraStatus, ...],
    catalog: PlanCatalog = DEFAULT_CATALOG,
) -> ResumeDecision:
    """Record only if every saved camera is Live on its saved angle and the
    saved plan still fits; otherwise Step 2 with the reason.

    Raises ``TypeError`` for a non-:class:`SavedSession` or a ``cameras``
    value that is not a tuple of :class:`CameraStatus`.
    """
    if not isinstance(saved, SavedSession):
        raise TypeError("saved must be a SavedSession")
    _tuple_of("cameras", cameras, CameraStatus)
    problem = _camera_problem(saved, cameras)
    if problem:
        return ResumeDecision(SimpleStep.ASSIGN, problem)
    resolution = resolve_plan(saved.assignments, catalog)
    if saved.plan_id not in resolution.candidates:
        return ResumeDecision(
            SimpleStep.ASSIGN,
            f"Saved plan {saved.plan_id} no longer fits this assignment. "
            f"{resolution.reason}".strip(),
        )
    return ResumeDecision(SimpleStep.RECORD, "", PlanResolution.selected(saved.plan_id))
