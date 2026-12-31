"""Matched rigid-twin comparison and physical delivered-loft verification.

Frame ``z_up_rh``: x to the target, z up, y to the left of the target. Angles
are degrees at impact for a right-handed club (a left-handed one mirrors it). Loft
is the elevation of the face normal, as in ``grip_driven_shaft``. Positive signs:

- ``forward_shaft_lean_deg``: hands ahead of the head (lowers loft)
- ``dynamic_shaft_lead_deg``: elastic tip lead (raises loft)
- ``closure_deg``: total face closure about the bore axis (lowers loft)
- ``droop_deg``: elastic toe-down rotation about the target line

Only supplied impact data is checked; ball flight is not inferred.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
import numbers
import re
from typing import Any, NoReturn

import numpy as np

_SHA256 = re.compile(r"[0-9a-f]{64}")
_MAX_MAGNITUDE = 1e6
#: Tolerances here are chosen, not measured.
DEFAULT_LOFT_TOL_DEG = 0.05
MAX_LOFT_TOL_DEG = 0.5
SPEED_TOL_MPS = 1e-3
_RIGID_MOTION_TOL = {
    "impact_time_s": 1e-6,
    "rigid_component_speed_mps": SPEED_TOL_MPS,
    "forward_shaft_lean_deg": 1e-3,
}
_RANGES = {
    "loft_delta_deg": (-6.0, 6.0),
    "lie_delta_deg": (-6.0, 6.0),
    "face_angle_delta_deg": (-6.0, 6.0),
    "static_loft_deg": (-10.0, 80.0),
    "lie_deg": (40.0, 85.0),
    "shaft_length_m": (0.5, 1.5),
    "head_mass_kg": (0.05, 0.60),
    "mass_kg": (0.02, 0.10),
    "radius_m": (0.015, 0.030),
    "cor": (0.01, 1.0),
    "impact_time_s": (0.0, _MAX_MAGNITUDE),
    "clubhead_speed_mps": (0.0, 150.0),
    "rigid_component_speed_mps": (0.0, 150.0),
    "tip_deflection_velocity_mps": (-150.0, 150.0),
    "forward_shaft_lean_deg": (-45.0, 45.0),
    "dynamic_shaft_lead_deg": (-30.0, 30.0),
    "closure_deg": (-90.0, 90.0),
    "droop_deg": (-30.0, 30.0),
    "delivered_loft_deg": (-90.0, 90.0),
}


class RigidTwinComparisonError(ValueError):
    """Fail-closed comparison error carrying a stable ``code``."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def _fail(code: str, message: str) -> NoReturn:
    raise RigidTwinComparisonError(message, code=code)


def _number(value: object, name: str) -> float:
    """Finite bounded float; NumPy scalars pass, bools and strings do not."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        _fail("INVALID_TYPE", f"{name} must be a real non-bool number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or abs(number) > _MAX_MAGNITUDE:
        _fail("NON_FINITE_VALUE", f"{name} must be finite and bounded")
    return number + 0.0  # turns -0.0 into 0.0


def _require(kind: type, value: object, name: str) -> None:
    if type(value) is not kind or value == "":
        _fail("INVALID_TYPE", f"{name} must be a non-empty {kind.__name__}")


def _coerce_numbers(spec: Any) -> None:
    """Replace each numeric field by its float value, checked against _RANGES."""
    for name in (f.name for f in fields(spec) if f.name in _RANGES):
        number = _number(getattr(spec, name), name)
        low, high = _RANGES[name]
        if not low <= number <= high:
            _fail("OUT_OF_RANGE", f"{name} must be in [{low}, {high}]")
        object.__setattr__(spec, name, number)


def _triple(value: Any, name: str) -> tuple[Any, Any, Any]:
    if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 3:
        _fail("INVALID_TYPE", f"{name} must have three components")
    return tuple(value)


def _vector(value: object, name: str) -> tuple[float, ...]:
    return tuple(_number(item, name) for item in _triple(value, name))


def _inertia(value: object, name: str) -> tuple[tuple[float, ...], ...]:
    """Symmetric positive-definite tensor obeying the rigid-body triangle rule."""
    rows = tuple(_vector(row, name) for row in _triple(value, name))
    tensor = np.array(rows)
    low, mid, high = np.linalg.eigvalsh(tensor)
    if np.abs(tensor - tensor.T).max() > 1e-12 or low <= 0.0 or low + mid <= high:
        _fail("INVALID_INERTIA_TENSOR", f"{name} is not a physical rigid body")
    return rows


@dataclass(frozen=True, slots=True)
class SleeveSetting:
    """Adapter offsets, as measured under the build's ``address_convention``."""

    loft_delta_deg: float
    lie_delta_deg: float
    face_angle_delta_deg: float

    def __post_init__(self) -> None:
        _coerce_numbers(self)


@dataclass(frozen=True, slots=True)
class ClubBuildSpec:
    """Build shared by both twins; CG and inertia (about the CG) in the head frame."""

    club_id: str
    static_loft_deg: float
    lie_deg: float
    shaft_length_m: float
    head_mass_kg: float
    head_cg_m: tuple[float, ...]
    head_inertia_kg_m2: tuple[tuple[float, ...], ...]
    sleeve: SleeveSetting
    handedness: str
    address_convention: str

    def __post_init__(self) -> None:
        _require(str, self.club_id, "club_id")
        _require(SleeveSetting, self.sleeve, "sleeve")
        _coerce_numbers(self)
        cg = _vector(self.head_cg_m, "head_cg_m")
        inertia = _inertia(self.head_inertia_kg_m2, "head_inertia_kg_m2")
        object.__setattr__(self, "head_cg_m", cg)
        object.__setattr__(self, "head_inertia_kg_m2", inertia)
        if self.handedness not in ("right", "left"):
            _fail("INVALID_TYPE", "handedness must be right or left")
        if self.address_convention not in ("square_face", "soled"):
            _fail("INVALID_TYPE", "address_convention must be square_face or soled")


@dataclass(frozen=True, slots=True)
class BallSetupSpec:
    """Ball setup identity for matching a flex run to its rigid twin."""

    ball_model: str
    mass_kg: float
    radius_m: float
    cor: float

    def __post_init__(self) -> None:
        _require(str, self.ball_model, "ball_model")
        _coerce_numbers(self)


@dataclass(frozen=True, slots=True)
class TwinRunKinematics:
    """Impact kinematics for one flex or rigid-twin run, validated eagerly.

    ``tip_deflection_velocity_mps`` is the signed magnitude of the whole head
    velocity difference from the rigid club, not one component of it.
    """

    run_id: str
    is_rigid_twin: bool
    grip_history_sha256: str
    club_build: ClubBuildSpec
    ball_setup: BallSetupSpec
    impact_time_s: float
    clubhead_speed_mps: float
    rigid_component_speed_mps: float
    tip_deflection_velocity_mps: float
    static_loft_deg: float
    forward_shaft_lean_deg: float
    dynamic_shaft_lead_deg: float
    closure_deg: float
    droop_deg: float
    delivered_loft_deg: float
    loft_override_applied: bool = False

    def __post_init__(self) -> None:
        _require(str, self.run_id, "run_id")
        _require(bool, self.is_rigid_twin, "is_rigid_twin")
        _require(bool, self.loft_override_applied, "loft_override_applied")
        _require(ClubBuildSpec, self.club_build, "club_build")
        _require(BallSetupSpec, self.ball_setup, "ball_setup")
        _require(str, self.grip_history_sha256, "grip_history_sha256")
        if not _SHA256.fullmatch(self.grip_history_sha256):
            _fail("GRIP_HISTORY_MISMATCH", "grip hash must be 64 lowercase hex chars")
        _coerce_numbers(self)
        if self.static_loft_deg != self.club_build.static_loft_deg:
            _fail("CLUB_BUILD_MISMATCH", "static_loft_deg must equal the build's loft")


@dataclass(frozen=True, slots=True)
class RigidTwinComparisonResult:
    """Immutable flex-versus-rigid comparison with verified physical loft."""

    grip_history_sha256: str
    recoil_velocity_contribution_mps: float
    rigid_twin_speed_delta_mps: float
    delivered_loft_deg: float
    expected_physical_loft_deg: float
    loft_residual_deg: float
    physical_loft_verified: bool


def expected_loft_deg(run: TwinRunKinematics) -> float:
    """Loft implied by the run's angles, by composing finite rotations.

    The face normal at static plus sleeve loft is turned by closure about the
    bore axis (at lie plus sleeve lie), then droop about x, then lead minus lean
    about y. Without closure and droop this is static + sleeve + lead - lean.
    Another rotation order differs only by products of the angles.
    """
    build = run.club_build
    sleeve = build.sleeve
    loft_deg = run.static_loft_deg + sleeve.loft_delta_deg
    pitch_deg = run.dynamic_shaft_lead_deg - run.forward_shaft_lean_deg
    if not -90.0 < loft_deg + pitch_deg < 90.0:
        _fail("UNPHYSICAL_LOFT_MISMATCH", "loft plus shaft pitch must be within 90 deg")
    lie_deg = build.lie_deg + sleeve.lie_delta_deg
    loft, pitch, lie = map(math.radians, (loft_deg, pitch_deg, lie_deg))
    closure, droop = math.radians(run.closure_deg), math.radians(run.droop_deg)
    normal = np.array([math.cos(loft), 0.0, math.sin(loft)])
    bore = np.array([0.0, math.cos(lie), math.sin(lie)])
    x, y, z = (
        normal * math.cos(closure)
        + np.cross(bore, normal) * math.sin(closure)
        + bore * (bore @ normal) * (1.0 - math.cos(closure))
    )
    z = y * math.sin(droop) + z * math.cos(droop)
    up = z * math.cos(pitch) + x * math.sin(pitch)
    return math.degrees(math.asin(max(-1.0, min(1.0, float(up)))))


def _loft_residual(run: TwinRunKinematics, tol: float) -> float:
    residual = run.delivered_loft_deg - expected_loft_deg(run)
    if abs(residual) > tol:
        _fail("UNPHYSICAL_LOFT_MISMATCH", "delivered loft residual exceeds tolerance")
    return residual


_SHARED_FIELDS = (
    ("grip_history_sha256", "GRIP_HISTORY_MISMATCH"),
    ("club_build", "CLUB_BUILD_MISMATCH"),
    ("ball_setup", "BALL_SETUP_MISMATCH"),
)


def _check_identity(flex: TwinRunKinematics, rigid: TwinRunKinematics) -> None:
    _require(TwinRunKinematics, flex, "flex_run")
    _require(TwinRunKinematics, rigid, "rigid_run")
    if flex.is_rigid_twin or not rigid.is_rigid_twin:
        _fail("INVALID_TWIN_ROLE", "flex_run must be flexible and rigid_run rigid")
    for name, code in _SHARED_FIELDS:
        if getattr(flex, name) != getattr(rigid, name):
            _fail(code, f"flex and rigid {name} differ")
    if flex.loft_override_applied or rigid.loft_override_applied:
        _fail("LOFT_OVERRIDE_FORBIDDEN", "loft override is forbidden on both runs")


def _check_kinematics(flex: TwinRunKinematics, rigid: TwinRunKinematics) -> None:
    speed_gap = rigid.clubhead_speed_mps - rigid.rigid_component_speed_mps
    elastic = (rigid.tip_deflection_velocity_mps, rigid.dynamic_shaft_lead_deg)
    if any((*elastic, rigid.droop_deg, speed_gap)):
        _fail("INVALID_RIGID_TWIN", "rigid baseline contains shaft motion")
    for name, tol in _RIGID_MOTION_TOL.items():
        if abs(getattr(flex, name) - getattr(rigid, name)) > tol:
            _fail("TIMEBASE_OR_RIGID_MISMATCH", f"flex and rigid {name} differ")
    base = flex.rigid_component_speed_mps
    tip = abs(flex.tip_deflection_velocity_mps)
    low, high = abs(base - tip) - SPEED_TOL_MPS, base + tip + SPEED_TOL_MPS
    if not low <= flex.clubhead_speed_mps <= high:
        _fail("SPEED_BOUND_VIOLATION", "head speed is not a rigid plus tip vector sum")


def compare_flex_to_rigid_twin(
    flex_run: TwinRunKinematics,
    rigid_run: TwinRunKinematics,
    *,
    loft_tol_deg: float = DEFAULT_LOFT_TOL_DEG,
) -> RigidTwinComparisonResult:
    """Compare a flex run to its matched rigid twin at the same instant.

    Preconditions: flexible and rigid roles; identical grip hash, club build and
    ball setup; no loft override; a rigid run free of elastic motion; equal impact
    time, rigid speed and shaft lean; ``| |rigid| - |tip| | <= head <= |rigid| +
    |tip|``; and ``0 < loft_tol_deg <= MAX_LOFT_TOL_DEG``.
    Postconditions: both delivered lofts match ``expected_loft_deg``, and the speed
    delta is flex minus rigid. Raises ``RigidTwinComparisonError`` otherwise.
    """
    _check_identity(flex_run, rigid_run)
    if (
        not isinstance(loft_tol_deg, float)
        or not 0.0 < loft_tol_deg <= MAX_LOFT_TOL_DEG
    ):
        _fail("INVALID_TOLERANCE", f"loft_tol_deg must be in (0, {MAX_LOFT_TOL_DEG}]")
    _check_kinematics(flex_run, rigid_run)
    _loft_residual(rigid_run, loft_tol_deg)
    residual = _loft_residual(flex_run, loft_tol_deg)
    delta = flex_run.clubhead_speed_mps - rigid_run.clubhead_speed_mps
    return RigidTwinComparisonResult(
        grip_history_sha256=flex_run.grip_history_sha256,
        recoil_velocity_contribution_mps=flex_run.tip_deflection_velocity_mps,
        rigid_twin_speed_delta_mps=delta,
        delivered_loft_deg=flex_run.delivered_loft_deg,
        expected_physical_loft_deg=expected_loft_deg(flex_run),
        loft_residual_deg=residual,
        physical_loft_verified=True,
    )
