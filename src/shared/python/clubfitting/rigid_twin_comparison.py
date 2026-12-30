"""Matched rigid-twin comparison and physical delivered-loft verification."""

from __future__ import annotations

import hmac
import logging
import math
from dataclasses import dataclass
from typing import Any, NoReturn

_LOGGER = logging.getLogger(__name__)
_HEX = frozenset("0123456789abcdef")

__all__ = [
    "BallSetupSpec",
    "ClubBuildSpec",
    "RigidTwinComparisonError",
    "RigidTwinComparisonResult",
    "TwinRunKinematics",
    "compare_flex_to_rigid_twin",
    "validate_payload_graph",
]


class RigidTwinComparisonError(ValueError):
    """Fail-closed comparison error carrying a stable ``code``."""

    def __init__(self, message: str, *, code: str) -> None:
        if type(code) is not str or not code:
            raise ValueError("RigidTwinComparisonError requires a non-empty code")
        super().__init__(message)
        self.code = code


def _fail(code: str, message: str) -> NoReturn:
    raise RigidTwinComparisonError(message, code=code)


def _z(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _f(value: object, name: str) -> float:
    if isinstance(value, bool):
        _fail("INVALID_TYPE", f"{name} must be a finite non-bool float")
    if type(value) is int:
        try:
            number = float(value)
        except OverflowError:
            _fail("NON_FINITE_VALUE", f"{name} overflowed finite float range")
    elif type(value) is float:
        number = value
    else:
        _fail("INVALID_TYPE", f"{name} must be a finite non-bool float")
    if not math.isfinite(number):
        _fail("NON_FINITE_VALUE", f"{name} must be finite")
    return _z(number)


def _s(value: object, name: str) -> str:
    if isinstance(value, bool) or type(value) is not str or not value:
        _fail("INVALID_TYPE", f"{name} must be a non-empty str")
    return value


def _b(value: object, name: str) -> bool:
    if type(value) is not bool:
        _fail("INVALID_TYPE", f"{name} must be a bool")
    return value


def _sha(value: object, name: str) -> str:
    text = _s(value, name)
    if len(text) != 64 or any(ch not in _HEX for ch in text):
        _fail("GRIP_HISTORY_MISMATCH", f"{name} must be 64 lowercase hex chars")
    return text


def _rng(value: float, lo: float, hi: float, name: str) -> float:
    if value < lo or value > hi:
        _fail("INVALID_TYPE", f"{name} must be in [{lo}, {hi}]")
    return value


@dataclass(frozen=True, slots=True)
class ClubBuildSpec:
    """Club build identity for matching a flex run to its rigid twin."""

    club_id: str
    static_loft_deg: float
    shaft_length_m: float
    head_mass_kg: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "club_id", _s(self.club_id, "club_id"))
        object.__setattr__(
            self,
            "static_loft_deg",
            _rng(
                _f(self.static_loft_deg, "static_loft_deg"),
                -10.0,
                80.0,
                "static_loft_deg",
            ),
        )
        object.__setattr__(
            self,
            "shaft_length_m",
            _rng(_f(self.shaft_length_m, "shaft_length_m"), 0.5, 1.5, "shaft_length_m"),
        )
        object.__setattr__(
            self,
            "head_mass_kg",
            _rng(_f(self.head_mass_kg, "head_mass_kg"), 0.05, 0.60, "head_mass_kg"),
        )


@dataclass(frozen=True, slots=True)
class BallSetupSpec:
    """Ball setup identity for matching a flex run to its rigid twin."""

    ball_model: str
    mass_kg: float
    radius_m: float
    cor: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "ball_model", _s(self.ball_model, "ball_model"))
        mass = _f(self.mass_kg, "mass_kg")
        radius = _f(self.radius_m, "radius_m")
        cor = _f(self.cor, "cor")
        if mass <= 0.0 or radius <= 0.0 or cor <= 0.0 or cor > 1.0:
            _fail("INVALID_TYPE", "ball mass/radius must be > 0 and 0 < cor <= 1")
        object.__setattr__(self, "mass_kg", mass)
        object.__setattr__(self, "radius_m", radius)
        object.__setattr__(self, "cor", cor)


@dataclass(frozen=True, slots=True)
class TwinRunKinematics:
    """Impact kinematics for one flex or rigid-twin run.

    Numeric fields are stored as given so fail-closed checks can run at the
    comparison boundary (including ``python -O``). ``compare_flex_to_rigid_twin``
    re-validates every field before computing deltas.
    """

    run_id: str
    is_rigid_twin: bool
    grip_history_sha256: str
    club_build: ClubBuildSpec
    ball_setup: BallSetupSpec
    clubhead_speed_mps: float
    rigid_component_speed_mps: float
    tip_deflection_velocity_mps: float
    static_loft_deg: float
    dynamic_shaft_lead_deg: float
    delivered_loft_deg: float
    loft_override_applied: bool = False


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


def _check_run(run: TwinRunKinematics, name: str) -> None:
    if type(run) is not TwinRunKinematics:
        _fail("INVALID_TYPE", f"{name} must be TwinRunKinematics")
    _s(run.run_id, "run_id")
    _b(run.is_rigid_twin, "is_rigid_twin")
    _b(run.loft_override_applied, "loft_override_applied")
    _sha(run.grip_history_sha256, "grip_history_sha256")
    if type(run.club_build) is not ClubBuildSpec:
        _fail("INVALID_TYPE", "club_build must be a ClubBuildSpec")
    if type(run.ball_setup) is not BallSetupSpec:
        _fail("INVALID_TYPE", "ball_setup must be a BallSetupSpec")
    head = _f(run.clubhead_speed_mps, "clubhead_speed_mps")
    rigid_speed = _f(run.rigid_component_speed_mps, "rigid_component_speed_mps")
    if head < 0.0 or rigid_speed < 0.0:
        _fail("INVALID_TYPE", "clubhead and rigid-component speeds must be >= 0")
    _f(run.tip_deflection_velocity_mps, "tip_deflection_velocity_mps")
    loft = _f(run.static_loft_deg, "static_loft_deg")
    _f(run.dynamic_shaft_lead_deg, "dynamic_shaft_lead_deg")
    _f(run.delivered_loft_deg, "delivered_loft_deg")
    if loft != run.club_build.static_loft_deg:
        _fail(
            "CLUB_BUILD_MISMATCH",
            "static_loft_deg must equal club_build.static_loft_deg",
        )


def _delta(left: float, right: float, name: str) -> float:
    value = left - right
    if not math.isfinite(value):
        _fail("NON_FINITE_VALUE", f"{name} overflowed finite float range")
    return _z(value)


def _verified_loft(run: TwinRunKinematics, tol: float) -> tuple[float, float]:
    expected = _z(
        _f(run.static_loft_deg, "static_loft_deg")
        + _f(run.dynamic_shaft_lead_deg, "dynamic_shaft_lead_deg")
    )
    if not math.isfinite(expected):
        _fail("NON_FINITE_VALUE", "expected_physical_loft_deg overflowed")
    residual = _delta(
        _f(run.delivered_loft_deg, "delivered_loft_deg"),
        expected,
        "loft_residual_deg",
    )
    if abs(residual) > tol:
        _fail("UNPHYSICAL_LOFT_MISMATCH", "delivered loft residual exceeds tolerance")
    return expected, residual


def compare_flex_to_rigid_twin(
    flex_run: TwinRunKinematics,
    rigid_run: TwinRunKinematics,
    *,
    loft_tol_deg: float = 0.05,
) -> RigidTwinComparisonResult:
    """Compare a flex run to its matched rigid twin.

    Preconditions: flexible vs rigid roles, identical grip hash, club build
    and ball setup, finite ``loft_tol_deg > 0``, and no loft override.
    The rigid baseline requires zero tip velocity (m/s), zero shaft lead
    (degrees) and identical rigid-component and clubhead speeds (m/s).
    Both runs require |delivered - (static + lead)| <= loft_tol_deg.
    This checks supplied impact data only, without inferring ball flight.
    Postconditions: verified physical loft within tolerance, recoil equals
    flex tip-deflection velocity, speed delta is flex minus rigid clubhead
    speed, and inputs are not mutated.
    """
    _check_run(flex_run, "flex_run")
    _check_run(rigid_run, "rigid_run")
    if flex_run.is_rigid_twin is not False or rigid_run.is_rigid_twin is not True:
        _fail("INVALID_TWIN_ROLE", "flex_run must be flexible and rigid_run rigid")
    if not hmac.compare_digest(
        flex_run.grip_history_sha256, rigid_run.grip_history_sha256
    ):
        _fail("GRIP_HISTORY_MISMATCH", "flex and rigid grip-history hashes differ")
    if flex_run.club_build != rigid_run.club_build:
        _fail("CLUB_BUILD_MISMATCH", "flex and rigid club builds differ")
    if flex_run.ball_setup != rigid_run.ball_setup:
        _fail("BALL_SETUP_MISMATCH", "flex and rigid ball setups differ")
    if isinstance(loft_tol_deg, bool):
        _fail("INVALID_TOLERANCE", "loft_tol_deg must be a finite float > 0.0")
    try:
        tol = _f(loft_tol_deg, "loft_tol_deg")
    except RigidTwinComparisonError as exc:
        raise RigidTwinComparisonError(str(exc), code="INVALID_TOLERANCE") from exc
    if tol <= 0.0:
        _fail("INVALID_TOLERANCE", "loft_tol_deg must be a finite float > 0.0")
    if flex_run.loft_override_applied or rigid_run.loft_override_applied:
        _fail("LOFT_OVERRIDE_FORBIDDEN", "loft override is forbidden on both runs")
    if (
        rigid_run.tip_deflection_velocity_mps != 0.0
        or rigid_run.dynamic_shaft_lead_deg != 0.0
        or rigid_run.clubhead_speed_mps != rigid_run.rigid_component_speed_mps
    ):
        _fail(
            "INVALID_RIGID_TWIN",
            "rigid baseline contains shaft motion or inconsistent speed",
        )
    _verified_loft(rigid_run, tol)
    expected, residual = _verified_loft(flex_run, tol)
    result = RigidTwinComparisonResult(
        grip_history_sha256=flex_run.grip_history_sha256,
        recoil_velocity_contribution_mps=_z(
            _f(flex_run.tip_deflection_velocity_mps, "tip_deflection_velocity_mps")
        ),
        rigid_twin_speed_delta_mps=_delta(
            _f(flex_run.clubhead_speed_mps, "clubhead_speed_mps"),
            _f(rigid_run.clubhead_speed_mps, "clubhead_speed_mps"),
            "rigid_twin_speed_delta_mps",
        ),
        delivered_loft_deg=_z(_f(flex_run.delivered_loft_deg, "delivered_loft_deg")),
        expected_physical_loft_deg=expected,
        loft_residual_deg=residual,
        physical_loft_verified=True,
    )
    _LOGGER.debug("rigid-twin comparison verified for %s", flex_run.run_id)
    return result


def validate_payload_graph(payload: Any, *, max_depth: int = 16) -> None:
    """Reject cyclic or deeper-than-``max_depth`` dict/list/tuple graphs."""
    if type(max_depth) is bool or type(max_depth) is not int or max_depth < 1:
        _fail("INVALID_TYPE", "max_depth must be a non-bool int >= 1")
    stack: list[tuple[Any, int, bool]] = [(payload, 1, False)]
    active: set[int] = set()
    while stack:
        node, depth, leaving = stack.pop()
        if leaving:
            active.discard(id(node))
            continue
        if type(node) not in (dict, list, tuple):
            continue
        node_id = id(node)
        if node_id in active:
            _fail("CYCLIC_PAYLOAD", "payload graph contains a cycle")
        if depth > max_depth:
            _fail("MAX_DEPTH_EXCEEDED", "payload graph exceeds max_depth")
        active.add(node_id)
        stack.append((node, depth, True))
        children = (*node.keys(), *node.values()) if type(node) is dict else node
        for child in children:
            stack.append((child, depth + 1, False))
