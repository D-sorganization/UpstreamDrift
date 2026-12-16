"""B2/B4 driver-impact, tee-height and second-hand grip-weld QC gate (#16153).

Pure-NumPy fail-closed checks for two documented #16153 blockers:

* **B2** - the driver must strike the ball on the face (heel/toe and sole/crown
  offsets inside the face envelope; the documented -34 mm toe / -106 mm high
  miss fails) and the ball must leave as a physical body: non-zero normal
  impulse and launch velocity, ``physical_flight`` visibility, visible in every
  frame and no per-step displacement faster than ``max_ball_speed_mps``
  (no teleport).
* **B4** - the teed ball sits on a legal tee (``0 < tee <= 101.6 mm``, ball
  centre seated one radius above the tee top) and the second hand stays welded
  to its grip (separation <= 5 mm in every frame).

Inputs are SI, float64 and in the canonical ``z_up_rh`` frame. Every guard is
an explicit ``if/raise`` (no ``assert``) so behaviour is identical under
``python -O``. The report never lifts Owner Decision 3A: ``qualification_status``
is always ``unqualified_appearance_only``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.ball import BALL_RADIUS_M, MAX_TEE_HEIGHT_M

CANONICAL_FRAME_ID: Final[str] = "z_up_rh"
DEFAULT_MAX_HEEL_TOE_M: Final[float] = 0.025
DEFAULT_MAX_SOLE_CROWN_M: Final[float] = 0.020
DEFAULT_MAX_GRIP_SEP_M: Final[float] = 0.005
DEFAULT_MAX_BALL_SPEED_MPS: Final[float] = 110.0
TELEPORT_STEP_EPS_M: Final[float] = 1e-6
TEE_SEAT_TOL_M: Final[float] = 1e-6
PHYSICAL_VISIBILITY_MODE: Final[str] = "physical_flight"

_CANONICAL_CEILINGS: Final[dict[str, float]] = {
    "max_heel_toe_offset_m": DEFAULT_MAX_HEEL_TOE_M,
    "max_sole_crown_offset_m": DEFAULT_MAX_SOLE_CROWN_M,
    "max_ball_speed_mps": DEFAULT_MAX_BALL_SPEED_MPS,
    "max_tee_height_m": MAX_TEE_HEIGHT_M,
    "max_grip_separation_m": DEFAULT_MAX_GRIP_SEP_M,
}


class DriverImpactGateError(ValueError):
    """Base error for the B2/B4 driver-impact gate."""


class DriverImpactGateInputError(DriverImpactGateError):
    """An input violates a precondition (type, finiteness, shape or frame)."""


def _require_finite_scalar(raw: object, name: str) -> float:
    """Return ``raw`` as a finite float; reject bools, non-numerics, NaN, Inf."""
    if isinstance(raw, (bool, np.bool_)):
        raise DriverImpactGateInputError(f"{name} must be numeric, not bool")
    if not isinstance(raw, (int, float, np.integer, np.floating)):
        raise DriverImpactGateInputError(f"{name} must be a real scalar")
    value = float(raw)
    if not math.isfinite(value):
        raise DriverImpactGateInputError(f"{name} must be finite, got {value}")
    return value + 0.0  # normalise -0.0


def _require_float64_array(
    raw: object, name: str, ndim: int, last_dim: int | None = None
) -> NDArray[np.float64]:
    """Return a finite float64 copy of ``raw`` with the given rank/last axis."""
    probe = np.asarray(raw)
    if probe.dtype == np.bool_ or probe.dtype == object:
        raise DriverImpactGateInputError(f"{name} dtype {probe.dtype} not allowed")
    if probe.ndim != ndim:
        raise DriverImpactGateInputError(f"{name} must be {ndim}-D, got {probe.ndim}")
    if last_dim is not None and probe.shape[-1] != last_dim:
        raise DriverImpactGateInputError(f"{name} last axis must be {last_dim}")
    try:
        arr = np.array(probe, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise DriverImpactGateInputError(f"{name} is not numeric") from exc
    if not np.all(np.isfinite(arr)):
        raise DriverImpactGateInputError(f"{name} contains NaN or Inf")
    return arr


def _require_frame(frame_id: str) -> None:
    if frame_id != CANONICAL_FRAME_ID:
        raise DriverImpactGateInputError(
            f"frame_id must be {CANONICAL_FRAME_ID!r}, got {frame_id!r}"
        )


@dataclass(frozen=True, slots=True)
class DriverImpactAndTeeConfig:
    """Gate tolerances; each may tighten but never widen its canonical ceiling."""

    max_heel_toe_offset_m: float = DEFAULT_MAX_HEEL_TOE_M
    max_sole_crown_offset_m: float = DEFAULT_MAX_SOLE_CROWN_M
    max_ball_speed_mps: float = DEFAULT_MAX_BALL_SPEED_MPS
    max_tee_height_m: float = MAX_TEE_HEIGHT_M
    max_grip_separation_m: float = DEFAULT_MAX_GRIP_SEP_M

    def __post_init__(self) -> None:
        for field in fields(self):
            value = _require_finite_scalar(getattr(self, field.name), field.name)
            if value <= 0.0:
                raise DriverImpactGateInputError(f"{field.name} must be > 0")
            if value > _CANONICAL_CEILINGS[field.name]:
                raise DriverImpactGateInputError(
                    f"{field.name}={value} widens canonical limit "
                    f"{_CANONICAL_CEILINGS[field.name]}"
                )


@dataclass(frozen=True, slots=True)
class DriverImpactContactVerdict:
    """B2 verdict. ``passed`` is True iff ``failure_reasons`` is empty."""

    passed: bool
    dy_heel_toe_m: float
    dz_sole_crown_m: float
    post_impact_speed_mps: float
    max_teleport_excess_m: float
    hidden_frame_count: int
    failure_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TeeHeightVerdict:
    """B4 tee verdict. ``excess_m`` is the height above the ceiling (>= 0)."""

    passed: bool
    tee_height_m: float
    excess_m: float
    seat_error_m: float
    failure_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GripWeldVerdict:
    """B4 grip-weld verdict; ``first_detachment_frame`` is None when welded."""

    passed: bool
    max_separation_m: float
    first_detachment_frame: int | None
    failure_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DriverImpactAndTeeReport:
    """Combined B2/B4 report; never lifts the Owner Decision 3A hold."""

    passed: bool
    impact_verdict: DriverImpactContactVerdict
    tee_verdict: TeeHeightVerdict
    grip_verdict: GripWeldVerdict
    failure_reasons: tuple[str, ...]
    owner_3a_hold_active: Literal[True] = True
    qualification_status: Literal["unqualified_appearance_only"] = (
        "unqualified_appearance_only"
    )


def _ball_track(
    timestamps_s: object, ball_pos_m: object, ball_visible: object
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Validate the post-impact ball track (PRE-02) and return float64 copies."""
    t = _require_float64_array(timestamps_s, "timestamps_s", ndim=1)
    if t.shape[0] < 2 or not np.all(np.diff(t) > 0.0):
        raise DriverImpactGateInputError(
            "timestamps_s needs >= 2 strictly increasing samples"
        )
    p = _require_float64_array(ball_pos_m, "ball_pos_m", ndim=2, last_dim=3)
    if p.shape[0] != t.shape[0]:
        raise DriverImpactGateInputError("ball_pos_m must have shape (T, 3)")
    visible = np.asarray(ball_visible)
    if visible.dtype != np.bool_ or visible.shape != t.shape:
        raise DriverImpactGateInputError("ball_visible must be bool with shape (T,)")
    return t, p, visible.copy()


def evaluate_driver_impact_contact(
    *,
    dy_heel_toe_m: object,
    dz_sole_crown_m: object,
    ball_visibility_mode: str,
    normal_impulse_ns: object,
    ball_vel_after_mps: object,
    timestamps_s: object,
    ball_pos_m: object,
    ball_visible: object,
    frame_id: str = CANONICAL_FRAME_ID,
    config: DriverImpactAndTeeConfig | None = None,
) -> DriverImpactContactVerdict:
    """B2: on-face strike plus a visible, physically continuous ball launch.

    Raises:
        DriverImpactGateInputError: on any precondition violation.
    """
    cfg = config or DriverImpactAndTeeConfig()
    _require_frame(frame_id)
    dy = _require_finite_scalar(dy_heel_toe_m, "dy_heel_toe_m")
    dz = _require_finite_scalar(dz_sole_crown_m, "dz_sole_crown_m")
    impulse = _require_finite_scalar(normal_impulse_ns, "normal_impulse_ns")
    vel = _require_float64_array(ball_vel_after_mps, "ball_vel_after_mps", 1, 3)
    t, p, visible = _ball_track(timestamps_s, ball_pos_m, ball_visible)

    speed = float(np.linalg.norm(vel))
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    excess = steps - cfg.max_ball_speed_mps * np.diff(t)
    max_excess = max(float(np.max(excess)), 0.0)
    hidden = int(np.count_nonzero(~visible))

    reasons: list[str] = []
    if abs(dy) > cfg.max_heel_toe_offset_m or abs(dz) > cfg.max_sole_crown_offset_m:
        reasons.append("B2_OFF_FACE_STRIKE")
    if impulse <= 0.0:
        reasons.append("B2_ZERO_COLLISION_IMPULSE")
    if speed <= 0.0:
        reasons.append("B2_ZERO_POST_IMPACT_VELOCITY")
    if ball_visibility_mode != PHYSICAL_VISIBILITY_MODE:
        reasons.append("B2_NON_PHYSICAL_VISIBILITY_MODE")
    if hidden:
        reasons.append("B2_BALL_HIDDEN_FRAME")
    if max_excess > TELEPORT_STEP_EPS_M:
        reasons.append("B2_BALL_TELEPORT_DISCONTINUITY")
    return DriverImpactContactVerdict(
        passed=not reasons,
        dy_heel_toe_m=dy,
        dz_sole_crown_m=dz,
        post_impact_speed_mps=speed,
        max_teleport_excess_m=max_excess + 0.0,
        hidden_frame_count=hidden,
        failure_reasons=tuple(reasons),
    )


def evaluate_tee_height_precondition(
    *,
    tee_height_m: object,
    ground_z_m: object,
    ball_center_z0_m: object,
    frame_id: str = CANONICAL_FRAME_ID,
    config: DriverImpactAndTeeConfig | None = None,
) -> TeeHeightVerdict:
    """B4: legal positive tee height and a ball seated one radius above it."""
    cfg = config or DriverImpactAndTeeConfig()
    _require_frame(frame_id)
    tee = _require_finite_scalar(tee_height_m, "tee_height_m")
    ground = _require_finite_scalar(ground_z_m, "ground_z_m")
    ball_z = _require_finite_scalar(ball_center_z0_m, "ball_center_z0_m")

    excess = max(tee - cfg.max_tee_height_m, 0.0)
    seat_error = ball_z - (ground + tee + BALL_RADIUS_M) + 0.0
    reasons: list[str] = []
    if tee <= 0.0:
        reasons.append("B4_TEE_HEIGHT_NOT_POSITIVE")
    if excess > 0.0:
        reasons.append("B4_TEE_HEIGHT_EXCEEDS_USGA_LIMIT")
    if abs(seat_error) > TEE_SEAT_TOL_M:
        reasons.append("B4_BALL_TEE_SEAT_MISMATCH")
    return TeeHeightVerdict(
        passed=not reasons,
        tee_height_m=tee,
        excess_m=excess,
        seat_error_m=seat_error,
        failure_reasons=tuple(reasons),
    )


def evaluate_second_hand_grip_weld(
    *,
    p_hand2_m: object,
    p_grip2_m: object,
    frame_id: str = CANONICAL_FRAME_ID,
    config: DriverImpactAndTeeConfig | None = None,
) -> GripWeldVerdict:
    """B4: the second hand stays within ``max_grip_separation_m`` of its grip."""
    cfg = config or DriverImpactAndTeeConfig()
    _require_frame(frame_id)
    hand = _require_float64_array(p_hand2_m, "p_hand2_m", ndim=2, last_dim=3)
    grip = _require_float64_array(p_grip2_m, "p_grip2_m", ndim=2, last_dim=3)
    if hand.shape != grip.shape or hand.shape[0] < 2:
        raise DriverImpactGateInputError(
            "p_hand2_m and p_grip2_m must share shape (T, 3) with T >= 2"
        )
    separation = np.linalg.norm(hand - grip, axis=1)
    detached = np.flatnonzero(separation > cfg.max_grip_separation_m)
    first = int(detached[0]) if detached.size else None
    reasons = ("B4_GRIP_WELD_DETACHMENT",) if first is not None else ()
    return GripWeldVerdict(
        passed=not reasons,
        max_separation_m=float(np.max(separation)) + 0.0,
        first_detachment_frame=first,
        failure_reasons=reasons,
    )


def evaluate_driver_impact_and_tee_gate(
    *,
    impact_verdict: DriverImpactContactVerdict,
    tee_verdict: TeeHeightVerdict,
    grip_verdict: GripWeldVerdict,
) -> DriverImpactAndTeeReport:
    """Aggregate B2 then B4 verdicts in canonical order (deduplicated)."""
    reasons: list[str] = []
    for verdict in (impact_verdict, tee_verdict, grip_verdict):
        reasons.extend(r for r in verdict.failure_reasons if r not in reasons)
    return DriverImpactAndTeeReport(
        passed=not reasons,
        impact_verdict=impact_verdict,
        tee_verdict=tee_verdict,
        grip_verdict=grip_verdict,
        failure_reasons=tuple(reasons),
    )
