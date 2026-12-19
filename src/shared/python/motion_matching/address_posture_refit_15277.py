"""Settings-driven address posture refit projector (#15277, refs #15150).

Pure, engine-free, every number from :func:`parse_address_refit_settings`;
SI (m, rad), ``z_up_rh``, ``np.float64``. ``spine_q`` is ``[lumbar,
thoracic]``; ``flexion_sign`` maps each to flexion-positive space. Spine:
``dtheta = clip(w/(w+damping) * (target - theta), +/-step_cap)`` until within
``tol_rad`` (``w == 0`` leaves it unchanged). Grip: ``dq_arm = -J_arm^T
(J_arm J_arm^T + arm_damping I)^-1 (e0 + J_spine dq)``, each hand residual
<= ``hand_closure_max_err_m``. Feet: returned as copies, checked finite,
SO(3) and on the reference stance. Linearised kinematics only: callers re-run forward
kinematics to confirm closure; nothing here qualifies dynamics.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.contracts import ensure

Array = NDArray[np.float64]

FRAME_ID, UNITS = "z_up_rh", "SI"
SEGMENTS = ("lumbar", "thoracic")
FEET = ("lead", "trail")
_HAND_ROWS = {"lead": slice(0, 3), "trail": slice(3, 6)}


class AddressRefitSettingsError(ValueError):
    """The refit settings are missing, malformed or inconsistent."""


class AddressRefitConstraintError(ValueError):
    """The refit cannot meet a posture, grip or stance constraint."""


@dataclass(frozen=True)
class SegmentSettings:
    """Target, neutral band, ROM (rad, flexion positive) and weight of a segment."""

    target_rad: float
    neutral_min_rad: float
    neutral_max_rad: float
    rom_min_rad: float
    rom_max_rad: float
    weight: float
    flexion_sign: float

    def in_band(self, q: float) -> bool:
        """Whether model coordinate ``q`` lies in the neutral band."""
        return self.neutral_min_rad <= self.flexion_sign * q <= self.neutral_max_rad


@dataclass(frozen=True)
class SolverSettings:
    """Damping, step cap, tolerance and iteration limit of the projection."""

    damping: float
    step_cap_rad: float
    tol_rad: float
    max_iterations: int
    arm_damping: float


@dataclass(frozen=True)
class RigSettings:
    """Grip and stance tolerances (m, rad) and the SO(3) frame tolerance."""

    hand_closure_max_err_m: float
    foot_pos_max_drift_m: float
    foot_rot_max_drift_rad: float
    so3_tol: float


@dataclass(frozen=True)
class AddressRefitSettings:
    """All settings of one refit, parsed from a mapping."""

    segments: Mapping[str, SegmentSettings]
    solver: SolverSettings
    rig: RigSettings


@dataclass(frozen=True)
class FootPose:
    """A foot's world position (m) and rotation matrix in ``z_up_rh``."""

    position_m: Array
    rotation: Array


@dataclass(frozen=True)
class AddressRefitState:
    """The address pose to refit and its linearised grip kinematics."""

    spine_q: Array
    arm_q: Array
    hand_error_m: Array
    spine_jacobian: Array
    arm_jacobian: Array
    feet: Mapping[str, FootPose]
    feet_reference: Mapping[str, FootPose]


@dataclass(frozen=True)
class AddressRefitResult:
    """The refitted coordinates and what they hold."""

    spine_q: Array
    spine_delta: Array
    arm_q: Array
    hand_error_after_m: dict[str, float]
    in_band: dict[str, bool]
    iterations: int
    feet: dict[str, FootPose]


def _section(payload: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise AddressRefitSettingsError(f"settings need a mapping at {key!r}")
    return value


def _number(section: Mapping[str, Any], key: str, *, positive: bool = False) -> float:
    raw = section.get(key)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise AddressRefitSettingsError(f"{key} must be a number, got {raw!r}")
    if not math.isfinite(raw) or (positive and raw <= 0.0):
        raise AddressRefitSettingsError(f"{key} is out of range: {raw!r}")
    return float(raw)


def _parse_segment(name: str, section: Mapping[str, Any]) -> SegmentSettings:
    keys = ("target_rad", "neutral_min_rad", "neutral_max_rad")
    target, lo, hi = (_number(section, k) for k in keys)
    rom_lo, rom_hi = _number(section, "rom_min_rad"), _number(section, "rom_max_rad")
    if not rom_lo < lo <= target <= hi < rom_hi:
        raise AddressRefitSettingsError(
            f"{name}: need rom_min < neutral_min <= target <= neutral_max < rom_max"
        )
    weight, sign = _number(section, "weight"), _number(section, "flexion_sign")
    if weight < 0.0 or sign not in (1.0, -1.0):
        raise AddressRefitSettingsError(f"{name}: weight >= 0 and sign +/-1")
    return SegmentSettings(target, lo, hi, rom_lo, rom_hi, weight, sign)


def _positive(cls: type[Any], section: Mapping[str, Any]) -> dict[str, float]:
    return {f.name: _number(section, f.name, positive=True) for f in fields(cls)}


def _parse_solver(section: Mapping[str, Any]) -> SolverSettings:
    values: dict[str, Any] = _positive(SolverSettings, section)
    if values["max_iterations"] != int(values["max_iterations"]):
        raise AddressRefitSettingsError("max_iterations must be an integer")
    return SolverSettings(**{**values, "max_iterations": int(values["max_iterations"])})


def parse_address_refit_settings(payload: Mapping[str, Any]) -> AddressRefitSettings:
    """Parse and validate refit settings from ``payload``.

    Requires ``z_up_rh``/``SI``, per segment
    ``rom_min < neutral_min <= target <= neutral_max < rom_max``, weight >= 0,
    flexion_sign +/-1, and positive solver/rig values; otherwise raises
    :class:`AddressRefitSettingsError`.
    """
    if not isinstance(payload, Mapping):
        raise AddressRefitSettingsError("settings must be a mapping")
    if payload.get("frame_id") != FRAME_ID or payload.get("units") != UNITS:
        raise AddressRefitSettingsError(f"settings must be {FRAME_ID} in {UNITS}")
    segments, rig = _section(payload, "segments"), _section(payload, "rig")
    return AddressRefitSettings(
        segments={n: _parse_segment(n, _section(segments, n)) for n in SEGMENTS},
        solver=_parse_solver(_section(payload, "solver")),
        rig=RigSettings(**_positive(RigSettings, rig)),
    )


def _check_shapes(state: AddressRefitState) -> None:
    n_arm = int(np.size(state.arm_q))
    expected = {
        "spine_q": (state.spine_q, (2,)),
        "arm_q": (state.arm_q, (n_arm,)),
        "hand_error_m": (state.hand_error_m, (6,)),
        "spine_jacobian": (state.spine_jacobian, (6, 2)),
        "arm_jacobian": (state.arm_jacobian, (6, n_arm)),
    }
    for name, (value, shape) in expected.items():
        if np.shape(value) != shape or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite with shape {shape}")


def _project_spine(spine_q: Array, settings: AddressRefitSettings) -> tuple[Array, int]:
    """Damped weighted projection of the spine toward its targets."""
    segs = [settings.segments[n] for n in SEGMENTS]
    signs = np.array([s.flexion_sign for s in segs])
    theta = signs * spine_q
    for value, seg, name in zip(theta, segs, SEGMENTS, strict=True):
        if not seg.rom_min_rad <= value <= seg.rom_max_rad:
            raise AddressRefitConstraintError(f"{name} starts outside its ROM")
    targets = np.array([s.target_rad for s in segs])
    weights = np.array([s.weight for s in segs])
    gain, driven = weights / (weights + settings.solver.damping), weights > 0.0
    cap = settings.solver.step_cap_rad
    for iteration in range(settings.solver.max_iterations + 1):
        if np.all(np.abs(targets - theta)[driven] <= settings.solver.tol_rad):
            out = signs * theta
            out[~driven] = spine_q[~driven]  # exactly unchanged, no round-off
            return out, iteration
        theta = theta + np.clip(gain * (targets - theta), -cap, cap)
    raise AddressRefitConstraintError("spine projection did not converge")


def _compensate_arms(
    state: AddressRefitState, spine_delta: Array, arm_damping: float
) -> tuple[Array, Array]:
    """Damped minimum-norm arm step and the predicted hand residual after it."""
    j_arm = np.asarray(state.arm_jacobian, dtype=np.float64)
    error = state.hand_error_m + state.spine_jacobian @ spine_delta
    gram = j_arm @ j_arm.T + arm_damping * np.eye(6)
    dq_arm = -j_arm.T @ np.linalg.solve(gram, error)
    return dq_arm, error + j_arm @ dq_arm


def _check_foot(side: str, foot: FootPose, ref: FootPose, rig: RigSettings) -> None:
    for pose in (foot, ref):
        rot = np.asarray(pose.rotation, dtype=np.float64)
        if rot.shape != (3, 3) or np.shape(pose.position_m) != (3,):
            raise AddressRefitConstraintError(f"{side} foot needs (3,) and 3x3")
        if not (np.all(np.isfinite(rot)) and np.all(np.isfinite(pose.position_m))):
            raise AddressRefitConstraintError(f"{side} foot pose must be finite")
        ortho = np.linalg.norm(rot.T @ rot - np.eye(3))
        if ortho > rig.so3_tol or np.linalg.det(rot) <= 0.0:
            raise AddressRefitConstraintError(f"{side} foot frame is not SO(3)")
    drift = np.linalg.norm(np.subtract(foot.position_m, ref.position_m))
    cos_turn = (np.trace(np.asarray(ref.rotation).T @ foot.rotation) - 1.0) / 2.0
    turn = float(np.arccos(np.clip(cos_turn, -1.0, 1.0)))
    if drift > rig.foot_pos_max_drift_m or turn > rig.foot_rot_max_drift_rad:
        raise AddressRefitConstraintError(f"{side} foot is off its stance")


def _copy_feet(state: AddressRefitState, rig: RigSettings) -> dict[str, FootPose]:
    feet: dict[str, FootPose] = {}
    for side in FEET:
        if side not in state.feet or side not in state.feet_reference:
            raise AddressRefitConstraintError(f"{side} foot is missing")
        foot = state.feet[side]
        _check_foot(side, foot, state.feet_reference[side], rig)
        feet[side] = FootPose(np.array(foot.position_m), np.array(foot.rotation))
    return feet


def project_address_posture_refit(
    state: AddressRefitState, settings: AddressRefitSettings
) -> AddressRefitResult:
    """Refit the spine toward the settings' address posture, holding grip and feet.

    Raises ``ValueError`` on bad shapes and :class:`AddressRefitConstraintError`
    when the spine starts outside its ROM, a foot is off its stance, not SO(3)
    or non-finite, the projection does not converge, or a hand cannot close.
    Ensures driven segments within ``tol_rad`` of target, zero-weight segments and the
    feet unchanged, and each hand residual <= ``hand_closure_max_err_m``.
    """
    _check_shapes(state)
    feet = _copy_feet(state, settings.rig)
    spine_in = np.asarray(state.spine_q, dtype=np.float64)
    spine_out, iterations = _project_spine(spine_in, settings)
    spine_delta = spine_out - spine_in
    arm_damping = settings.solver.arm_damping
    dq_arm, residual = _compensate_arms(state, spine_delta, arm_damping)
    hand_after = {s: float(np.linalg.norm(residual[r])) for s, r in _HAND_ROWS.items()}
    if max(hand_after.values()) > settings.rig.hand_closure_max_err_m:
        raise AddressRefitConstraintError(f"grip cannot close: {hand_after}")
    moved = [s for s in FEET if np.any(feet[s].position_m != state.feet[s].position_m)]
    ensure(not moved, "the refit must not move the feet", moved)
    return AddressRefitResult(
        spine_q=spine_out,
        spine_delta=spine_delta,
        arm_q=np.asarray(state.arm_q, dtype=np.float64) + dq_arm,
        hand_error_after_m=hand_after,
        in_band={
            n: settings.segments[n].in_band(float(v))
            for n, v in zip(SEGMENTS, spine_out, strict=True)
        },
        iterations=iterations,
        feet=feet,
    )
