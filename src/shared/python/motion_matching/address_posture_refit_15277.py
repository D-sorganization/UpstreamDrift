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

All contract violations raise :class:`AddressRefitSettingsError` (settings) or
:class:`AddressRefitConstraintError` (state/result) -- never a raw
``ValueError``/``TypeError`` -- including under ``python -O``. Inputs are
rejected pre-coercion when bool, object, complex or non-finite. Driven
segments must end inside their neutral band; a zero-weight segment is held
exactly unchanged by design and reported via ``in_band`` rather than driven.
Returned arrays are read-only with ``-0.0`` normalised to ``+0.0``.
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
_SO3_TOL_MAX = 1e-6
_ARM_STEP_CAP_DEFAULT_RAD = 0.5


class AddressRefitSettingsError(ValueError):
    """The refit settings are missing, malformed or inconsistent."""


class AddressRefitConstraintError(ValueError):
    """The refit cannot meet a posture, grip or stance constraint."""


def _scalar(value: Any, name: str, *, positive: bool = False) -> float:
    """Finite real scalar as float; bool/non-numeric rejected pre-coercion."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise AddressRefitSettingsError(f"{name} must be a number, got {value!r}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise AddressRefitSettingsError(f"{name} is out of range: {value!r}") from exc
    if not math.isfinite(out) or (positive and out <= 0.0):
        raise AddressRefitSettingsError(f"{name} is out of range: {value!r}")
    return out


def _contains_bool(value: Any) -> bool:
    """Whether a sequence holds a bool element at any nesting depth."""
    stack: list[Any] = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, (bool, np.bool_)):
            return True
        if isinstance(item, (list, tuple)):
            stack.extend(item)
    return False


def _numeric_array(value: Any, shape: tuple[int, ...], name: str) -> Array:
    """Real finite float64 copy of ``value``; bool/object/complex rejected first."""
    if _contains_bool(value):
        raise AddressRefitConstraintError(f"{name} must be real numeric, got bool")
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise AddressRefitConstraintError(f"{name} must be a numeric array") from exc
    if arr.dtype.kind not in "fiu":
        raise AddressRefitConstraintError(
            f"{name} must be real numeric, got dtype {arr.dtype}"
        )
    if arr.shape != shape:
        raise AddressRefitConstraintError(
            f"{name} must have shape {shape}, got {arr.shape}"
        )
    out = arr.astype(np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise AddressRefitConstraintError(f"{name} must be finite")
    out[out == 0.0] = 0.0
    return out


def _freeze(arr: Array) -> Array:
    """Read-only float64 copy with ``-0.0`` normalised to ``+0.0``."""
    out = np.where(arr == 0.0, 0.0, arr).astype(np.float64, copy=True)
    out.setflags(write=False)
    return out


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

    def __post_init__(self) -> None:
        for name in (
            "target_rad",
            "neutral_min_rad",
            "neutral_max_rad",
            "rom_min_rad",
            "rom_max_rad",
            "weight",
            "flexion_sign",
        ):
            object.__setattr__(self, name, _scalar(getattr(self, name), name))
        if not (
            self.rom_min_rad
            < self.neutral_min_rad
            <= self.target_rad
            <= self.neutral_max_rad
            < self.rom_max_rad
        ):
            raise AddressRefitSettingsError(
                "need rom_min < neutral_min <= target <= neutral_max < rom_max"
            )
        if self.weight < 0.0 or self.flexion_sign not in (1.0, -1.0):
            raise AddressRefitSettingsError("weight >= 0 and flexion_sign +/-1")

    def in_band(self, q: float) -> bool:
        """Whether model coordinate ``q`` lies in the neutral band."""
        value = _scalar(q, "q") * self.flexion_sign
        return self.neutral_min_rad <= value <= self.neutral_max_rad


@dataclass(frozen=True)
class SolverSettings:
    """Damping, step cap, tolerance and iteration limit of the projection."""

    damping: float
    step_cap_rad: float
    tol_rad: float
    max_iterations: int
    arm_damping: float
    # Bound on the single linearised arm step (rad); payloads may override.
    arm_step_cap_rad: float = _ARM_STEP_CAP_DEFAULT_RAD

    def __post_init__(self) -> None:
        for name in (
            "damping",
            "step_cap_rad",
            "tol_rad",
            "arm_damping",
            "arm_step_cap_rad",
        ):
            object.__setattr__(
                self, name, _scalar(getattr(self, name), name, positive=True)
            )
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise AddressRefitSettingsError("max_iterations must be an int >= 1")


@dataclass(frozen=True)
class RigSettings:
    """Grip and stance tolerances (m, rad) and the SO(3) frame tolerance."""

    hand_closure_max_err_m: float
    foot_pos_max_drift_m: float
    foot_rot_max_drift_rad: float
    so3_tol: float

    def __post_init__(self) -> None:
        for name in fields(self):
            object.__setattr__(
                self,
                name.name,
                _scalar(getattr(self, name.name), name.name, positive=True),
            )
        if self.so3_tol > _SO3_TOL_MAX:
            raise AddressRefitSettingsError(f"so3_tol must be <= {_SO3_TOL_MAX}")


@dataclass(frozen=True)
class AddressRefitSettings:
    """All settings of one refit, parsed from a mapping."""

    segments: Mapping[str, SegmentSettings]
    solver: SolverSettings
    rig: RigSettings

    def __post_init__(self) -> None:
        if (
            not isinstance(self.segments, Mapping)
            or set(self.segments) != set(SEGMENTS)
            or not all(isinstance(s, SegmentSettings) for s in self.segments.values())
            or not isinstance(self.solver, SolverSettings)
            or not isinstance(self.rig, RigSettings)
        ):
            raise AddressRefitSettingsError("segments/solver/rig are inconsistent")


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
    return _scalar(section.get(key), key, positive=positive)


def _parse_segment(name: str, section: Mapping[str, Any]) -> SegmentSettings:
    del name  # validation lives in SegmentSettings.__post_init__
    return SegmentSettings(
        _number(section, "target_rad"),
        _number(section, "neutral_min_rad"),
        _number(section, "neutral_max_rad"),
        _number(section, "rom_min_rad"),
        _number(section, "rom_max_rad"),
        _number(section, "weight"),
        _number(section, "flexion_sign"),
    )


def _positive(cls: type[Any], section: Mapping[str, Any]) -> dict[str, float]:
    return {f.name: _number(section, f.name, positive=True) for f in fields(cls)}


def _parse_solver(section: Mapping[str, Any]) -> SolverSettings:
    raw = section.get("max_iterations")
    if type(raw) is not int:
        raise AddressRefitSettingsError("max_iterations must be an integer")
    return SolverSettings(
        damping=_number(section, "damping", positive=True),
        step_cap_rad=_number(section, "step_cap_rad", positive=True),
        tol_rad=_number(section, "tol_rad", positive=True),
        max_iterations=raw,
        arm_damping=_number(section, "arm_damping", positive=True),
        arm_step_cap_rad=_number(section, "arm_step_cap_rad", positive=True)
        if "arm_step_cap_rad" in section
        else _ARM_STEP_CAP_DEFAULT_RAD,
    )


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


def _validated_arrays(state: AddressRefitState) -> dict[str, Array]:
    """Pre-coercion-validated float64 copies of every state array."""
    if not isinstance(state, AddressRefitState):
        raise AddressRefitConstraintError("state must be an AddressRefitState")
    try:
        arm_raw = np.asarray(state.arm_q)
    except (TypeError, ValueError) as exc:
        raise AddressRefitConstraintError("arm_q must be a numeric array") from exc
    if arm_raw.dtype.kind not in "fiu" or arm_raw.ndim != 1:
        raise AddressRefitConstraintError("arm_q must be a 1-D real numeric array")
    n_arm = int(arm_raw.size)
    if n_arm < 1:
        raise AddressRefitConstraintError("arm_q must have at least one DOF")
    return {
        "spine_q": _numeric_array(state.spine_q, (2,), "spine_q"),
        "arm_q": _numeric_array(state.arm_q, (n_arm,), "arm_q"),
        "hand_error_m": _numeric_array(state.hand_error_m, (6,), "hand_error_m"),
        "spine_jacobian": _numeric_array(
            state.spine_jacobian, (6, 2), "spine_jacobian"
        ),
        "arm_jacobian": _numeric_array(state.arm_jacobian, (6, n_arm), "arm_jacobian"),
    }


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
            for idx, (seg, name) in enumerate(zip(segs, SEGMENTS, strict=True)):
                if driven[idx] and not seg.in_band(float(out[idx])):
                    raise AddressRefitConstraintError(
                        f"{name} converged outside its neutral band"
                    )
                if not seg.rom_min_rad <= signs[idx] * out[idx] <= seg.rom_max_rad:
                    raise AddressRefitConstraintError(f"{name} ends outside its ROM")
            return out, iteration
        theta = theta + np.clip(gain * (targets - theta), -cap, cap)
    raise AddressRefitConstraintError("spine projection did not converge")


def _compensate_arms(
    hand_error_m: Array,
    spine_jacobian: Array,
    arm_jacobian: Array,
    spine_delta: Array,
    arm_damping: float,
    arm_step_cap_rad: float,
) -> tuple[Array, Array]:
    """Damped minimum-norm arm step and the predicted hand residual after it.

    The single linearised arm step is bounded by ``arm_step_cap_rad``; a
    larger step would leave the small-angle regime the linearisation is
    valid in and fails closed instead.
    """
    error = hand_error_m + spine_jacobian @ spine_delta
    gram = arm_jacobian @ arm_jacobian.T + arm_damping * np.eye(6)
    try:
        dq_arm = -arm_jacobian.T @ np.linalg.solve(gram, error)
    except np.linalg.LinAlgError as exc:
        raise AddressRefitConstraintError("arm compensation is singular") from exc
    if not np.all(np.isfinite(dq_arm)):
        raise AddressRefitConstraintError("arm compensation is non-finite")
    if float(np.max(np.abs(dq_arm))) > arm_step_cap_rad:
        raise AddressRefitConstraintError(
            "arm compensation step exceeds arm_step_cap_rad; "
            "linearised step would leave the small-angle regime"
        )
    return dq_arm, error + arm_jacobian @ dq_arm


def _validated_foot(side: str, pose: FootPose, rig: RigSettings) -> tuple[Array, Array]:
    if not isinstance(pose, FootPose):
        raise AddressRefitConstraintError(f"{side} foot must be a FootPose")
    pos = _numeric_array(pose.position_m, (3,), f"{side} foot position_m")
    rot = _numeric_array(pose.rotation, (3, 3), f"{side} foot rotation")
    ortho = np.linalg.norm(rot.T @ rot - np.eye(3))
    if ortho > rig.so3_tol or abs(float(np.linalg.det(rot)) - 1.0) > rig.so3_tol:
        raise AddressRefitConstraintError(f"{side} foot frame is not SO(3)")
    return pos, rot


def _copy_feet(state: AddressRefitState, rig: RigSettings) -> dict[str, FootPose]:
    if not isinstance(state.feet, Mapping) or not isinstance(
        state.feet_reference, Mapping
    ):
        raise AddressRefitConstraintError("feet and feet_reference must be mappings")
    feet: dict[str, FootPose] = {}
    for side in FEET:
        if side not in state.feet or side not in state.feet_reference:
            raise AddressRefitConstraintError(f"{side} foot is missing")
        pos, rot = _validated_foot(side, state.feet[side], rig)
        ref_pos, ref_rot = _validated_foot(side, state.feet_reference[side], rig)
        drift = float(np.linalg.norm(pos - ref_pos))
        cos_turn = (float(np.trace(ref_rot.T @ rot)) - 1.0) / 2.0
        turn = float(np.arccos(np.clip(cos_turn, -1.0, 1.0)))
        if drift > rig.foot_pos_max_drift_m or turn > rig.foot_rot_max_drift_rad:
            raise AddressRefitConstraintError(f"{side} foot is off its stance")
        feet[side] = FootPose(_freeze(pos), _freeze(rot))
    return feet


def project_address_posture_refit(
    state: AddressRefitState, settings: AddressRefitSettings
) -> AddressRefitResult:
    """Refit the spine toward the settings' address posture, holding grip and feet.

    Raises :class:`AddressRefitConstraintError` when the spine starts outside
    its ROM, a driven segment ends outside its neutral band, a foot is off its
    stance, not SO(3) or non-finite, the projection does not converge, the arm
    step exceeds ``arm_step_cap_rad``, or a hand cannot close.
    Ensures driven segments within ``tol_rad`` of target and in band, zero-weight
    segments and the feet (position and rotation) unchanged, and each hand
    residual <= ``hand_closure_max_err_m``.
    """
    if not isinstance(settings, AddressRefitSettings):
        raise AddressRefitConstraintError("settings must be an AddressRefitSettings")
    arrays = _validated_arrays(state)
    feet = _copy_feet(state, settings.rig)
    spine_in = arrays["spine_q"]
    spine_out, iterations = _project_spine(spine_in, settings)
    spine_delta = spine_out - spine_in
    dq_arm, residual = _compensate_arms(
        arrays["hand_error_m"],
        arrays["spine_jacobian"],
        arrays["arm_jacobian"],
        spine_delta,
        settings.solver.arm_damping,
        settings.solver.arm_step_cap_rad,
    )
    hand_after = {s: float(np.linalg.norm(residual[r])) for s, r in _HAND_ROWS.items()}
    if max(hand_after.values()) > settings.rig.hand_closure_max_err_m:
        raise AddressRefitConstraintError(f"grip cannot close: {hand_after}")
    # Feet were validated in _copy_feet, so this post-check coercion is safe.
    moved = [
        s
        for s in FEET
        if not np.array_equal(
            feet[s].position_m,
            np.asarray(state.feet[s].position_m, dtype=np.float64),
        )
        or not np.array_equal(
            feet[s].rotation, np.asarray(state.feet[s].rotation, dtype=np.float64)
        )
    ]
    ensure(not moved, "the refit must not move the feet", moved)
    return AddressRefitResult(
        spine_q=_freeze(spine_out),
        spine_delta=_freeze(spine_delta),
        arm_q=_freeze(arrays["arm_q"] + dq_arm),
        hand_error_after_m=hand_after,
        in_band={
            n: settings.segments[n].in_band(float(v))
            for n, v in zip(SEGMENTS, spine_out, strict=True)
        },
        iterations=iterations,
        feet=feet,
    )
