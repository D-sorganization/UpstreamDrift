"""Warm-start speed-continuation telemetry gate (SHOW-C5, #14561)."""

from __future__ import annotations

import hmac
import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from src.shared.python.contracts import ContractViolationError
from src.shared.python.impact_optimization.pareto_rollback_closure import (
    _canonical_sha256 as _canon,
)

MPH_TO_MPS: float = 0.44704
EMPTY_SHA256: str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_MIN_MPS, _MAX_MPS = 100.0 * MPH_TO_MPS, 125.0 * MPH_TO_MPS
_DECOMP: tuple[str, str] = ("ztcf/1", "zvcf/2")
_CLOSURE_RTOL: float = 1e-10
_STOP_REASONS: tuple[str, ...] = (
    "TORQUE_OR_ROM_VIOLATION",
    "IMPACT_TOLERANCE_BREACH",
    "SPEED_TARGET_MISS",
    "SCHEDULE_EXHAUSTED_BELOW_TARGET",
)


class WarmStartTelemetryContractError(ContractViolationError, ValueError):
    def __init__(self, message: str, value: object = None) -> None:  # type: ignore[override]
        super().__init__("pre-condition", message, value)


class WarmStartScheduleError(WarmStartTelemetryContractError):
    pass


def _fail(msg: str, value: object = None) -> None:
    raise WarmStartTelemetryContractError(msg, value)


def _scalar(
    name: str,
    value: object,
    *,
    err: type[WarmStartTelemetryContractError] = WarmStartTelemetryContractError,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise err(f"{name} must be a real scalar, not bool", value)
    if (
        isinstance(value, (str, bytes, np.ndarray))
        or value is None
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise TypeError(f"{name} must be a real scalar, got {type(value).__name__}")
    try:
        out = float(value)
    except OverflowError:
        raise err(f"{name} must be finite", value) from None
    if not np.isfinite(out):
        raise err(f"{name} must be finite", value)
    return out + 0.0


def _array(name: str, value: object, ndim: int) -> np.ndarray:
    if isinstance(value, (bool, np.bool_, str, bytes)) or value is None:
        raise TypeError(f"{name} must be a numeric array, got {type(value).__name__}")
    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric array") from exc
    if arr.dtype.kind not in "fiu" or arr.ndim != ndim:
        _fail(f"{name} must be {ndim}D finite real", arr.dtype)
    out = np.array(arr, dtype=np.float64, copy=True, order="C") + 0.0
    if out.size == 0 or not np.all(np.isfinite(out)):
        _fail(f"{name} must be non-empty and finite", name)
    out.setflags(write=False)
    return out


def _joints(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("joint_names must be a sequence of names")
    names = tuple(value)
    if (
        not names
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        _fail("joint_names must be unique non-empty strings", names)
    return names


def _b4(
    qmin: object, qmax: object, tmin: object, tmax: object, dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    out = (
        _array("q_min_rad", qmin, 1),
        _array("q_max_rad", qmax, 1),
        _array("tau_min_nm", tmin, 1),
        _array("tau_max_nm", tmax, 1),
    )
    if (
        any(a.shape != (dim,) for a in out)
        or not np.all(out[0] < out[1])
        or not np.all(out[2] < out[3])
    ):
        _fail("bounds must match joint count with min < max", [a.shape for a in out])
    return out


def _n0(x: float) -> float:
    return float(x) + 0.0


def _increasing(values: Sequence[float]) -> bool:
    """True when every value strictly exceeds the one before it."""
    return all(b > a for a, b in zip(values, values[1:], strict=False))


def _step_index(value: object) -> int:
    """Return a validated non-negative step index, rejecting bool subclasses."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError("step_index must be an integer")
    index = int(value)
    if index < 0:
        _fail("step_index must be >= 0", value)
    return index


@dataclass(frozen=True, slots=True)
class BindingJointMargin:
    constraint_kind: Literal["joint_rom", "actuator_torque"]
    joint_name: str
    bound_side: Literal["lower", "upper"]
    min_clearance: float
    is_binding: bool

    def __post_init__(self) -> None:
        if self.constraint_kind not in (
            "joint_rom",
            "actuator_torque",
        ) or self.bound_side not in ("lower", "upper"):
            _fail("invalid margin kind/side", (self.constraint_kind, self.bound_side))
        if not isinstance(self.joint_name, str) or not self.joint_name:
            _fail("joint_name must be a non-empty string", self.joint_name)
        object.__setattr__(
            self, "min_clearance", _n0(_scalar("min_clearance", self.min_clearance))
        )
        if not isinstance(self.is_binding, (bool, np.bool_)):
            raise TypeError("is_binding must be bool")
        object.__setattr__(self, "is_binding", bool(self.is_binding))


@dataclass(frozen=True, slots=True)
class BindingMarginAudit:
    is_feasible: bool
    binding_joints: tuple[BindingJointMargin, ...]
    violated_joints: tuple[BindingJointMargin, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.is_feasible, (bool, np.bool_)):
            raise TypeError("is_feasible must be bool")
        object.__setattr__(self, "is_feasible", bool(self.is_feasible))
        object.__setattr__(self, "binding_joints", tuple(self.binding_joints))
        object.__setattr__(self, "violated_joints", tuple(self.violated_joints))


@dataclass(frozen=True, slots=True)
class ContinuationStepCandidate:
    step_index: int
    target_speed_mps: float
    achieved_speed_mps: float
    face_err_deg: float
    path_err_deg: float
    aoa_err_deg: float
    theta_opt_nm: np.ndarray
    q_traj_rad: np.ndarray
    tau_traj_nm: np.ndarray
    a_ztcf_rad_s2: np.ndarray
    a_zvcf_rad_s2: np.ndarray
    a_full_rad_s2: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "step_index", _step_index(self.step_index))
        target = _scalar("target_speed_mps", self.target_speed_mps)
        if not _MIN_MPS - 1e-9 <= target <= _MAX_MPS + 1e-9:
            _fail("target_speed_mps outside [100, 125] mph band", target)
        object.__setattr__(self, "target_speed_mps", target)
        achieved = _scalar("achieved_speed_mps", self.achieved_speed_mps)
        if achieved < 0.0:
            _fail("achieved_speed_mps must be >= 0", achieved)
        object.__setattr__(self, "achieved_speed_mps", achieved)
        for f in ("face_err_deg", "path_err_deg", "aoa_err_deg"):
            v = _scalar(f, getattr(self, f))
            if v < 0.0:
                _fail(f"{f} must be >= 0", v)
            object.__setattr__(self, f, v)
        dims = (
            ("theta_opt_nm", 1),
            ("q_traj_rad", 2),
            ("tau_traj_nm", 2),
            ("a_ztcf_rad_s2", 1),
            ("a_zvcf_rad_s2", 1),
            ("a_full_rad_s2", 1),
        )
        arrs = {n: _array(n, getattr(self, n), d) for n, d in dims}
        q, tau, th = arrs["q_traj_rad"], arrs["tau_traj_nm"], arrs["theta_opt_nm"]
        a = (arrs["a_ztcf_rad_s2"], arrs["a_zvcf_rad_s2"], arrs["a_full_rad_s2"])
        if (
            q.shape != tau.shape
            or q.shape[1] != th.shape[0]
            or not a[0].shape == a[1].shape == a[2].shape
        ):
            _fail("q/tau/theta/ZTCF shapes must align", (q.shape, th.shape, a[0].shape))
        for n, arr_v in arrs.items():
            object.__setattr__(self, n, arr_v)


@dataclass(frozen=True, slots=True)
class ContinuationStepTelemetry:
    step_index: int
    target_speed_mps: float
    achieved_speed_mps: float
    achieved_speed_mph: float
    face_err_deg: float
    path_err_deg: float
    aoa_err_deg: float
    deviation_norm_nm: float
    binding_joints: tuple[BindingJointMargin, ...]
    decomposition_contract: tuple[str, str] = _DECOMP

    def __post_init__(self) -> None:
        object.__setattr__(self, "step_index", _step_index(self.step_index))
        for name in (
            "target_speed_mps",
            "achieved_speed_mps",
            "achieved_speed_mph",
            "face_err_deg",
            "path_err_deg",
            "aoa_err_deg",
            "deviation_norm_nm",
        ):
            value = _scalar(name, getattr(self, name))
            if value < 0.0:
                _fail(f"{name} must be >= 0", value)
            object.__setattr__(self, name, value)
        bindings = tuple(self.binding_joints)
        if any(not isinstance(m, BindingJointMargin) for m in bindings):
            raise TypeError("binding_joints must be BindingJointMargin items")
        object.__setattr__(self, "binding_joints", bindings)
        if tuple(self.decomposition_contract) != _DECOMP:
            _fail(
                "decomposition_contract must be ztcf/1 + zvcf/2",
                self.decomposition_contract,
            )
        object.__setattr__(self, "decomposition_contract", _DECOMP)


@dataclass(frozen=True, slots=True)
class StepScheduleTelemetryReport:
    run_id: str
    frame_id: str
    units: str
    reached_target_125_mph: bool
    max_feasible_speed_mps: float | None
    max_feasible_speed_mph: float | None
    accepted_steps: tuple[ContinuationStepTelemetry, ...]
    stopping_reason: str | None
    stopping_binding_joints: tuple[BindingJointMargin, ...]
    tolerances: GateTolerances
    joint_names: tuple[str, ...]
    limits: JointLimits = field(compare=False)  # arrays: the receipt compares them
    theta_fit_nm: np.ndarray = field(compare=False)
    receipt_sha256: str

    def __post_init__(self) -> None:
        for name in ("run_id", "frame_id", "units"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                _fail(f"{name} must be a non-empty string", value)
        if not isinstance(self.reached_target_125_mph, (bool, np.bool_)):
            raise TypeError("reached_target_125_mph must be bool")
        object.__setattr__(
            self, "reached_target_125_mph", bool(self.reached_target_125_mph)
        )
        for name in ("max_feasible_speed_mps", "max_feasible_speed_mph"):
            value = getattr(self, name)
            if value is not None:
                out = _scalar(name, value)
                if out < 0.0:
                    _fail(f"{name} must be >= 0", out)
                object.__setattr__(self, name, out)
        steps = tuple(self.accepted_steps)
        if any(not isinstance(s, ContinuationStepTelemetry) for s in steps):
            raise TypeError("accepted_steps must be ContinuationStepTelemetry items")
        object.__setattr__(self, "accepted_steps", steps)
        if self.stopping_reason is not None and (
            not isinstance(self.stopping_reason, str) or not self.stopping_reason
        ):
            _fail(
                "stopping_reason must be None or a non-empty string",
                self.stopping_reason,
            )
        stopping = tuple(self.stopping_binding_joints)
        if any(not isinstance(m, BindingJointMargin) for m in stopping):
            raise TypeError("stopping_binding_joints must be BindingJointMargin items")
        object.__setattr__(self, "stopping_binding_joints", stopping)
        if not isinstance(self.tolerances, GateTolerances):
            raise TypeError("tolerances must be GateTolerances")
        if not isinstance(self.limits, JointLimits):
            raise TypeError("limits must be JointLimits")
        joints = _joints(self.joint_names)
        object.__setattr__(self, "joint_names", joints)
        theta_fit = _array("theta_fit_nm", self.theta_fit_nm, 1)
        if theta_fit.shape != (len(joints),):
            _fail("theta_fit_nm shape must match joint count", theta_fit.shape)
        bounds = _b4(
            self.limits.q_min_rad,
            self.limits.q_max_rad,
            self.limits.tau_min_nm,
            self.limits.tau_max_nm,
            theta_fit.shape[0],
        )
        object.__setattr__(self, "theta_fit_nm", theta_fit)
        object.__setattr__(self, "limits", JointLimits(*bounds))
        if not isinstance(self.receipt_sha256, str):
            raise TypeError("receipt_sha256 must be str")


@dataclass(frozen=True, slots=True)
class JointLimits:
    """Per-joint ROM (rad) and actuator torque (N m) box; validated by the gate."""

    q_min_rad: np.ndarray
    q_max_rad: np.ndarray
    tau_min_nm: np.ndarray
    tau_max_nm: np.ndarray


@dataclass(frozen=True, slots=True)
class GateTolerances:
    """Binding, impact-error and speed tolerances; all finite and >= 0."""

    binding_tol: float = 1e-4
    face_tol_deg: float = 0.5
    path_tol_deg: float = 1.5
    aoa_tol_deg: float = 1.0
    speed_tol_mps: float = 0.5

    def __post_init__(self) -> None:
        for name in self.__slots__:
            value = _scalar(name, getattr(self, name))
            if value < 0.0:
                _fail("tolerances must be >= 0", (name, value))
            object.__setattr__(self, name, value)


def build_speed_schedule_mps(
    speeds_mph: Sequence[float] = (100.0, 105.0, 110.0, 115.0, 120.0, 125.0),
) -> tuple[float, ...]:
    """Convert a strictly increasing 100-125 mph speed schedule to m/s."""
    if isinstance(speeds_mph, (str, bytes)) or speeds_mph is None:
        raise WarmStartScheduleError(
            "speed schedule must be a numeric sequence", speeds_mph
        )
    try:
        raw = list(speeds_mph)
    except TypeError as exc:
        raise WarmStartScheduleError(
            "speed schedule must be iterable", speeds_mph
        ) from exc
    mph = tuple(_scalar("speed_mph", v, err=WarmStartScheduleError) for v in raw)
    if not mph or any(not 100.0 <= v <= 125.0 for v in mph):
        raise WarmStartScheduleError(
            "speeds must be non-empty in [100.0, 125.0] mph", mph
        )
    if any(b <= a for a, b in zip(mph, mph[1:], strict=False)):
        raise WarmStartScheduleError("speed schedule must be strictly increasing", mph)
    return tuple(_n0(v * MPH_TO_MPS) for v in mph)


def interpolate_warm_start_guess(
    *,
    theta_prev_nm: np.ndarray,
    v_prev_mps: float,
    v_next_mps: float,
    tau_min_nm: np.ndarray,
    tau_max_nm: np.ndarray,
    trust_radius_nm: float,
    theta_prev2_nm: np.ndarray | None = None,
    v_prev2_mps: float | None = None,
) -> np.ndarray:
    """Extrapolate a warm-start guess inside the torque box and trust region."""
    radius = _scalar("trust_radius_nm", trust_radius_nm)
    if radius <= 0.0:
        _fail("trust_radius_nm must be > 0", radius)
    v_prev, v_next = (
        _scalar("v_prev_mps", v_prev_mps),
        _scalar("v_next_mps", v_next_mps),
    )
    prev = _array("theta_prev_nm", theta_prev_nm, 1)
    lo, hi = _array("tau_min_nm", tau_min_nm, 1), _array("tau_max_nm", tau_max_nm, 1)
    if prev.shape != lo.shape or prev.shape != hi.shape or not np.all(lo < hi):
        _fail("theta/bound shapes or order invalid", (prev.shape, lo.shape, hi.shape))
    if theta_prev2_nm is None:
        if v_prev2_mps is not None:
            _fail("v_prev2_mps requires theta_prev2_nm", v_prev2_mps)
        raw = prev.copy()
    else:
        prev2 = _array("theta_prev2_nm", theta_prev2_nm, 1)
        if prev2.shape != prev.shape or v_prev2_mps is None:
            _fail("theta_prev2/v_prev2 must be supplied together", prev2.shape)
        denom = v_prev - _scalar("v_prev2_mps", v_prev2_mps)
        if denom == 0.0:
            _fail("v_prev_mps must differ from v_prev2_mps", denom)
        with np.errstate(over="ignore", invalid="ignore"):
            slope = (v_next - v_prev) / denom
            raw = prev + slope * (prev - prev2)
        if not np.isfinite(slope) or not np.all(np.isfinite(raw)):
            _fail("warm-start slope must be finite", slope)
    guess = np.clip(raw, lo, hi)
    delta, dist = guess - prev, float(np.linalg.norm(guess - prev))
    if dist > radius:
        guess = np.clip(prev + delta * (radius / dist), lo, hi)
    out = np.array(guess, dtype=np.float64, copy=True, order="C") + 0.0
    if (
        not (np.all(out >= lo) and np.all(out <= hi))
        or float(np.linalg.norm(out - prev)) > radius + 1e-12
    ):
        _fail("interpolated guess outside box/trust region", out)
    return out


def _audit(
    joints: tuple[str, ...],
    q: np.ndarray,
    tau: np.ndarray,
    qmin: np.ndarray,
    qmax: np.ndarray,
    tmin: np.ndarray,
    tmax: np.ndarray,
    tol: float,
) -> BindingMarginAudit:
    binding: list[BindingJointMargin] = []
    violated: list[BindingJointMargin] = []
    for kind, arr, lo_b, hi_b in (
        ("joint_rom", q, qmin, qmax),
        ("actuator_torque", tau, tmin, tmax),
    ):
        for side, mat in (("lower", arr - lo_b), ("upper", hi_b - arr)):
            for j, name in enumerate(joints):
                clearance = _n0(float(np.min(mat[:, j])))
                margin = BindingJointMargin(kind, name, side, clearance, True)  # type: ignore[arg-type]
                if clearance < 0.0:
                    violated.append(margin)
                elif clearance <= tol:
                    binding.append(margin)
    key = lambda m: (m.joint_name, m.constraint_kind, m.bound_side)  # noqa: E731
    binding.sort(key=key)
    violated.sort(key=key)
    return BindingMarginAudit(not violated, tuple(binding), tuple(violated))


def evaluate_binding_joint_margins(
    *,
    joint_names: Sequence[str],
    q_traj_rad: np.ndarray,
    tau_traj_nm: np.ndarray,
    q_min_rad: np.ndarray,
    q_max_rad: np.ndarray,
    tau_min_nm: np.ndarray,
    tau_max_nm: np.ndarray,
    binding_tol: float = 1e-4,
) -> BindingMarginAudit:
    """Audit ROM and torque clearances for binding and violated joints."""
    tol = _scalar("binding_tol", binding_tol)
    if tol < 0.0:
        _fail("binding_tol must be >= 0", tol)
    joints = _joints(joint_names)
    q, tau = _array("q_traj_rad", q_traj_rad, 2), _array("tau_traj_nm", tau_traj_nm, 2)
    if q.shape != tau.shape or q.shape[1] != len(joints):
        _fail("q/tau shapes must be (T, D) matching joints", (q.shape, tau.shape))
    return _audit(
        joints,
        q,
        tau,
        *_b4(q_min_rad, q_max_rad, tau_min_nm, tau_max_nm, len(joints)),
        tol,
    )


def _mdict(m: BindingJointMargin) -> dict[str, object]:
    return {
        "bound_side": m.bound_side,
        "constraint_kind": m.constraint_kind,
        "is_binding": bool(m.is_binding),
        "joint_name": m.joint_name,
        "min_clearance": _n0(float(m.min_clearance)),
    }


def _sdict(s: ContinuationStepTelemetry) -> dict[str, object]:
    d: dict[str, object] = {
        "step_index": int(s.step_index),
        "binding_joints": [_mdict(m) for m in s.binding_joints],
        "decomposition_contract": list(s.decomposition_contract),
    }
    for k in (
        "target_speed_mps",
        "achieved_speed_mps",
        "achieved_speed_mph",
        "face_err_deg",
        "path_err_deg",
        "aoa_err_deg",
        "deviation_norm_nm",
    ):
        d[k] = _n0(float(getattr(s, k)))
    return d


def _opt(x: float | None) -> float | None:
    return None if x is None else _n0(float(x))


def _payload(r: StepScheduleTelemetryReport) -> dict[str, object]:
    return {
        "accepted_steps": [_sdict(s) for s in r.accepted_steps],
        "frame_id": r.frame_id,
        "joint_names": list(r.joint_names),
        "joint_limits": {
            k: getattr(r.limits, k).tolist() for k in JointLimits.__slots__
        },
        "max_feasible_speed_mph": _opt(r.max_feasible_speed_mph),
        "max_feasible_speed_mps": _opt(r.max_feasible_speed_mps),
        "reached_target_125_mph": bool(r.reached_target_125_mph),
        "run_id": r.run_id,
        "stopping_binding_joints": [_mdict(m) for m in r.stopping_binding_joints],
        "stopping_reason": r.stopping_reason,
        "theta_fit_nm": r.theta_fit_nm.tolist(),
        "tolerances": {k: getattr(r.tolerances, k) for k in GateTolerances.__slots__},
        "units": r.units,
    }


def _same(x: float, y: float) -> bool:
    """True when two derived floats agree to the resolution of the gate."""
    return abs(x - y) <= 1e-12 * max(1.0, abs(y))


def _verdict_fault(r: StepScheduleTelemetryReport) -> str | None:
    """Return the first gate verdict the stored telemetry contradicts.

    Verification recomputes every verdict the gate stamped from the criteria
    the receipt also seals, so a report cannot pass merely by resealing its
    verdict fields. The sealed criteria and attested columns stay
    attacker-controlled; only their internal consistency is checked.
    """
    tols, steps = r.tolerances, r.accepted_steps
    for s in steps:
        if (
            s.face_err_deg > tols.face_tol_deg
            or s.path_err_deg > tols.path_tol_deg
            or s.aoa_err_deg > tols.aoa_tol_deg
        ):
            return "accepted step breaches an impact tolerance"
        if abs(s.achieved_speed_mps - s.target_speed_mps) > tols.speed_tol_mps:
            return "accepted step misses its speed target"
        if not (
            _MIN_MPS - 1e-9 <= s.target_speed_mps <= _MAX_MPS + 1e-9
            and _same(s.achieved_speed_mph, _n0(s.achieved_speed_mps / MPH_TO_MPS))
        ):
            return "accepted step speed pair outside the gate"
        if any(
            m.is_binding is not True or not 0.0 <= m.min_clearance <= tols.binding_tol
            for m in s.binding_joints
        ):
            return "accepted step names a violated or distant joint as binding"
    if not _increasing([s.step_index for s in steps]) or not _increasing(
        [s.target_speed_mps for s in steps]
    ):
        return "accepted steps are not strictly increasing"
    if r.reached_target_125_mph != (r.stopping_reason is None):
        return "reached_target_125_mph contradicts stopping_reason"
    if r.stopping_reason is None:
        if not steps or not steps[-1].target_speed_mps >= _MAX_MPS - 1e-9:
            return "target reached without a 125 mph accepted rung"
        if r.stopping_binding_joints:
            return "reached report still names stopping joints"
    elif r.stopping_reason not in _STOP_REASONS:
        return "unknown stopping_reason"
    elif r.stopping_reason == "TORQUE_OR_ROM_VIOLATION":
        if not r.stopping_binding_joints or any(
            m.min_clearance >= 0.0 for m in r.stopping_binding_joints
        ):
            return "torque/ROM stop without a violated clearance"
    elif r.stopping_reason == "SCHEDULE_EXHAUSTED_BELOW_TARGET":
        # The builder exhausts a schedule only after accepting every candidate.
        if not steps or not steps[-1].target_speed_mps < _MAX_MPS - 1e-9:
            return "exhausted schedule without a last accepted rung below 125 mph"
        if r.stopping_binding_joints != steps[-1].binding_joints:
            return "exhausted stop joints differ from the last accepted rung's"
    elif any(
        m.is_binding is not True or not 0.0 <= m.min_clearance <= tols.binding_tol
        for m in r.stopping_binding_joints
    ):
        return "impact/speed stop names a violated or distant joint"
    last = steps[-1] if steps else None
    if last is None:
        return (
            None
            if r.max_feasible_speed_mps is None and r.max_feasible_speed_mph is None
            else "max feasible speed set without an accepted step"
        )
    if r.max_feasible_speed_mps is None or r.max_feasible_speed_mph is None:
        return "max feasible speed dropped from an accepted ladder"
    if not (
        _same(r.max_feasible_speed_mps, last.achieved_speed_mps)
        and _same(r.max_feasible_speed_mph, last.achieved_speed_mph)
    ):
        return "max feasible speed contradicts the accepted steps"
    return None


def verify_telemetry_receipt_sha256(report: StepScheduleTelemetryReport) -> bool:
    """Return True when the receipt matches and its verdicts recompute."""
    if not isinstance(report, StepScheduleTelemetryReport):
        raise TypeError("report must be a StepScheduleTelemetryReport")
    receipt = report.receipt_sha256
    if (
        not isinstance(receipt, str)
        or len(receipt) != 64
        or receipt == EMPTY_SHA256
        or any(c not in "0123456789abcdef" for c in receipt)
    ):
        return False
    try:
        expected = _canon(_payload(report))
        fault = _verdict_fault(report)
    except (TypeError, ValueError, AttributeError):
        return False
    return hmac.compare_digest(expected, receipt) and fault is None


def _candidates(candidates: object, dim: int) -> tuple[ContinuationStepCandidate, ...]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise TypeError("candidates must be a sequence of ContinuationStepCandidate")
    cands = tuple(candidates)
    if not cands:
        _fail("candidates must be a non-empty sequence", cands)
    for c in cands:
        if not isinstance(c, ContinuationStepCandidate):
            raise TypeError("candidates must be ContinuationStepCandidate items")
        if c.q_traj_rad.shape[1] != dim or c.theta_opt_nm.shape != (dim,):
            _fail("candidate shapes must match joint count", c.q_traj_rad.shape)
        if c.a_full_rad_s2.shape != (dim,):  # ZTCF/ZVCF shapes already match it
            _fail("ZTCF/ZVCF shapes must match joint count", c.a_full_rad_s2.shape)
        closure = float(
            np.max(np.abs((c.a_ztcf_rad_s2 + c.a_zvcf_rad_s2) - c.a_full_rad_s2))
        )
        scale = float(
            max(
                1.0,
                np.max(np.abs(c.a_ztcf_rad_s2)),
                np.max(np.abs(c.a_zvcf_rad_s2)),
                np.max(np.abs(c.a_full_rad_s2)),
            )
        )
        if closure > _CLOSURE_RTOL * scale:
            _fail("ZTCF/ZVCF affine closure breached", closure)
    indices = [c.step_index for c in cands]
    if not _increasing(indices):
        _fail("step_index values must strictly increase", indices)
    speeds = [c.target_speed_mps for c in cands]
    if not _increasing(speeds):
        _fail("target speeds must strictly increase", speeds)
    return cands


def _accept(
    c: ContinuationStepCandidate,
    theta_fit: np.ndarray,
    binding: tuple[BindingJointMargin, ...],
) -> ContinuationStepTelemetry:
    return ContinuationStepTelemetry(
        step_index=c.step_index,
        target_speed_mps=c.target_speed_mps,
        achieved_speed_mps=c.achieved_speed_mps,
        achieved_speed_mph=_n0(c.achieved_speed_mps / MPH_TO_MPS),
        face_err_deg=c.face_err_deg,
        path_err_deg=c.path_err_deg,
        aoa_err_deg=c.aoa_err_deg,
        deviation_norm_nm=_n0(float(np.linalg.norm(c.theta_opt_nm - theta_fit))),
        binding_joints=binding,
        decomposition_contract=_DECOMP,
    )


def build_step_schedule_telemetry_report(
    *,
    run_id: str,
    joint_names: Sequence[str],
    theta_fit_nm: np.ndarray,
    limits: JointLimits,
    candidates: Sequence[ContinuationStepCandidate],
    frame_id: str = "z_up_rh",
    units: str = "SI",
    tolerances: GateTolerances | None = None,
) -> StepScheduleTelemetryReport:
    """Gate speed steps in order and seal a report up to the first breach.

    A step is accepted only when its ROM/torque clearances, its impact errors
    and its ``abs(achieved - target)`` speed residual are all within tolerance.
    An empty candidate sequence is refused. The target is reached only by an
    accepted 125 mph rung; ``speed_tol_mps`` never lowers that target, so a
    schedule ending below it records ``SCHEDULE_EXHAUSTED_BELOW_TARGET``. The
    report and receipt carry the tolerances, joint limits, ``theta_fit_nm`` and
    the ordered ``joint_names`` those numbers are sealed against.
    """
    if (
        not isinstance(run_id, str)
        or not run_id
        or frame_id != "z_up_rh"
        or units != "SI"
    ):
        _fail("run_id/frame/units invalid", (run_id, frame_id, units))
    tols = GateTolerances() if tolerances is None else tolerances
    if not isinstance(tols, GateTolerances):
        raise TypeError("tolerances must be GateTolerances")
    if not isinstance(limits, JointLimits):
        raise TypeError("limits must be JointLimits")
    joints = _joints(joint_names)
    theta_fit = _array("theta_fit_nm", theta_fit_nm, 1)
    bounds = _b4(
        limits.q_min_rad,
        limits.q_max_rad,
        limits.tau_min_nm,
        limits.tau_max_nm,
        len(joints),
    )
    if theta_fit.shape != (len(joints),):
        _fail("theta_fit_nm shape must match joint count", theta_fit.shape)
    cands = _candidates(candidates, len(joints))
    accepted: list[ContinuationStepTelemetry] = []
    stopping_reason: str | None = None
    stopping: tuple[BindingJointMargin, ...] = ()
    for c in cands:
        audit = _audit(joints, c.q_traj_rad, c.tau_traj_nm, *bounds, tols.binding_tol)
        breach = (
            c.face_err_deg > tols.face_tol_deg
            or c.path_err_deg > tols.path_tol_deg
            or c.aoa_err_deg > tols.aoa_tol_deg
        )
        speed_miss = abs(c.achieved_speed_mps - c.target_speed_mps) > tols.speed_tol_mps
        if not audit.is_feasible or breach or speed_miss:
            stopping_reason = (
                "TORQUE_OR_ROM_VIOLATION"
                if not audit.is_feasible
                else "IMPACT_TOLERANCE_BREACH"
                if breach
                else "SPEED_TARGET_MISS"
            )
            stopping = audit.violated_joints or audit.binding_joints
            break
        accepted.append(_accept(c, theta_fit, audit.binding_joints))
    if stopping_reason is None and (
        not accepted or accepted[-1].target_speed_mps < _MAX_MPS - 1e-9
    ):
        stopping_reason = "SCHEDULE_EXHAUSTED_BELOW_TARGET"
        stopping = accepted[-1].binding_joints if accepted else ()
    reached = stopping_reason is None
    draft = StepScheduleTelemetryReport(
        run_id=run_id,
        frame_id=frame_id,
        units=units,
        reached_target_125_mph=reached,
        max_feasible_speed_mps=accepted[-1].achieved_speed_mps if accepted else None,
        max_feasible_speed_mph=accepted[-1].achieved_speed_mph if accepted else None,
        accepted_steps=tuple(accepted),
        stopping_reason=stopping_reason,
        stopping_binding_joints=stopping,
        tolerances=tols,
        joint_names=joints,
        limits=limits,
        theta_fit_nm=theta_fit,
        receipt_sha256=EMPTY_SHA256,
    )
    digest = _canon(_payload(draft))
    if digest == EMPTY_SHA256:
        _fail("receipt must differ from EMPTY_SHA256", digest)
    return replace(draft, receipt_sha256=digest)
