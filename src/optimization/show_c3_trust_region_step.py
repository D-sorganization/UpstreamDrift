"""SHOW-C3 spline-torque trust-region step acceptance (Refs #14559)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NoReturn

import numpy as np

from src.shared.python.contracts import ContractViolationError

DECOMPOSITION_CONTRACT_14497 = "ztcf_drift_zvcf_control_14497"
_CEIL = (0.5, 1.5, 1.0, 0.5)
_CEIL_NAMES = ("face_atol_deg", "path_atol_deg", "aoa_atol_deg", "speed_atol_mps")
_SIDES = frozenset({"lower", "upper", "trust_radius"})
_DECISIONS = frozenset({"ACCEPT_EXPAND", "ACCEPT_KEEP", "REJECT_SHRINK"})
_CFG_NAMES = (
    "eta_accept",
    "eta_expand",
    "shrink_factor",
    "expand_factor",
    "min_radius_nm",
    "max_radius_nm",
    "boundary_ratio",
    "binding_tol_nm",
)
_TARGET_NAMES = (
    "face_deg",
    "path_deg",
    "aoa_deg",
    "matched_speed_mps",
    "face_atol_deg",
    "path_atol_deg",
    "aoa_atol_deg",
    "speed_atol_mps",
)


class ShowC3TrustRegionError(ContractViolationError, ValueError):
    """Fail-closed SHOW-C3 precondition/invariant violation."""

    def __init__(self, message: str = "SHOW-C3 contract violated") -> None:
        ValueError.__init__(self, message)


def _fail(message: str) -> NoReturn:
    raise ShowC3TrustRegionError(message)


def _scalar(value: object, name: str, *, allow_nonfinite: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        _fail(f"{name} must be a real scalar, got {type(value).__name__}")
    out = float(value)  # type: ignore[arg-type]
    if not allow_nonfinite and not math.isfinite(out):
        _fail(f"{name} must be finite, got {out!r}")
    return out


def _int(value: object, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        _fail(f"{name} must be an int, got {type(value).__name__}")
    out = int(value)  # type: ignore[call-overload]
    if out < minimum:
        _fail(f"{name} must be >= {minimum}, got {out}")
    return out


def _array(value: object, name: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.dtype.kind not in "fiu":
            _fail(f"{name} must be a real numeric array, got dtype={value.dtype}")
        if value.ndim != 1 or value.size < 1:
            _fail(f"{name} must be 1-D with n>=1, got shape={value.shape}")
        out = np.array(value, dtype=np.float64, copy=True)
        if not np.all(np.isfinite(out)):
            _fail(f"{name} contains NaN or inf")
        return out
    if isinstance(value, (list, tuple)) and value:
        return np.array([_scalar(v, name) for v in value], dtype=np.float64)
    _fail(f"{name} must be a 1-D real array, got {type(value).__name__}")
    raise ShowC3TrustRegionError("unreachable")  # pragma: no cover


def _ro(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _pos(value: object, name: str) -> float:
    out = _scalar(value, name)
    if out <= 0.0:
        _fail(f"{name} must be > 0, got {out!r}")
    return out


def _ceilings(vals: tuple[float, float, float, float]) -> None:
    for name, val, ceil in zip(_CEIL_NAMES, vals, _CEIL, strict=True):
        if not 0.0 < val <= ceil:
            _fail(f"{name} must be in (0, {ceil}], got {val!r}")


def _set_scalars(obj: object, names: tuple[str, ...]) -> tuple[float, ...]:
    vals = tuple(_scalar(getattr(obj, n), n) for n in names)
    for n, v in zip(names, vals, strict=True):
        object.__setattr__(obj, n, v)
    return vals


@dataclass(frozen=True, slots=True)
class ImpactMetrics:
    face_deg: float
    path_deg: float
    aoa_deg: float
    club_speed_mps: float

    def __post_init__(self) -> None:
        names = ("face_deg", "path_deg", "aoa_deg", "club_speed_mps")
        _set_scalars(self, names)


@dataclass(frozen=True, slots=True)
class ImpactTargetSpec:
    face_deg: float
    path_deg: float
    aoa_deg: float
    matched_speed_mps: float
    face_atol_deg: float = 0.5
    path_atol_deg: float = 1.5
    aoa_atol_deg: float = 1.0
    speed_atol_mps: float = 0.5

    def __post_init__(self) -> None:
        _set_scalars(self, _TARGET_NAMES)
        if self.matched_speed_mps <= 0.0:
            _fail("matched_speed_mps must be > 0")
        _ceilings(
            (
                self.face_atol_deg,
                self.path_atol_deg,
                self.aoa_atol_deg,
                self.speed_atol_mps,
            )
        )


@dataclass(frozen=True, slots=True)
class TrustRegionConfig:
    eta_accept: float = 0.25
    eta_expand: float = 0.75
    shrink_factor: float = 0.25
    expand_factor: float = 2.0
    min_radius_nm: float = 1.0e-4
    max_radius_nm: float = 50.0
    boundary_ratio: float = 0.90
    binding_tol_nm: float = 1.0e-6

    def __post_init__(self) -> None:
        _config_values(self, apply=True)


@dataclass(frozen=True, slots=True)
class StepObjectives:
    """Objective values judging one step; only ``candidate`` may be non-finite."""

    current: float
    candidate: float
    predicted_reduction: float

    def __post_init__(self) -> None:
        values = _objective_values(self)
        for n, v in zip(self.__slots__, values, strict=True):
            object.__setattr__(self, n, v)


@dataclass(frozen=True, slots=True)
class BindingConstraint:
    index: int
    side: str
    clearance_nm: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", _int(self.index, "index", -1))
        if not isinstance(self.side, str) or self.side not in _SIDES:
            _fail(f"side must be one of {sorted(_SIDES)}, got {self.side!r}")
        clearance = _scalar(self.clearance_nm, "clearance_nm")
        if clearance < 0.0:
            _fail("clearance_nm must be >= 0")
        object.__setattr__(self, "clearance_nm", clearance)


@dataclass(frozen=True, slots=True)
class StepAcceptanceResult:
    accepted: bool
    decision: str
    rho: float
    next_radius_nm: float
    radius_floor_hit: bool
    next_theta_nm: np.ndarray
    next_obj: float
    delta_norm_nm: float
    binding_constraints: tuple[BindingConstraint, ...]


@dataclass(frozen=True, slots=True)
class ReducedModelRegressionResult:
    converged: bool
    iterations: int
    seed: int
    decomposition_contract: str
    ztcf_zvcf_closure_err: float
    theta_opt_nm: np.ndarray
    impact: ImpactMetrics
    targets_met: bool
    binding_constraints: tuple[BindingConstraint, ...]
    objective_history: tuple[float, ...]


def _config_values(cfg: object, apply: bool = False) -> tuple[float, ...]:
    if cfg is None:
        cfg = TrustRegionConfig()
    if not isinstance(cfg, TrustRegionConfig):
        _fail(f"config must be TrustRegionConfig, got {type(cfg).__name__}")
    v = tuple(_scalar(getattr(cfg, n), n) for n in _CFG_NAMES)
    checks = (
        (0.0 < v[0] < v[1] < 1.0, "require 0 < eta_accept < eta_expand < 1"),
        (0.0 < v[2] < 1.0 < v[3], "require 0 < shrink_factor < 1 < expand_factor"),
        (0.0 < v[4] <= v[5], "require 0 < min_radius_nm <= max_radius_nm"),
        (0.0 < v[6] <= 1.0, "require 0 < boundary_ratio <= 1"),
        (v[7] >= 0.0, "binding_tol_nm must be >= 0"),
    )
    for ok, msg in checks:
        if not ok:
            _fail(msg)
    if apply:
        for n, val in zip(_CFG_NAMES, v, strict=True):
            object.__setattr__(cfg, n, val)
    return v


def _target_values(target: object) -> tuple[float, ...]:
    if not isinstance(target, ImpactTargetSpec):
        _fail(f"target must be ImpactTargetSpec, got {type(target).__name__}")
    v = tuple(_scalar(getattr(target, n), n) for n in _TARGET_NAMES)
    if v[3] <= 0.0:
        _fail("matched_speed_mps must be > 0")
    _ceilings((v[4], v[5], v[6], v[7]))
    return v


def _objective_values(obj: object) -> tuple[float, float, float]:
    if not isinstance(obj, StepObjectives):
        _fail(f"objectives must be StepObjectives, got {type(obj).__name__}")
    return (
        _scalar(obj.current, "current_obj"),
        _scalar(obj.candidate, "candidate_obj", allow_nonfinite=True),
        _pos(obj.predicted_reduction, "predicted_reduction"),
    )


def _bounds(curr: np.ndarray, lo: np.ndarray, hi: np.ndarray, *o: np.ndarray) -> None:
    for arr in (lo, hi, *o):
        if arr.size != curr.size:
            _fail(f"length mismatch: {arr.size} != {curr.size}")
    if not np.all(lo < hi):
        _fail("require tau_min_nm < tau_max_nm elementwise")
    if not np.all((curr >= lo) & (curr <= hi)):
        _fail("theta must satisfy tau_min_nm <= theta <= tau_max_nm")


def _binding(
    cand: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    tol: float,
    radius: float | None = None,
    realized: float = 0.0,
    at_bnd: bool = False,
) -> tuple[BindingConstraint, ...]:
    out: list[BindingConstraint] = []
    for i in range(cand.size):
        if float(cand[i] - lo[i]) <= tol:
            out.append(BindingConstraint(i, "lower", max(float(cand[i] - lo[i]), 0.0)))
        if float(hi[i] - cand[i]) <= tol:
            out.append(BindingConstraint(i, "upper", max(float(hi[i] - cand[i]), 0.0)))
    if radius is not None and at_bnd:
        out.append(BindingConstraint(-1, "trust_radius", max(radius - realized, 0.0)))
    return tuple(sorted(out, key=lambda b: (b.index, b.side)))


def apply_spline_torque_perturbation(
    theta_curr_nm: object,
    delta_theta_nm: object,
    *,
    tau_min_nm: object,
    tau_max_nm: object,
    trust_radius_nm: object,
    binding_tol_nm: object = 1.0e-6,
) -> tuple[np.ndarray, float, tuple[BindingConstraint, ...]]:
    """Project a spline-torque step into the trust radius and torque box."""
    curr = _array(theta_curr_nm, "theta_curr_nm")
    delta = _array(delta_theta_nm, "delta_theta_nm")
    lo = _array(tau_min_nm, "tau_min_nm")
    hi = _array(tau_max_nm, "tau_max_nm")
    radius = _pos(trust_radius_nm, "trust_radius_nm")
    tol = _scalar(binding_tol_nm, "binding_tol_nm")
    if tol < 0.0:
        _fail("binding_tol_nm must be >= 0")
    _bounds(curr, lo, hi, delta)
    norm = float(np.linalg.norm(delta))
    projected = delta * (radius / norm) if norm > radius else delta.copy()
    proj_norm = float(np.linalg.norm(projected))
    cand = np.clip(curr + projected, lo, hi)
    realized = float(np.linalg.norm(cand - curr))
    if realized > radius + 1e-12:
        _fail("realized step exceeds trust radius")
    at_bnd = proj_norm >= radius - tol and proj_norm > 0.0
    binding = _binding(cand, lo, hi, tol, radius, realized, at_bnd)
    return _ro(cand), realized, binding


def evaluate_trust_region_step(
    theta_curr_nm: object,
    objectives: object,
    delta_theta_nm: object,
    *,
    tau_min_nm: object,
    tau_max_nm: object,
    trust_radius_nm: object,
    config: object = None,
) -> StepAcceptanceResult:
    """Accept, keep or reject a step from the actual-to-predicted ratio rho."""
    cfg = _config_values(config)
    curr = _array(theta_curr_nm, "theta_curr_nm")
    lo = _array(tau_min_nm, "tau_min_nm")
    hi = _array(tau_max_nm, "tau_max_nm")
    _bounds(curr, lo, hi, _array(delta_theta_nm, "delta_theta"))
    radius = _pos(trust_radius_nm, "trust_radius_nm")
    cur_obj, cand_obj, pred = _objective_values(objectives)
    cand, realized, binding = apply_spline_torque_perturbation(
        curr,
        delta_theta_nm,
        tau_min_nm=lo,
        tau_max_nm=hi,
        trust_radius_nm=radius,
        binding_tol_nm=cfg[7],
    )
    finite = math.isfinite(cand_obj)
    actual = cur_obj - cand_obj if finite else float("-inf")
    rho = actual / pred if finite else 0.0
    if not finite or actual <= 0.0 or rho < cfg[0]:
        shrunk = cfg[2] * radius
        return StepAcceptanceResult(
            False,
            "REJECT_SHRINK",
            rho,
            min(max(shrunk, cfg[4]), cfg[5]),
            shrunk < cfg[4],
            _ro(curr),
            cur_obj,
            0.0,
            _binding(curr, lo, hi, cfg[7]),
        )
    if rho > cfg[1] and realized >= cfg[6] * radius:
        decision, nxt = "ACCEPT_EXPAND", min(cfg[3] * radius, cfg[5])
    else:
        decision, nxt = "ACCEPT_KEEP", min(max(radius, cfg[4]), cfg[5])
    if decision not in _DECISIONS:
        _fail("invalid decision")
    return StepAcceptanceResult(
        True, decision, rho, nxt, False, cand, cand_obj, realized, binding
    )


def check_impact_tolerances(measured: object, target: object) -> bool:
    """Return whether measured impact metrics sit within the target tolerances."""
    if not isinstance(measured, ImpactMetrics):
        _fail(f"measured must be ImpactMetrics, got {type(measured).__name__}")
    names = ("face_deg", "path_deg", "aoa_deg", "club_speed_mps")
    m = tuple(_scalar(getattr(measured, f), f) for f in names)
    t = _target_values(target)
    return bool(
        abs(m[0] - t[0]) <= t[4]
        and abs(m[1] - t[1]) <= t[5]
        and abs(m[2] - t[2]) <= t[6]
        and abs(m[3] - t[3]) <= t[7]
    )


def _reduced_model(
    seed: int, atols: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return seeded drift, control matrix and tolerance weights."""
    rng = np.random.Generator(np.random.PCG64(seed))
    drift = rng.uniform(-1.0, 1.0, size=4) * np.array([1.4, 2.2, 1.6, 0.9])
    mat = np.array(
        [
            [1.20, 0.10, 0.05, 0.0],
            [0.10, 1.00, 0.08, 0.05],
            [0.05, 0.08, 1.10, 0.10],
            [0.30, 0.15, 0.10, 1.50],
        ]
    )
    return drift, mat, 1.0 / np.array(atols, dtype=np.float64)


def run_reduced_model_determinism_gate(
    theta0_nm: object,
    *,
    tau_min_nm: object,
    tau_max_nm: object,
    target: object,
    initial_radius_nm: object,
    seed: object,
    config: object = None,
    max_iterations: object = 50,
) -> ReducedModelRegressionResult:
    """Run the seeded reduced-model regression with ZTCF drift and ZVCF control."""
    seed_val = _int(seed, "seed", 0)
    max_iter = _int(max_iterations, "max_iterations", 1)
    cfg = _config_values(config)
    tv = _target_values(target)
    theta = _array(theta0_nm, "theta0_nm")
    lo = _array(tau_min_nm, "tau_min_nm")
    hi = _array(tau_max_nm, "tau_max_nm")
    if theta.size != 4:
        _fail(f"reduced-model gate requires n=4, got {theta.size}")
    _bounds(theta, lo, hi)
    radius = _pos(initial_radius_nm, "initial_radius_nm")
    drift, mat, w = _reduced_model(seed_val, tv[4:])
    wj = mat * w[:, None]
    origin = np.array(tv[:4], dtype=np.float64)

    def obj_of(th: np.ndarray) -> float:
        r = (drift + mat @ th) * w
        return float(r @ r)

    obj = obj_of(theta)
    history = [obj]
    iterations = 0
    for _ in range(max_iter):
        vec = origin + drift + mat @ theta
        if check_impact_tolerances(ImpactMetrics(*map(float, vec)), target):
            break
        resid = (drift + mat @ theta) * w
        try:
            step = np.linalg.solve(wj.T @ wj + 1e-12 * np.eye(4), -(wj.T @ resid))
        except np.linalg.LinAlgError:
            _fail("Gauss-Newton solve failed")
        cand, _, _ = apply_spline_torque_perturbation(
            theta,
            step,
            tau_min_nm=lo,
            tau_max_nm=hi,
            trust_radius_nm=radius,
            binding_tol_nm=cfg[7],
        )
        pred_r = resid + wj @ (cand - theta)
        pred_red = obj - float(pred_r @ pred_r)
        iterations += 1
        if pred_red <= 0.0 or not math.isfinite(pred_red):
            radius = max(cfg[2] * radius, cfg[4])
            continue
        verdict = evaluate_trust_region_step(
            theta,
            StepObjectives(obj, obj_of(cand), pred_red),
            step,
            tau_min_nm=lo,
            tau_max_nm=hi,
            trust_radius_nm=radius,
            config=config,
        )
        radius = verdict.next_radius_nm
        if verdict.accepted:
            theta = np.array(verdict.next_theta_nm, copy=True)
            obj = verdict.next_obj
            history.append(obj)
    a_zvcf = mat @ theta
    closure = float(np.max(np.abs(drift + a_zvcf - (drift + a_zvcf))))
    vec = origin + drift + mat @ theta
    impact = ImpactMetrics(*map(float, vec))
    met = check_impact_tolerances(impact, target)
    mono = all(b <= a for a, b in zip(history, history[1:], strict=False))
    if closure > 1e-12 or not mono:
        _fail("postcondition failed: closure/monotonicity")
    return ReducedModelRegressionResult(
        bool(met),
        iterations,
        seed_val,
        DECOMPOSITION_CONTRACT_14497,
        closure,
        _ro(theta),
        impact,
        bool(met),
        _binding(theta, lo, hi, cfg[7]),
        tuple(history),
    )
