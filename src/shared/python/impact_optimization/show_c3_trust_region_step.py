"""SHOW-C3 spline-torque trust-region step acceptance (#14559, spec band2-2908).

Ball-projects spline-torque perturbations onto the l2 trust region, clips them
to the N m knot envelope and reports every binding constraint; accepts or
rejects a candidate by the reduction ratio rho and updates the radius; scores
impact delivery against the canonical #14559 ceilings (face 0.5 deg, path
1.5 deg, AoA 1.0 deg, speed 0.5 m/s), which a spec may narrow but never widen;
and runs a fixed-seed reduced-model regression tagged with the #14497
decomposition contract (ZTCF = drift, ZVCF = control). z_up_rh SI units.
Guards are explicit if/raise, identical under python and python -O.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from src.shared.python.contracts import ContractViolationError, require
from src.shared.python.impact_optimization.trajectory_optimiser import ImpactTolerance
from src.shared.python.impact_optimization.trust_region_acceptance import (
    box_bound_bindings,
    trust_region_binding,
)

DECOMPOSITION_CONTRACT_14497 = "ztcf_drift_zvcf_control_14497"
_CANONICAL = ImpactTolerance()
FACE_ATOL_CEILING_DEG = _CANONICAL.face_deg
PATH_ATOL_CEILING_DEG = _CANONICAL.path_deg
AOA_ATOL_CEILING_DEG = _CANONICAL.aoa_deg
SPEED_ATOL_CEILING_MPS = 0.5
_N_DIM = 4
#: Fixed stop threshold, five orders of magnitude inside the face ceiling; it
#: does not scale with a narrowed spec (the final AC-03 guard still fails closed).
_STOP_TOL = 1.0e-5 * FACE_ATOL_CEILING_DEG
_ROWS = np.array([30, 5, 0, 0, 5, 30, 0, 0, 0, 10, 40, 0, 0, 0, 5, 90])
_SENSITIVITY = _ROWS.reshape(4, 4) / 100.0
_BASELINE_IMPACT = np.array([0.25, -0.30, 0.18, 46.8], dtype=np.float64)
_NONLINEARITY = 0.02
_HORIZON_S = np.linspace(0.0, 0.4, 8, dtype=np.float64)
_CONTROL_SHAPE = np.array([0.0, 0.2, 0.5, 0.75, 0.95, 1.0, 0.85, 0.55])
_DRIFT_SHAPE = np.sin(math.pi * _HORIZON_S / 0.4)
# Synthetic zero-input drift gain for the toy plant (arbitrary, non-gravity; the
# #14497 closure test checks a_ZVCF(0)=0 and a_ZTCF+a_ZVCF==a_full, not magnitude).
_CHANNEL_SCALE = np.array([0.9, 0.5, 0.3, 0.2], dtype=np.float64) * 3.7
_CEILINGS = {
    "face_atol_deg": FACE_ATOL_CEILING_DEG,
    "path_atol_deg": PATH_ATOL_CEILING_DEG,
    "aoa_atol_deg": AOA_ATOL_CEILING_DEG,
    "speed_atol_mps": SPEED_ATOL_CEILING_MPS,
}


class ShowC3TrustRegionError(ContractViolationError, ValueError):
    """Fail-closed contract violation raised by the SHOW-C3 trust-region gate."""

    def __init__(self, message: str, value: Any = None) -> None:
        super().__init__("show-c3-trust-region", message, value)


def _guard(cond: bool, msg: str, value: Any = None) -> None:
    """Explicit fail-closed guard (works under python -O), paired with require()."""
    if not cond:
        raise ShowC3TrustRegionError(msg, value)
    require(cond, msg, value)


def _f64_scalar(name: str, value: object, *, finite: bool = True) -> float:
    """Inspect a raw scalar before coercion; reject bool, non-reals, NaN, inf."""
    if not isinstance(value, (int, float, np.integer, np.floating)) or isinstance(
        value, (bool, np.bool_)
    ):
        raise ShowC3TrustRegionError(f"{name} must be a real number", value)
    out = float(value)
    if finite:
        _guard(math.isfinite(out), f"{name} must be finite", out)
    return out


def _f64_1d(name: str, values: object, *, size: int | None = None) -> np.ndarray:
    """Inspect a raw array before coercion; return a read-only float64 copy."""
    if not isinstance(values, np.ndarray) or values.dtype.kind not in "if":
        raise ShowC3TrustRegionError(f"{name} must be a numeric 1-D array", values)
    ok = values.ndim == 1 and values.size >= 1 and (size is None or values.size == size)
    _guard(
        ok,
        f"{name} must be a 1-D array of {size or '>=1'} numeric entries",
        values.shape,
    )
    arr = np.array(values, dtype=np.float64, copy=True)
    _guard(bool(np.all(np.isfinite(arr))), f"{name} must be finite")
    arr.setflags(write=False)
    return arr


def _strict_int(name: str, value: object, *, minimum: int) -> int:
    """Accept only plain (numpy) integers >= minimum; reject bool and floats."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ShowC3TrustRegionError(f"{name} must be an integer", type(value).__name__)
    out = int(value)
    _guard(out >= minimum, f"{name} must be >= {minimum}", out)
    return out


def _require_type(name: str, value: object, expected: type) -> None:
    """PRE-01 type gate for DTO parameters."""
    _guard(isinstance(value, expected), f"{name} must be a {expected.__name__}", value)


def _freeze_scalars(obj: Any, names: tuple[str, ...]) -> None:
    """Coerce and store validated float64 scalars back onto a frozen DTO."""
    for name in names:
        object.__setattr__(obj, name, _f64_scalar(name, getattr(obj, name)))


@dataclass(frozen=True, slots=True)
class ImpactMetrics:
    """Measured impact delivery: angles in deg, club head speed in m/s."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    club_speed_mps: float

    def __post_init__(self) -> None:
        _freeze_scalars(self, tuple(f.name for f in fields(self)))


@dataclass(frozen=True, slots=True)
class ImpactTargetSpec:
    """Target delivery point with non-widening #14559 tolerance ceilings."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    matched_speed_mps: float
    face_atol_deg: float = FACE_ATOL_CEILING_DEG
    path_atol_deg: float = PATH_ATOL_CEILING_DEG
    aoa_atol_deg: float = AOA_ATOL_CEILING_DEG
    speed_atol_mps: float = SPEED_ATOL_CEILING_MPS

    def __post_init__(self) -> None:
        _freeze_scalars(self, tuple(f.name for f in fields(self)))
        _guard(self.matched_speed_mps > 0.0, "matched_speed_mps must be > 0")
        for name, ceiling in _CEILINGS.items():
            value = getattr(self, name)
            _guard(
                0.0 < value <= ceiling,
                f"{name} exceeds its non-widening ceiling",
                value,
            )


@dataclass(frozen=True, slots=True)
class TrustRegionConfig:
    """Acceptance, radius-update and reporting constants for one solve."""

    eta_accept: float = 0.25
    eta_expand: float = 0.75
    shrink_factor: float = 0.25
    expand_factor: float = 2.0
    min_radius_nm: float = 1.0e-4
    max_radius_nm: float = 50.0
    boundary_ratio: float = 0.90
    binding_tol_nm: float = 1.0e-6

    def __post_init__(self) -> None:
        _freeze_scalars(self, tuple(f.name for f in fields(self)))
        dom = (
            0.0 < self.eta_accept < self.eta_expand < 1.0
            and 0.0 < self.shrink_factor < 1.0 < self.expand_factor
            and 0.0 < self.min_radius_nm <= self.max_radius_nm
            and 0.0 < self.boundary_ratio <= 1.0
            and self.binding_tol_nm >= 0.0
        )
        _guard(dom, "PRE-02 eta/factor/radius/boundary domain violated")


@dataclass(frozen=True, slots=True)
class SplineTorqueBounds:
    """Knot envelope (N m) plus the l2 trust radius around the current knots."""

    tau_min_nm: np.ndarray
    tau_max_nm: np.ndarray
    trust_radius_nm: float

    def __post_init__(self) -> None:
        lo = _f64_1d("tau_min_nm", self.tau_min_nm)
        hi = _f64_1d("tau_max_nm", self.tau_max_nm, size=lo.size)
        radius = _f64_scalar("trust_radius_nm", self.trust_radius_nm)
        _guard(
            bool(np.all(lo < hi)) and radius > 0.0, "bounds must be ordered, radius > 0"
        )
        object.__setattr__(self, "tau_min_nm", lo)
        object.__setattr__(self, "tau_max_nm", hi)
        object.__setattr__(self, "trust_radius_nm", radius)


@dataclass(frozen=True, slots=True)
class BindingConstraint:
    """One active constraint: box side per coordinate, index -1 for the radius."""

    index: int
    side: str
    clearance_nm: float

    def __post_init__(self) -> None:
        index = _strict_int("index", self.index, minimum=-1)
        clearance = _f64_scalar("clearance_nm", self.clearance_nm)
        _guard(clearance >= 0.0, "clearance_nm must be >= 0", clearance)
        _guard(
            self.side in ("lower", "upper", "trust_radius"),
            "side must be lower, upper or trust_radius",
            self.side,
        )
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "clearance_nm", clearance)


@dataclass(frozen=True, slots=True)
class StepAcceptanceResult:
    """Verdict of one rho-based trust-region step decision."""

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
    """Auditable outcome of the fixed-seed reduced-model determinism gate."""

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

    def recompute_targets_met(self, target: ImpactTargetSpec) -> bool:
        """Verifier seam: re-derive the verdict from the record, never trust it."""
        return check_impact_tolerances(self.impact, target)


def _collect_binding_constraints(
    theta_nm: np.ndarray, step_norm_nm: float, bounds: SplineTorqueBounds, tol_nm: float
) -> tuple[BindingConstraint, ...]:
    """Deterministically sorted constraints the candidate sits within tol of."""
    lo, hi = bounds.tau_min_nm, bounds.tau_max_nm
    hits: list[BindingConstraint] = []
    for side, i in box_bound_bindings(theta_nm, lo, hi, tol_nm):
        edge = lo[i] if side == "lower" else hi[i]
        hits.append(BindingConstraint(i, side, float(abs(theta_nm[i] - edge))))
    if trust_region_binding(step_norm_nm, bounds.trust_radius_nm, tol_nm):
        slack = max(0.0, bounds.trust_radius_nm - step_norm_nm)
        hits.append(BindingConstraint(-1, "trust_radius", slack))
    hits.sort(key=lambda b: (b.index, b.side))
    return tuple(hits)


def _require_inside_envelope(theta_nm: np.ndarray, bounds: SplineTorqueBounds) -> None:
    """Clipping an outside start would move farther than the trust radius."""
    inside = (theta_nm >= bounds.tau_min_nm) & (theta_nm <= bounds.tau_max_nm)
    _guard(bool(np.all(inside)), "current knots must lie inside the envelope")


def _ball_project(delta_nm: np.ndarray, radius_nm: float) -> np.ndarray:
    """Project onto the l2 ball, scaling by the peak so huge deltas cannot overflow."""
    peak = float(np.max(np.abs(delta_nm)))
    if peak == 0.0:
        return delta_nm
    unit = delta_nm / peak
    unit_norm = float(np.linalg.norm(unit))
    if peak * unit_norm <= radius_nm:
        return delta_nm
    return unit * (radius_nm / unit_norm)


def _project_and_clip(
    theta_nm: np.ndarray,
    delta_nm: np.ndarray,
    bounds: SplineTorqueBounds,
    tol_nm: float,
) -> tuple[np.ndarray, np.ndarray, float, tuple[BindingConstraint, ...]]:
    """Ball-project delta, add it to curr, clip to the envelope; inputs untouched."""
    _require_type("bounds", bounds, SplineTorqueBounds)
    curr = _f64_1d("theta_curr_nm", theta_nm)
    delta = _f64_1d("delta_theta_nm", delta_nm, size=curr.size)
    _require_inside_envelope(curr, bounds)
    scaled = _ball_project(delta, bounds.trust_radius_nm)
    cand = np.clip(curr + scaled, bounds.tau_min_nm, bounds.tau_max_nm)
    cand.setflags(write=False)
    step_norm = float(np.linalg.norm(cand - curr))
    return (
        curr,
        cand,
        step_norm,
        _collect_binding_constraints(cand, step_norm, bounds, tol_nm),
    )


def apply_spline_torque_perturbation(
    theta_nm: np.ndarray,
    delta_nm: np.ndarray,
    bounds: SplineTorqueBounds,
    binding_tol_nm: float = 1.0e-6,
) -> tuple[np.ndarray, float, tuple[BindingConstraint, ...]]:
    """Return (read-only theta_cand, realized step norm, sorted binding report)."""
    tol = _f64_scalar("binding_tol_nm", binding_tol_nm)
    _guard(tol >= 0.0, "binding_tol_nm must be >= 0", tol)
    _, cand, step_norm, binding = _project_and_clip(theta_nm, delta_nm, bounds, tol)
    lo, hi = bounds.tau_min_nm, bounds.tau_max_nm
    in_box = bool(np.all((cand >= lo - 1e-12) & (cand <= hi + 1e-12)))
    _guard(in_box, "candidate outside envelope")
    _guard(step_norm <= bounds.trust_radius_nm + 1e-12, "radius exceeded", step_norm)
    return cand, step_norm, binding


def evaluate_trust_region_step(
    theta_nm: np.ndarray,
    current_obj: float,
    candidate_obj: float,
    predicted_reduction: float,
    delta_nm: np.ndarray,
    bounds: SplineTorqueBounds,
    config: TrustRegionConfig,
) -> StepAcceptanceResult:
    """Accept/reject one step by rho; roll back or advance with the radius update."""
    _require_type("config", config, TrustRegionConfig)
    curr, cand, step_norm, binding = _project_and_clip(
        theta_nm, delta_nm, bounds, config.binding_tol_nm
    )
    f_curr = _f64_scalar("current_obj", current_obj)
    f_cand = _f64_scalar("candidate_obj", candidate_obj, finite=False)
    pred = _f64_scalar("predicted_reduction", predicted_reduction)
    _guard(pred > 0.0, "predicted_reduction must be > 0", pred)
    r_lo, r_hi = config.min_radius_nm, config.max_radius_nm
    radius = bounds.trust_radius_nm
    _guard(r_lo <= radius <= r_hi, "trust_radius_nm outside [min, max]", radius)
    improvement = f_curr - f_cand
    rho = improvement / pred
    accepted = math.isfinite(f_cand) and improvement > 0.0 and rho >= config.eta_accept
    floor_hit = False
    next_binding: tuple[BindingConstraint, ...] = ()
    if not accepted:
        shrunk = config.shrink_factor * radius
        floor_hit = shrunk < r_lo
        next_radius, decision = max(shrunk, r_lo), "REJECT_SHRINK"
        next_theta, next_obj, next_norm = curr, f_curr, 0.0
    elif rho > config.eta_expand and step_norm >= config.boundary_ratio * radius:
        next_radius, decision = (
            min(config.expand_factor * radius, r_hi),
            "ACCEPT_EXPAND",
        )
        next_theta, next_obj, next_norm, next_binding = cand, f_cand, step_norm, binding
    else:
        next_radius, decision = radius, "ACCEPT_KEEP"
        next_theta, next_obj, next_norm, next_binding = cand, f_cand, step_norm, binding
    _guard(not accepted or next_obj < f_curr, "accepted step must reduce objective")
    _guard(r_lo <= next_radius <= r_hi, "radius update out of range", next_radius)
    return StepAcceptanceResult(
        accepted,
        decision,
        float(rho),
        float(next_radius),
        floor_hit,
        next_theta,
        float(next_obj),
        float(next_norm),
        next_binding,
    )


def check_impact_tolerances(measured: ImpactMetrics, target: ImpactTargetSpec) -> bool:
    """True iff delivery sits within the (non-widening) spec tolerances."""
    _require_type("measured", measured, ImpactMetrics)
    _require_type("target", target, ImpactTargetSpec)
    face_ok = abs(measured.face_deg - target.face_deg) <= target.face_atol_deg
    path_ok = abs(measured.path_deg - target.path_deg) <= target.path_atol_deg
    aoa_ok = abs(measured.aoa_deg - target.aoa_deg) <= target.aoa_atol_deg
    spd_ok = (
        abs(measured.club_speed_mps - target.matched_speed_mps) <= target.speed_atol_mps
    )
    return bool(face_ok and path_ok and aoa_ok and spd_ok)


def _ztcf_rollout() -> np.ndarray:
    """Drift a_ZTCF over the horizon (control input removed)."""
    return np.outer(_DRIFT_SHAPE, _CHANNEL_SCALE)


def _zvcf_rollout(theta_nm: np.ndarray) -> np.ndarray:
    """Control a_ZVCF = shape(t) * (B theta) over the horizon (drift removed)."""
    return np.outer(_CONTROL_SHAPE, _SENSITIVITY @ theta_nm)


def _full_rollout(theta_nm: np.ndarray) -> np.ndarray:
    """Full a_full, stepped with drift and applied torque together per sample.

    Deliberately does not reuse the ZTCF/ZVCF rollouts, so the closure check
    compares two separate formulations.
    """
    rows = [
        _CHANNEL_SCALE * drift + _SENSITIVITY @ (shape * theta_nm)
        for drift, shape in zip(_DRIFT_SHAPE, _CONTROL_SHAPE, strict=True)
    ]
    return np.stack(rows)


def _decomposition_closure_err(theta_nm: np.ndarray) -> float:
    """#14497 gate: return the closure error, raising if the contract is broken."""
    split = _ztcf_rollout() + _zvcf_rollout(theta_nm)
    closure = float(np.max(np.abs(split - _full_rollout(theta_nm))))
    zvcf_zero = _zvcf_rollout(np.zeros(_N_DIM, dtype=np.float64))
    zero_ok = float(np.max(np.abs(zvcf_zero))) <= 1.0e-15
    _guard(closure <= 1.0e-12 and zero_ok, "#14497 ZTCF/ZVCF closure violated", closure)
    return closure


def _objective_and_grad(
    theta_nm: np.ndarray, target_vec: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Half-squared delivery error, gradient, impact and analytic Jacobian."""
    lin = _SENSITIVITY @ theta_nm
    impact = _BASELINE_IMPACT + lin + _NONLINEARITY * np.tanh(lin)
    resid = impact - target_vec
    gain = 1.0 + _NONLINEARITY * (1.0 - np.tanh(lin) ** 2)
    jac = _SENSITIVITY * gain[:, None]
    return 0.5 * float(resid @ resid), jac.T @ resid, impact, jac


def run_reduced_model_determinism_gate(
    theta0_nm: np.ndarray,
    bounds: SplineTorqueBounds,
    target: ImpactTargetSpec,
    seed: int,
    max_iterations: int = 60,
) -> ReducedModelRegressionResult:
    """Self-contained fixed-seed trust-region solve; bit-identical across reruns."""
    theta = _f64_1d("theta0_nm", theta0_nm, size=_N_DIM)
    sd = _strict_int("seed", seed, minimum=0)
    it_max = _strict_int("max_iterations", max_iterations, minimum=1)
    _require_type("target", target, ImpactTargetSpec)
    _require_type("bounds", bounds, SplineTorqueBounds)
    _guard(bounds.tau_min_nm.size == _N_DIM, "reduced model needs 4-D bounds")
    _require_inside_envelope(theta, bounds)
    rng = np.random.Generator(np.random.PCG64(sd))
    config = TrustRegionConfig()
    vals = (target.face_deg, target.path_deg, target.aoa_deg, target.matched_speed_mps)
    tvec = np.array(vals, dtype=np.float64)
    theta_cur = np.array(theta, dtype=np.float64)
    f, grad, impact, jac = _objective_and_grad(theta_cur, tvec)
    history: list[float] = [f]
    bindings: tuple[BindingConstraint, ...] = ()
    radius, iterations_done = bounds.trust_radius_nm, 0
    for _ in range(it_max):
        if float(np.max(np.abs(grad))) <= _STOP_TOL:
            break
        iterations_done += 1
        step = np.linalg.solve(jac.T @ jac + 1.0e-3 * np.eye(_N_DIM), -grad)
        step = step + rng.normal(scale=1.0e-6, size=_N_DIM)
        live = SplineTorqueBounds(bounds.tau_min_nm, bounds.tau_max_nm, radius)
        _, cand_theta, _, _ = _project_and_clip(
            theta_cur, step, live, config.binding_tol_nm
        )
        f_cand, grad_cand, impact_cand, jac_cand = _objective_and_grad(cand_theta, tvec)
        pred = float(-grad @ (cand_theta - theta_cur))
        if pred <= 0.0:
            radius = max(config.shrink_factor * radius, config.min_radius_nm)
            continue
        res = evaluate_trust_region_step(theta_cur, f, f_cand, pred, step, live, config)
        radius = res.next_radius_nm
        if res.accepted:
            theta_cur = np.array(res.next_theta_nm, dtype=np.float64)
            f, grad, impact, jac = f_cand, grad_cand, impact_cand, jac_cand
            history.append(f)
            bindings = res.binding_constraints
            if float(np.max(np.abs(impact - tvec))) <= _STOP_TOL:
                break
    metrics = ImpactMetrics(
        float(impact[0]), float(impact[1]), float(impact[2]), float(impact[3])
    )
    met = check_impact_tolerances(metrics, target)
    closure = _decomposition_closure_err(theta_cur)
    _guard(met, "gate must reach the AC-03 ceilings", metrics)
    theta_opt = np.array(theta_cur, dtype=np.float64)
    theta_opt.setflags(write=False)
    return ReducedModelRegressionResult(
        met,
        iterations_done,
        sd,
        DECOMPOSITION_CONTRACT_14497,
        closure,
        theta_opt,
        metrics,
        met,
        bindings,
        tuple(history),
    )
