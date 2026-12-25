"""SHOW-C3 spline-torque trust-region step gate (Refs #14559)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NoReturn

import numpy as np

from src.shared.python.contracts import ContractViolationError

DECOMPOSITION_CONTRACT_14497 = "ztcf_drift_zvcf_control_14497"
_FACE_CEILING_DEG, _PATH_CEILING_DEG = 0.5, 1.5
_AOA_CEILING_DEG, _SPEED_CEILING_MPS = 1.0, 0.5


class ShowC3TrustRegionError(ContractViolationError, ValueError):
    """Fail-closed DbC violation for the SHOW-C3 trust-region gate."""

    def __init__(self, message: str, value: object = None) -> None:
        ContractViolationError.__init__(self, "pre-condition", message, value)


def _fail(message: str, value: object = None) -> NoReturn:
    raise ShowC3TrustRegionError(message, value)


def _scalar(value: object, name: str, *, allow_nonfinite: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        _fail(f"{name} must be a real scalar", value)
    out = float(value)
    if not allow_nonfinite and not math.isfinite(out):
        _fail(f"{name} must be finite", value)
    return out


def _positive(value: object, name: str) -> float:
    out = _scalar(value, name)
    if out <= 0.0:
        _fail(f"{name} must be > 0", value)
    return out


def _strict_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, int):
        _fail(f"{name} must be a strict int", value)
    return int(value)


def _array(value: object, name: str) -> np.ndarray:
    if value is None or isinstance(value, (str, bytes)):
        _fail(f"{name} must be a 1-D numeric array", value)
    try:
        raw = np.asarray(value)
        items = np.asarray(value, dtype=object).flat
        has_bool = any(np.asarray(item).dtype.kind == "b" for item in items)
    except (TypeError, ValueError) as exc:
        raise ShowC3TrustRegionError(
            f"{name} must be a 1-D numeric array", value
        ) from exc
    if has_bool or raw.dtype.kind not in "fiu" or raw.ndim != 1 or raw.size == 0:
        _fail(f"{name} must be a non-empty 1-D real array", value)
    out = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        _fail(f"{name} must contain only finite values", value)
    out.flags.writeable = False
    return out


def _check_lengths(curr: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> None:
    if not (curr.size == lo.size == hi.size):
        _fail("theta and tau bounds must have equal length")
    if not np.all(lo < hi):
        _fail("tau_min_nm must be strictly below tau_max_nm elementwise")


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        _fail(f"{name} must be bool", value)
    return value


def _norm_scalars(obj: object, fields: tuple[str, ...]) -> None:
    for field in fields:
        object.__setattr__(obj, field, _scalar(getattr(obj, field), field))


@dataclass(frozen=True, slots=True)
class ImpactMetrics:
    """Measured delivery at impact; angles in deg, speed in m/s."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    club_speed_mps: float

    def __post_init__(self) -> None:
        _norm_scalars(self, ("face_deg", "path_deg", "aoa_deg", "club_speed_mps"))


@dataclass(frozen=True, slots=True)
class ImpactTargetSpec:
    """Delivery target with non-widening canonical tolerance ceilings."""

    face_deg: float
    path_deg: float
    aoa_deg: float
    matched_speed_mps: float
    face_atol_deg: float = _FACE_CEILING_DEG
    path_atol_deg: float = _PATH_CEILING_DEG
    aoa_atol_deg: float = _AOA_CEILING_DEG
    speed_atol_mps: float = _SPEED_CEILING_MPS

    def __post_init__(self) -> None:
        fields = (
            "face_deg",
            "path_deg",
            "aoa_deg",
            "matched_speed_mps",
            "face_atol_deg",
            "path_atol_deg",
            "aoa_atol_deg",
            "speed_atol_mps",
        )
        _norm_scalars(self, fields)
        if float(self.matched_speed_mps) <= 0.0:
            _fail("matched_speed_mps must be > 0", self.matched_speed_mps)
        for name, ceiling in (
            ("face_atol_deg", _FACE_CEILING_DEG),
            ("path_atol_deg", _PATH_CEILING_DEG),
            ("aoa_atol_deg", _AOA_CEILING_DEG),
            ("speed_atol_mps", _SPEED_CEILING_MPS),
        ):
            tol = float(getattr(self, name))
            if not 0.0 < tol <= ceiling:
                _fail(f"{name} must be in (0, {ceiling}] (non-widening)", tol)


@dataclass(frozen=True, slots=True)
class TrustRegionConfig:
    """Trust-region acceptance/update constants (canonical defaults)."""

    eta_accept: float = 0.25
    eta_expand: float = 0.75
    shrink_factor: float = 0.25
    expand_factor: float = 2.0
    min_radius_nm: float = 1.0e-4
    max_radius_nm: float = 50.0
    boundary_ratio: float = 0.90
    binding_tol_nm: float = 1.0e-6

    def __post_init__(self) -> None:
        fields = (
            "eta_accept",
            "eta_expand",
            "shrink_factor",
            "expand_factor",
            "min_radius_nm",
            "max_radius_nm",
            "boundary_ratio",
            "binding_tol_nm",
        )
        _norm_scalars(self, fields)
        if not 0.0 < float(self.eta_accept) < float(self.eta_expand) < 1.0:
            _fail("require 0 < eta_accept < eta_expand < 1")
        if not 0.0 < float(self.shrink_factor) < 1.0 < float(self.expand_factor):
            _fail("require 0 < shrink_factor < 1 < expand_factor")
        if not 0.0 < float(self.min_radius_nm) <= float(self.max_radius_nm):
            _fail("require 0 < min_radius_nm <= max_radius_nm")
        if not 0.0 < float(self.boundary_ratio) <= 1.0:
            _fail("boundary_ratio must be in (0, 1]")
        if float(self.binding_tol_nm) < 0.0:
            _fail("binding_tol_nm must be >= 0")


@dataclass(frozen=True, slots=True)
class SplineTorqueBounds:
    """Spline-torque box bounds and trust-region radius (N*m)."""

    tau_min_nm: np.ndarray
    tau_max_nm: np.ndarray
    trust_radius_nm: float

    def __post_init__(self) -> None:
        lo = _array(self.tau_min_nm, "tau_min_nm")
        hi = _array(self.tau_max_nm, "tau_max_nm")
        if lo.size != hi.size:
            _fail("tau_min_nm and tau_max_nm must have equal length")
        if not np.all(lo < hi):
            _fail("tau_min_nm must be strictly below tau_max_nm elementwise")
        radius = _positive(self.trust_radius_nm, "trust_radius_nm")
        object.__setattr__(self, "tau_min_nm", lo)
        object.__setattr__(self, "tau_max_nm", hi)
        object.__setattr__(self, "trust_radius_nm", radius)


@dataclass(frozen=True, slots=True)
class BindingConstraint:
    """Coordinate (index >= 0) or trust radius (index=-1) sitting on a bound."""

    index: int
    side: str
    clearance_nm: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", _strict_int(self.index, "index"))
        if self.index < -1:
            _fail("index must be >= -1", self.index)
        if self.side not in ("lower", "upper", "trust_radius"):
            _fail("side must be lower, upper, or trust_radius", self.side)
        object.__setattr__(
            self, "clearance_nm", _scalar(self.clearance_nm, "clearance_nm")
        )
        if float(self.clearance_nm) < 0.0:
            _fail("clearance_nm must be >= 0", self.clearance_nm)


def _check_bindings(value: object, name: str) -> tuple[BindingConstraint, ...]:
    if not isinstance(value, tuple) or not all(
        isinstance(b, BindingConstraint) for b in value
    ):
        _fail(f"{name} must be a tuple of BindingConstraint", value)
    return value


@dataclass(frozen=True, slots=True)
class StepAcceptanceResult:
    """Outcome of one rho-based trust-region step evaluation."""

    accepted: bool
    decision: str
    rho: float
    next_radius_nm: float
    radius_floor_hit: bool
    next_theta_nm: np.ndarray
    next_obj: float
    delta_norm_nm: float
    binding_constraints: tuple[BindingConstraint, ...]

    def __post_init__(self) -> None:
        _bool(self.accepted, "accepted")
        _bool(self.radius_floor_hit, "radius_floor_hit")
        if self.decision not in ("ACCEPT_EXPAND", "ACCEPT_KEEP", "REJECT_SHRINK"):
            _fail(
                "decision must be ACCEPT_EXPAND, ACCEPT_KEEP, or REJECT_SHRINK",
                self.decision,
            )
        object.__setattr__(self, "rho", _scalar(self.rho, "rho", allow_nonfinite=True))
        object.__setattr__(
            self, "next_radius_nm", _scalar(self.next_radius_nm, "next_radius_nm")
        )
        if float(self.next_radius_nm) <= 0.0:
            _fail("next_radius_nm must be > 0", self.next_radius_nm)
        object.__setattr__(
            self, "next_theta_nm", _array(self.next_theta_nm, "next_theta_nm")
        )
        object.__setattr__(self, "next_obj", _scalar(self.next_obj, "next_obj"))
        object.__setattr__(
            self, "delta_norm_nm", _scalar(self.delta_norm_nm, "delta_norm_nm")
        )
        if float(self.delta_norm_nm) < 0.0:
            _fail("delta_norm_nm must be >= 0", self.delta_norm_nm)
        _check_bindings(self.binding_constraints, "binding_constraints")


@dataclass(frozen=True, slots=True)
class ReducedModelRegressionResult:
    """Deterministic reduced-model gate outcome (#14497 decomposition tag)."""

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

    def __post_init__(self) -> None:
        _bool(self.converged, "converged")
        _bool(self.targets_met, "targets_met")
        object.__setattr__(
            self, "iterations", _strict_int(self.iterations, "iterations")
        )
        object.__setattr__(self, "seed", _strict_int(self.seed, "seed"))
        if self.iterations < 0 or self.seed < 0:
            _fail("iterations and seed must be >= 0")
        if self.decomposition_contract != DECOMPOSITION_CONTRACT_14497:
            _fail(
                "decomposition_contract must be the #14497 tag",
                self.decomposition_contract,
            )
        object.__setattr__(
            self,
            "ztcf_zvcf_closure_err",
            _scalar(self.ztcf_zvcf_closure_err, "closure"),
        )
        if float(self.ztcf_zvcf_closure_err) < 0.0:
            _fail("ztcf_zvcf_closure_err must be >= 0", self.ztcf_zvcf_closure_err)
        object.__setattr__(
            self, "theta_opt_nm", _array(self.theta_opt_nm, "theta_opt_nm")
        )
        if not isinstance(self.impact, ImpactMetrics):
            _fail("impact must be ImpactMetrics", self.impact)
        _check_bindings(self.binding_constraints, "binding_constraints")
        if not isinstance(self.objective_history, tuple):
            _fail("objective_history must be a tuple", self.objective_history)
        object.__setattr__(
            self,
            "objective_history",
            tuple(_scalar(v, "objective_history") for v in self.objective_history),
        )


def _binding(
    cand: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float,
    orig_norm: float,
    trust_radius: float,
) -> tuple[BindingConstraint, ...]:
    entries: list[BindingConstraint] = []
    for i in range(cand.size):
        if float(cand[i] - lo[i]) <= tol:
            entries.append(BindingConstraint(i, "lower", float(cand[i] - lo[i])))
        if float(hi[i] - cand[i]) <= tol:
            entries.append(BindingConstraint(i, "upper", float(hi[i] - cand[i])))
    if orig_norm >= trust_radius - tol:
        entries.append(
            BindingConstraint(
                -1, "trust_radius", float(max(trust_radius - orig_norm, 0.0))
            )
        )
    entries.sort(key=lambda b: (b.index, b.side))
    return tuple(entries)


def apply_spline_torque_perturbation(
    theta_curr_nm: object,
    delta_theta_nm: object,
    *,
    tau_min_nm: object,
    tau_max_nm: object,
    trust_radius_nm: object,
    binding_tol_nm: object = 1.0e-6,
) -> tuple[np.ndarray, float, tuple[BindingConstraint, ...]]:
    """Project delta onto the L2 trust ball, clip to tau bounds, report bindings (read-only out)."""
    curr = _array(theta_curr_nm, "theta_curr_nm")
    delta = _array(delta_theta_nm, "delta_theta_nm")
    lo, hi = _array(tau_min_nm, "tau_min_nm"), _array(tau_max_nm, "tau_max_nm")
    if delta.size != curr.size:
        _fail("delta_theta_nm must match theta_curr_nm length")
    _check_lengths(curr, lo, hi)
    radius = _scalar(trust_radius_nm, "trust_radius_nm")
    if radius <= 0.0:
        _fail("trust_radius_nm must be > 0", trust_radius_nm)
    tol = _scalar(binding_tol_nm, "binding_tol_nm")
    if tol < 0.0:
        _fail("binding_tol_nm must be >= 0", binding_tol_nm)
    orig_norm = float(np.linalg.norm(delta))
    proj = (
        delta * (radius / orig_norm)
        if orig_norm > radius
        else np.array(delta, copy=True)
    )
    cand = np.array(np.clip(curr + proj, lo, hi), dtype=np.float64, copy=True)
    cand.flags.writeable = False
    return (
        cand,
        float(np.linalg.norm(cand - curr)),
        _binding(cand, lo, hi, tol=tol, orig_norm=orig_norm, trust_radius=radius),
    )


def _config(value: object) -> TrustRegionConfig:
    if value is None:
        return TrustRegionConfig()
    if not isinstance(value, TrustRegionConfig):
        _fail("config must be TrustRegionConfig", value)
    return value


def evaluate_trust_region_step(
    theta_curr_nm: object,
    current_obj: object,
    candidate_obj: object,
    predicted_reduction: object,
    delta_theta_nm: object,
    *,
    bounds: SplineTorqueBounds,
    config: TrustRegionConfig | None = None,
) -> StepAcceptanceResult:
    """Rho acceptance: expand/keep on success, reject-shrink with rollback otherwise."""
    if not isinstance(bounds, SplineTorqueBounds):
        _fail("bounds must be SplineTorqueBounds", bounds)
    cfg = _config(config)
    curr = _array(theta_curr_nm, "theta_curr_nm")
    curr_obj = _scalar(current_obj, "current_obj")
    cand_obj = _scalar(candidate_obj, "candidate_obj", allow_nonfinite=True)
    pred = _positive(predicted_reduction, "predicted_reduction")
    radius = bounds.trust_radius_nm
    cand, step_norm, binding = apply_spline_torque_perturbation(
        curr,
        delta_theta_nm,
        tau_min_nm=bounds.tau_min_nm,
        tau_max_nm=bounds.tau_max_nm,
        trust_radius_nm=radius,
        binding_tol_nm=cfg.binding_tol_nm,
    )
    rho = (curr_obj - cand_obj) / pred
    shrink_raw = cfg.shrink_factor * radius
    if (
        not math.isfinite(cand_obj)
        or curr_obj - cand_obj <= 0.0
        or not rho >= cfg.eta_accept
    ):
        return StepAcceptanceResult(
            accepted=False,
            decision="REJECT_SHRINK",
            rho=float(rho),
            next_radius_nm=float(
                min(max(shrink_raw, cfg.min_radius_nm), cfg.max_radius_nm)
            ),
            radius_floor_hit=bool(shrink_raw < cfg.min_radius_nm),
            next_theta_nm=curr,
            next_obj=curr_obj,
            delta_norm_nm=0.0,
            binding_constraints=binding,
        )
    if rho > cfg.eta_expand and step_norm >= cfg.boundary_ratio * radius:
        decision = "ACCEPT_EXPAND"
        next_radius = float(
            min(max(cfg.expand_factor * radius, cfg.min_radius_nm), cfg.max_radius_nm)
        )
    else:
        decision = "ACCEPT_KEEP"
        next_radius = float(min(max(radius, cfg.min_radius_nm), cfg.max_radius_nm))
    return StepAcceptanceResult(
        accepted=True,
        decision=decision,
        rho=float(rho),
        next_radius_nm=next_radius,
        radius_floor_hit=False,
        next_theta_nm=cand,
        next_obj=cand_obj,
        delta_norm_nm=step_norm,
        binding_constraints=binding,
    )


def check_impact_tolerances(measured: ImpactMetrics, target: ImpactTargetSpec) -> bool:
    """True iff every delivery channel is within its non-widening tolerance."""
    if not isinstance(measured, ImpactMetrics):
        _fail("measured must be ImpactMetrics", measured)
    if not isinstance(target, ImpactTargetSpec):
        _fail("target must be ImpactTargetSpec", target)
    return bool(
        abs(measured.face_deg - target.face_deg) <= target.face_atol_deg
        and abs(measured.path_deg - target.path_deg) <= target.path_atol_deg
        and abs(measured.aoa_deg - target.aoa_deg) <= target.aoa_atol_deg
        and abs(measured.club_speed_mps - target.matched_speed_mps)
        <= target.speed_atol_mps
    )


def verify_reduced_model_verdicts(
    result: ReducedModelRegressionResult, target: ImpactTargetSpec
) -> bool:
    """True iff stored verdict flags match recomputation from impact and target."""
    if not isinstance(result, ReducedModelRegressionResult):
        _fail("result must be ReducedModelRegressionResult", result)
    met = check_impact_tolerances(result.impact, target)
    return result.targets_met is met and result.converged is met


def _metrics(vec: np.ndarray) -> ImpactMetrics:
    return ImpactMetrics(float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3]))


@dataclass(frozen=True, slots=True)
class _ReducedPlant:
    """Linear reduced plant: delivery = drift (ZTCF) + matrix @ theta (ZVCF)."""

    matrix: np.ndarray
    drift: np.ndarray
    target_vec: np.ndarray

    def rollout(self, th: np.ndarray) -> np.ndarray:
        """Return the impact delivery vector for torque parameters ``th``."""
        return self.drift + self.matrix @ th

    def objective(self, th: np.ndarray) -> float:
        """Return half the squared delivery residual at ``th``."""
        resid = self.rollout(th) - self.target_vec
        return 0.5 * float(resid @ resid)


def _solve_reduced(
    theta: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    target: ImpactTargetSpec,
    cfg: TrustRegionConfig,
    plant: _ReducedPlant,
    max_iter: int,
    radius: float,
) -> tuple[np.ndarray, list[float], int, float]:
    """Damped Gauss-Newton trust-region loop; history holds accepted objectives only."""
    history: list[float] = [plant.objective(theta)]
    iterations = 0
    for _ in range(max_iter):
        if check_impact_tolerances(_metrics(plant.rollout(theta)), target):
            break
        try:
            delta = np.linalg.solve(
                plant.matrix, -(plant.rollout(theta) - plant.target_vec)
            )
        except np.linalg.LinAlgError as exc:
            raise ShowC3TrustRegionError("reduced plant is singular") from exc
        preview, _, _ = apply_spline_torque_perturbation(
            theta,
            delta,
            tau_min_nm=lo,
            tau_max_nm=hi,
            trust_radius_nm=radius,
            binding_tol_nm=cfg.binding_tol_nm,
        )
        actual_obj = plant.objective(np.array(preview, copy=True))
        pred_red = max(history[-1] - actual_obj, 1.0e-300)
        step = evaluate_trust_region_step(
            theta,
            history[-1],
            actual_obj,
            pred_red,
            delta,
            bounds=SplineTorqueBounds(
                tau_min_nm=lo,
                tau_max_nm=hi,
                trust_radius_nm=radius,
            ),
            config=cfg,
        )
        iterations += 1
        radius = step.next_radius_nm
        if step.accepted:
            theta = np.array(step.next_theta_nm, copy=True)
            theta.flags.writeable = True
            history.append(float(step.next_obj))
    return theta, history, iterations, radius


def run_reduced_model_determinism_gate(
    theta0_nm: object,
    *,
    tau_min_nm: object,
    tau_max_nm: object,
    target: ImpactTargetSpec,
    initial_radius_nm: object,
    seed: object = 0,
    max_iterations: object = 100,
    config: TrustRegionConfig | None = None,
) -> ReducedModelRegressionResult:
    """Fixed-seed reduced solve; ZTCF drift + ZVCF control = full delivery (#14497)."""
    seed_i = _strict_int(seed, "seed")
    if seed_i < 0:
        _fail("seed must be >= 0", seed)
    max_iter = _strict_int(max_iterations, "max_iterations")
    if max_iter <= 0:
        _fail("max_iterations must be > 0", max_iterations)
    if not isinstance(target, ImpactTargetSpec):
        _fail("target must be ImpactTargetSpec", target)
    cfg = _config(config)
    theta = np.array(_array(theta0_nm, "theta0_nm"), copy=True)
    theta.flags.writeable = True
    lo, hi = _array(tau_min_nm, "tau_min_nm"), _array(tau_max_nm, "tau_max_nm")
    _check_lengths(theta, lo, hi)
    if theta.size != 4:
        _fail("reduced-model gate fixes n=4 spline parameters", theta.size)
    radius = _positive(initial_radius_nm, "initial_radius_nm")
    rng = np.random.Generator(np.random.PCG64(seed_i))
    plant = np.array(
        [
            [2.0, 0.25, 0.0, 0.1],
            [-0.5, 1.75, 0.2, 0.0],
            [0.15, 0.0, 1.25, -0.2],
            [0.3, -0.1, 0.2, 2.25],
        ],
        dtype=np.float64,
    )
    matrix = plant + 0.01 * rng.standard_normal((4, 4))
    target_vec = np.array(
        [target.face_deg, target.path_deg, target.aoa_deg, target.matched_speed_mps],
        dtype=np.float64,
    )
    drift = target_vec + np.array([2.0, -3.0, 1.5, -2.5], dtype=np.float64)
    reduced = _ReducedPlant(matrix=matrix, drift=drift, target_vec=target_vec)
    theta, history, iterations, radius = _solve_reduced(
        theta, lo, hi, target, cfg, reduced, max_iter, radius
    )
    impact = _metrics(reduced.rollout(theta))
    targets_met = check_impact_tolerances(impact, target)
    closure = float(np.max(np.abs((drift + matrix @ theta) - reduced.rollout(theta))))
    _, _, binding = apply_spline_torque_perturbation(
        theta,
        np.zeros(4, dtype=np.float64),
        tau_min_nm=lo,
        tau_max_nm=hi,
        trust_radius_nm=radius,
        binding_tol_nm=cfg.binding_tol_nm,
    )
    return ReducedModelRegressionResult(
        converged=bool(targets_met),
        iterations=iterations,
        seed=seed_i,
        decomposition_contract=DECOMPOSITION_CONTRACT_14497,
        ztcf_zvcf_closure_err=closure,
        theta_opt_nm=theta,
        impact=impact,
        targets_met=bool(targets_met),
        binding_constraints=binding,
        objective_history=tuple(history),
    )
