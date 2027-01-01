"""Trust-region impact optimiser around the matched swing (SHOW-C3, #14559).

Searches spline torque corrections ``delta`` added to the matched torque
``tau0``: ``tau = clip(tau0 + spline(delta), envelope)``.  Zero ``delta`` *is*
the matched swing, so the search starts at the fit and the trust region keeps
it there.  Three things are guaranteed by construction rather than by
penalty alone:

* torque never exceeds the :class:`PhysiologicalEnvelope` (projection), so a
  binding limit is *reported*, never silently exceeded;
* the returned solution lies inside the :class:`TrustRegion` (the correction
  is scaled back along the ray to the matched swing if needed);
* the result is deterministic for a fixed ``seed`` (the seed only drives the
  optional restart perturbations; the default start is the matched swing).

The plant is injected as ``rollout(torque_nm) -> RolloutOutcome`` so the same
solver runs on a reduced analytic model (tests) and on the full-body forward
dynamics (the C3 adapter).

Design by Contract:
    Preconditions: baseline torque ``(T, n)`` matches ``times_s`` and the
    envelope; trust-region reference matches the rollout trajectory shape.
    Postconditions: ``max_utilisation <= 1`` and
    ``deviation_from_fit <= trust_region.radius`` for every returned solution.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src.shared.python.contracts import PreconditionError, ensure, require
from src.shared.python.impact_optimization.impact_target import (
    ImpactTarget,
    MeasuredImpact,
    _finite_float,
)
from src.shared.python.impact_optimization.physiological_envelope import (
    BINDING_UTILISATION_THRESHOLD,
    PhysiologicalEnvelope,
    validate_binding_threshold,
)
from src.shared.python.impact_optimization.spline_controls import SplineTorqueControl
from src.shared.python.impact_optimization.trust_region import TrustRegion


def _strict_int(name: str, value: Any, *, minimum: int) -> int:
    """Plain (numpy) integer >= ``minimum``; reject bool/float/str explicitly."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise PreconditionError(f"{name} must be an integer", value)
    out = int(value)
    if out < minimum:
        raise PreconditionError(f"{name} must be >= {minimum}", out)
    return out


def _float_array(name: str, value: Any) -> np.ndarray:
    """Real numeric array copy as float; reject bool/complex/str/object pre-coercion."""
    arr = np.asarray(value)
    if arr.dtype.kind not in "if":
        raise PreconditionError(f"{name} must be a real numeric array", arr.dtype.kind)
    return np.array(arr, dtype=float, copy=True)


@dataclass(frozen=True)
class ImpactTolerance:
    """Acceptance tolerances on |impact - target| (issue #14559)."""

    face_deg: float = 0.5
    path_deg: float = 1.5
    aoa_deg: float = 1.0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = _finite_float(f"tolerance {f.name}", getattr(self, f.name))
            if not value > 0.0:
                raise PreconditionError(
                    f"tolerance {f.name} must be positive and finite", value
                )
            object.__setattr__(self, f.name, value)


@dataclass(frozen=True)
class OptimiserConfig:
    """Solver settings. ``restarts`` extra starts use ``seed`` (default none)."""

    n_knots: int = 6
    seed: int = 0
    max_iterations: int = 100
    restarts: int = 0
    restart_scale_nm: float = 5.0
    trust_penalty_weight: float = 1.0e3
    tolerance: ImpactTolerance = ImpactTolerance()
    binding_utilisation: float = BINDING_UTILISATION_THRESHOLD

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "binding_utilisation",
            validate_binding_threshold(self.binding_utilisation),
        )
        object.__setattr__(
            self, "n_knots", _strict_int("n_knots", self.n_knots, minimum=2)
        )
        object.__setattr__(self, "seed", _strict_int("seed", self.seed, minimum=0))
        object.__setattr__(
            self,
            "max_iterations",
            _strict_int("max_iterations", self.max_iterations, minimum=1),
        )
        object.__setattr__(
            self, "restarts", _strict_int("restarts", self.restarts, minimum=0)
        )
        for name in ("restart_scale_nm", "trust_penalty_weight"):
            value = _finite_float(name, getattr(self, name))
            if value < 0.0:
                raise PreconditionError(
                    f"{name} must be non-negative and finite", value
                )
            object.__setattr__(self, name, value)
        if not isinstance(self.tolerance, ImpactTolerance):
            raise PreconditionError(
                "tolerance must be an ImpactTolerance", self.tolerance
            )


@dataclass(frozen=True)
class RolloutOutcome:
    """What one forward simulation returns."""

    impact: MeasuredImpact
    torque_nm: np.ndarray
    trajectory: np.ndarray

    @property
    def speed_mph(self) -> float:
        """Impact speed (delegates to ``impact`` to keep callers shallow)."""
        return float(self.impact.speed_mph)


Rollout = Callable[[np.ndarray], RolloutOutcome]


@dataclass(frozen=True, eq=False)
class ImpactSolution:
    """Optimised swing plus everything needed to audit it."""

    knots: np.ndarray
    outcome: RolloutOutcome
    deviation: float
    deviation_from_fit: float
    binding_joints: tuple[str, ...]
    max_utilisation: float
    envelope_limits_nm: np.ndarray
    tolerances_met: bool
    #: face - path (deg): sets curvature, so the 10:1 trade-off is auditable.
    face_to_path_deg: float = float("nan")
    #: measured minus target (deg); NaN when unobservable (#14561 per-step report).
    face_error_deg: float = float("nan")
    path_error_deg: float = float("nan")
    aoa_error_deg: float = float("nan")
    #: L-BFGS-B success of the lowest-cost start, read before the trust-region
    #: shrink, so a False here does not mean every start failed: another start
    #: may have converged at a higher cost. ``tolerances_met`` is the
    #: authoritative convergence check; this field exists so an acceptance
    #: verdict never presents an unconverged search as a solved one (#14559).
    solver_success: bool = True
    #: measured minus matched target speed (mph); NaN when speed unconstrained.
    speed_error_mph: float = float("nan")

    @property
    def achieved_speed_mph(self) -> float:
        """Impact speed of the solved swing (delegates to the outcome)."""
        return self.outcome.speed_mph

    @property
    def trajectory(self) -> np.ndarray:
        """Rollout joint angles of the solved swing (delegates to the outcome)."""
        return self.outcome.trajectory

    @property
    def torque_nm(self) -> np.ndarray:
        """Torque of the solved swing (delegates to the outcome)."""
        return self.outcome.torque_nm


def within_tolerance(
    impact: MeasuredImpact, target: ImpactTarget, tol: ImpactTolerance
) -> bool:
    """True when face, path and AoA errors are all inside ``tol`` (False if unobservable)."""
    if impact.face_deg is None or impact.path_deg is None:
        return False
    face, path, aoa = impact_errors_deg(impact, target)
    return bool(
        abs(face) <= tol.face_deg
        and abs(path) <= tol.path_deg
        and abs(aoa) <= tol.aoa_deg
    )


def face_to_path_deg(impact: MeasuredImpact) -> float:
    """face - path (deg); NaN when either is unobservable."""
    face, path = impact.face_deg, impact.path_deg
    if face is None or path is None:
        return math.nan
    return float(face - path)


def impact_errors_deg(
    impact: MeasuredImpact, target: ImpactTarget
) -> tuple[float, float, float]:
    """(face, path, AoA) error = measured - target in deg; NaN when unobservable."""
    face, path = impact.face_deg, impact.path_deg
    return (
        math.nan if face is None else float(face - target.face_deg),
        math.nan if path is None else float(path - target.path_deg),
        float(impact.aoa_deg - target.aoa_deg),
    )


def speed_error_mph(impact: MeasuredImpact, target: ImpactTarget) -> float:
    """Measured - target speed (mph); NaN when the target leaves speed free."""
    if target.speed_mph is None:
        return math.nan
    return float(impact.speed_mph) - float(target.speed_mph)


def _project(tau: np.ndarray, env: PhysiologicalEnvelope) -> np.ndarray:
    return np.clip(tau, -env.tau_max_negative_nm, env.tau_max_positive_nm)


def _shrink_to_trust_region(
    run: Callable[[np.ndarray], RolloutOutcome],
    trust_region: TrustRegion,
    knots: np.ndarray,
) -> np.ndarray:
    """Scale the correction toward the fit until it lies inside the radius."""
    if trust_region.deviation(run(knots).trajectory) <= trust_region.radius:
        return knots
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        inside = trust_region.deviation(run(mid * knots).trajectory)
        lo, hi = (mid, hi) if inside <= trust_region.radius else (lo, mid)
    return lo * knots


def _require_solver_types(
    rollout: Any, target: Any, envelope: Any, trust_region: Any, config: Any
) -> None:
    """Reject wrong-type collaborators before any array work or rollout."""
    if not callable(rollout):
        raise PreconditionError("rollout must be callable", type(rollout).__name__)
    if not isinstance(target, ImpactTarget):
        raise PreconditionError("target must be an ImpactTarget", type(target).__name__)
    if not isinstance(envelope, PhysiologicalEnvelope):
        raise PreconditionError(
            "envelope must be a PhysiologicalEnvelope", type(envelope).__name__
        )
    if not isinstance(trust_region, TrustRegion):
        raise PreconditionError(
            "trust_region must be a TrustRegion", type(trust_region).__name__
        )
    if config is not None and not isinstance(config, OptimiserConfig):
        raise PreconditionError(
            "config must be an OptimiserConfig", type(config).__name__
        )


def _baseline_series(
    baseline_torque_nm: Any, times_s: Any, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Validated float copies ``(baseline (T, n), times (T,))``."""
    base = _float_array("baseline_torque_nm", baseline_torque_nm)
    times = _float_array("times_s", times_s)
    require(
        times.ndim == 1 and times.size >= 2,
        "times_s must be 1-D with at least 2 samples",
        times.shape,
    )
    require(base.shape == (times.size, n), "baseline must be (T, n_joints)", base.shape)
    require(bool(np.all(np.isfinite(base))), "baseline must be finite")
    require(bool(np.all(np.isfinite(times))), "times_s must be finite")
    require(bool(np.all(np.diff(times) > 0.0)), "times_s must strictly increase", times)
    return base, times


def solve_impact_trajectory(
    rollout: Rollout,
    baseline_torque_nm: np.ndarray,
    times_s: np.ndarray,
    target: ImpactTarget,
    envelope: PhysiologicalEnvelope,
    trust_region: TrustRegion,
    config: OptimiserConfig | None = None,
    initial_knots: np.ndarray | None = None,
) -> ImpactSolution:
    """Minimise weighted impact deviation inside the trust region.

    ``initial_knots`` (``n_knots x n_joints``) warm-starts the search, e.g. from
    the previous speed in a continuation; default is the matched swing.
    """
    _require_solver_types(rollout, target, envelope, trust_region, config)
    cfg = config or OptimiserConfig()
    n = len(envelope.names)
    base, times = _baseline_series(baseline_torque_nm, times_s, n)
    ctrl = SplineTorqueControl(np.linspace(times[0], times[-1], cfg.n_knots), n)

    def run(p: np.ndarray) -> RolloutOutcome:
        tau = _project(base + ctrl.torque(ctrl.unpack(p), times), envelope)
        return rollout(tau)

    def cost(p: np.ndarray) -> float:
        out = run(p)
        pen = trust_region.penalty(out.trajectory)
        return target.deviation(out.impact) + cfg.trust_penalty_weight * pen

    rng = np.random.default_rng(cfg.seed)
    if initial_knots is None:
        x0_first = np.zeros(ctrl.n_params)
    else:
        k0 = _float_array("initial_knots", initial_knots)
        require(k0.shape == (cfg.n_knots, n), "initial_knots shape mismatch", k0.shape)
        require(bool(np.all(np.isfinite(k0))), "initial_knots must be finite")
        x0_first = k0.ravel()
    starts = [x0_first] + [
        rng.normal(scale=cfg.restart_scale_nm, size=ctrl.n_params)
        for _ in range(cfg.restarts)
    ]
    best_p, best_c = starts[0], np.inf
    best_ok = False
    for x0 in starts:
        res = minimize(
            cost,
            x0,
            method="L-BFGS-B",
            options={
                "maxiter": cfg.max_iterations,
                "eps": 1e-3,
                "ftol": 1e-14,
                "gtol": 1e-10,
            },
        )
        if res.fun < best_c:
            best_p, best_c = np.asarray(res.x, dtype=float), float(res.fun)
            best_ok = bool(res.success)

    # Guarantee the trust region: shrink the correction toward the fit.
    best_p = _shrink_to_trust_region(run, trust_region, best_p)

    out = run(best_p)
    util = envelope.peak_utilisation(out.torque_nm)
    binding = tuple(
        name
        for name, u in zip(envelope.names, util, strict=True)
        if u >= cfg.binding_utilisation
    )
    errors = impact_errors_deg(out.impact, target)
    sol = ImpactSolution(
        knots=ctrl.unpack(best_p),
        outcome=out,
        deviation=target.deviation(out.impact),
        deviation_from_fit=trust_region.deviation(out.trajectory),
        binding_joints=binding,
        max_utilisation=float(np.max(util)),
        envelope_limits_nm=np.array(envelope.tau_max_positive_nm),
        tolerances_met=within_tolerance(out.impact, target, cfg.tolerance),
        face_to_path_deg=face_to_path_deg(out.impact),
        face_error_deg=errors[0],
        path_error_deg=errors[1],
        aoa_error_deg=errors[2],
        solver_success=best_ok,
        speed_error_mph=speed_error_mph(out.impact, target),
    )
    ensure(sol.max_utilisation <= 1.0 + 1e-9, "envelope exceeded", sol.max_utilisation)
    ensure(
        sol.deviation_from_fit <= trust_region.radius * (1 + 1e-9),
        "left the trust region",
        sol.deviation_from_fit,
    )
    return sol
