"""Deterministic trust-region impact target optimizer facade (SHOW-C3, #14559).

Two plants reach the same acceptance verdict (face, path, AoA and the speed hold,
with the deviation from the fit and every binding constraint reported):
:func:`optimize_impact_targets_in_trust_region` drives the analytic
:class:`ReducedSwingModel`, the deterministic regression harness, and
:func:`optimize_impact_targets_on_matched_swing` drives any injected matched
model -- the ``Rollout`` seam that
:func:`~src.shared.python.impact_optimization.full_body_rollout.make_full_body_rollout`
fills from a ``RolloutWindow``.  Acceptance line 1 of #14559 is scored on the
matched model, so the reduced path alone leaves it open.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from src.shared.python.contracts import ensure, require
from src.shared.python.impact_optimization.impact_target import ImpactTarget
from src.shared.python.impact_optimization.kinematic_binding import (
    KinematicBinding,
    binding_label,
    kinematic_binding,
    over_limit,
)
from src.shared.python.impact_optimization.physiological_envelope import (
    BINDING_UTILISATION_THRESHOLD,
    PhysiologicalEnvelope,
    validate_binding_threshold,
)
from src.shared.python.impact_optimization.spline_controls import SplineTorqueControl
from src.shared.python.impact_optimization.trajectory_optimiser import (
    ImpactTolerance,
    OptimiserConfig,
    Rollout,
    RolloutOutcome,
    face_to_path_deg,
    impact_errors_deg,
    solve_impact_trajectory,
    within_tolerance,
)
from src.shared.python.impact_optimization.trust_region import TrustRegion

_PENALTY_SCALE = 50.0
_RESTART_SCALE = 0.05
_Bounds4 = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
_DEF_SENS = (
    (0.20, -0.10, 0.15),
    (-0.10, 0.30, 0.05),
    (0.12, 0.04, -0.20),
    (0.30, 0.20, 0.10),
)


def _freeze(values: np.ndarray) -> np.ndarray:
    """Return a read-only float64 copy of ``values``."""
    arr = np.array(values, dtype=float, copy=True)
    arr.setflags(write=False)
    return arr


def _require_positive_finite(name: str, value: float) -> None:
    """Shared precondition: acceptance scalars are never zero, NaN or infinite."""
    require(math.isfinite(value) and value > 0.0, f"{name} must be positive", value)


def _default_baseline() -> np.ndarray:
    """Return the default 3-joint matched swing torque profile."""
    t = np.linspace(0.0, 0.4, 41)
    s = 60.0 * np.sin(math.pi * t / 0.4)
    return np.stack([s, 30.0 * t / 0.4, 20.0 + 0.0 * t], axis=1)


@dataclass
class _ReducedImpact:
    """Impact metrics produced by :class:`ReducedSwingModel`."""

    face_deg: float | None
    path_deg: float | None
    aoa_deg: float
    speed_mph: float
    strike_offset_x_m: float | None = 0.0
    strike_offset_y_m: float | None = 0.0


@dataclass(frozen=True, eq=False)
class ReducedSwingModel:
    """Deterministic smooth reduced swing plant parameterized by spline knots."""

    times_s: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 0.4, 41))
    knot_times_s: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 0.4, 5))
    baseline_torque_nm: np.ndarray = field(default_factory=_default_baseline)
    sensitivity_matrix: np.ndarray = field(default_factory=lambda: np.array(_DEF_SENS))
    baseline_impact: tuple[float, float, float, float] = (3.0, -4.0, 2.5, 100.0)
    nonlinearity: float = 0.05

    def __post_init__(self) -> None:
        """Validate dimensions, finiteness, and freeze arrays."""
        ts, kt = _freeze(self.times_s), _freeze(self.knot_times_s)
        base, sens = _freeze(self.baseline_torque_nm), _freeze(self.sensitivity_matrix)
        t_ok = ts.ndim == 1 and ts.size >= 2 and bool(np.all(np.isfinite(ts)))
        require(t_ok and bool(np.all(np.diff(ts) > 0.0)), "times_s invalid")
        b_ok = base.ndim == 2 and base.shape[0] == ts.size and base.shape[1] >= 1
        require(b_ok and bool(np.all(np.isfinite(base))), "baseline_torque_nm invalid")
        SplineTorqueControl(kt, base.shape[1])
        s_ok = sens.shape == (4, base.shape[1]) and bool(np.all(np.isfinite(sens)))
        require(s_ok, "sensitivity_matrix invalid", sens.shape)
        i_ok = len(self.baseline_impact) == 4 and all(
            math.isfinite(v) for v in self.baseline_impact
        )
        require(i_ok and math.isfinite(self.nonlinearity), "impact/nonlin invalid")
        for k, v in (
            ("times_s", ts),
            ("knot_times_s", kt),
            ("baseline_torque_nm", base),
            ("sensitivity_matrix", sens),
        ):
            object.__setattr__(self, k, v)

    @property
    def n_knots(self) -> int:
        """Number of spline knot times."""
        return int(self.knot_times_s.size)

    @property
    def n_joints(self) -> int:
        """Number of actuated joints."""
        return int(self.baseline_torque_nm.shape[1])

    @property
    def n_params(self) -> int:
        """Total flattened spline control parameter count."""
        return self.n_knots * self.n_joints

    def evaluate(
        self, controls: np.ndarray, envelope: PhysiologicalEnvelope | None = None
    ) -> RolloutOutcome:
        """Evaluate spline torque perturbations around the matched baseline."""
        arr = np.asarray(controls, dtype=float)
        require(bool(np.all(np.isfinite(arr))), "controls must be finite")
        ctrl = SplineTorqueControl(self.knot_times_s, self.n_joints)
        knots = arr if arr.shape == (self.n_knots, self.n_joints) else ctrl.unpack(arr)
        tau = self.baseline_torque_nm + ctrl.torque(knots, self.times_s)
        if envelope is not None:
            require(len(envelope.names) == self.n_joints, "envelope joint mismatch")
            tau = np.clip(
                tau, -envelope.tau_max_negative_nm, envelope.tau_max_positive_nm
            )
        dtau = tau - self.baseline_torque_nm
        integ = np.trapezoid(dtau, self.times_s, axis=0)
        mom = np.trapezoid(dtau * self.times_s[:, None], self.times_s, axis=0)
        b_f, b_p, b_a, b_s = self.baseline_impact
        f_lin = float(self.sensitivity_matrix[0] @ integ)
        imp = _ReducedImpact(
            face_deg=b_f + f_lin + self.nonlinearity * math.tanh(f_lin),
            path_deg=b_p + float(self.sensitivity_matrix[1] @ integ),
            aoa_deg=b_a + float(self.sensitivity_matrix[2] @ integ),
            speed_mph=b_s + float(self.sensitivity_matrix[3] @ mom),
        )
        traj = np.cumsum(tau, axis=0) * float(self.times_s[1] - self.times_s[0])
        return RolloutOutcome(impact=imp, torque_nm=tau, trajectory=traj)


@dataclass(frozen=True, eq=False)
class TrustRegionTargetSpec:
    """Configuration for trust-region bounded impact target optimization."""

    target: ImpactTarget = field(default_factory=ImpactTarget)
    tolerance: ImpactTolerance = field(default_factory=ImpactTolerance)
    speed_tol_mph: float = 1.0
    trust_radius: float = 50.0
    control_lower_bounds: np.ndarray | None = None
    control_upper_bounds: np.ndarray | None = None
    envelope: PhysiologicalEnvelope | None = None
    seed: int = 0
    max_nfev: int = 1000
    restarts: int = 0
    bound_tol: float = 1e-6
    binding_utilisation: float = BINDING_UTILISATION_THRESHOLD

    def __post_init__(self) -> None:
        """Validate tolerances, trust radius, solver counts, and bounds."""
        validate_binding_threshold(self.binding_utilisation)
        for name in ("speed_tol_mph", "trust_radius", "bound_tol"):
            _require_positive_finite(name, getattr(self, name))
        require(self.max_nfev >= 1, "max_nfev must be >= 1", self.max_nfev)
        require(self.restarts >= 0, "restarts must be >= 0", self.restarts)
        for attr in ("control_lower_bounds", "control_upper_bounds"):
            raw = getattr(self, attr)
            if raw is not None:
                arr = _freeze(raw)
                require(not np.any(np.isnan(arr)), f"{attr} contains NaN")
                object.__setattr__(self, attr, arr)


@dataclass(frozen=True, eq=False)
class TrustRegionTargetReport:
    """Auditable outcome of :func:`optimize_impact_targets_in_trust_region`."""

    optimized_controls: np.ndarray
    seed_controls: np.ndarray
    outcome: RolloutOutcome
    face_err_deg: float
    path_err_deg: float
    aoa_err_deg: float
    speed_err_mph: float
    face_to_path_deg: float
    deviation_from_fit_l2: float
    tolerances_met: bool
    binding_constraints: tuple[str, ...]
    max_envelope_utilisation: float
    solver_success: bool

    def __post_init__(self) -> None:
        """Freeze control arrays so reports remain immutable."""
        object.__setattr__(self, "optimized_controls", _freeze(self.optimized_controls))
        object.__setattr__(self, "seed_controls", _freeze(self.seed_controls))


def box_bound_bindings(
    values: np.ndarray, lower: np.ndarray, upper: np.ndarray, tol: float
) -> tuple[tuple[str, int], ...]:
    """SHOW-C3 box-binding definition: ``(side, i)`` within ``tol`` of a finite bound.

    The single classifier shared by :func:`_collect_bindings` and the
    target-deviation ledger (#14559 DRY).  Lower is reported before upper for each
    coordinate, in index order; infinite bounds never bind.
    """
    hits: list[tuple[str, int]] = []
    for i, v in enumerate(values):
        if np.isfinite(lower[i]) and v <= lower[i] + tol:
            hits.append(("lower", i))
        if np.isfinite(upper[i]) and v >= upper[i] - tol:
            hits.append(("upper", i))
    return tuple(hits)


def trust_region_binding(l2_dev: float, radius: float, tol: float) -> bool:
    """SHOW-C3 trust-region binding definition: ``l2_dev >= radius - tol``."""
    return bool(l2_dev >= radius - tol)


def _collect_bindings(
    x_fin: np.ndarray,
    out: RolloutOutcome,
    l2_dev: float,
    bnds: _Bounds4,
    cfg: TrustRegionTargetSpec,
) -> tuple[tuple[str, ...], float]:
    """Identify active trust-region, control, and envelope constraints."""
    c_lb, c_ub, e_lb, e_ub = bnds
    tol = cfg.bound_tol
    tr_hit = trust_region_binding(l2_dev, cfg.trust_radius, tol)
    hits = ["trust_region_radius"] if tr_hit else []
    hits += [f"control[{i}]:{s}" for s, i in box_bound_bindings(x_fin, c_lb, c_ub, tol)]
    max_util = 0.0
    if cfg.envelope is not None:
        env = cfg.envelope
        max_util = float(np.max([env.utilisation(r) for r in out.torque_nm]))
        nj = len(env.names)
        x2, l2, u2 = x_fin.reshape(-1, nj), e_lb.reshape(-1, nj), e_ub.reshape(-1, nj)
        for j, name in enumerate(env.names):
            col = out.torque_nm[:, j]
            n_lim = -float(env.tau_max_negative_nm[j]) * cfg.binding_utilisation
            p_lim = float(env.tau_max_positive_nm[j]) * cfg.binding_utilisation
            if np.any(x2[:, j] <= l2[:, j] + tol) or float(np.min(col)) <= n_lim:
                hits.append(f"envelope:{name}:lower")
            if np.any(x2[:, j] >= u2[:, j] + tol) or float(np.max(col)) >= p_lim:
                hits.append(f"envelope:{name}:upper")
    return tuple(dict.fromkeys(hits)), max_util


def _prepare_problem(
    model: ReducedSwingModel, seed: np.ndarray, cfg: TrustRegionTargetSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, _Bounds4]:
    """Validate seed controls and compute intersected bounds."""
    nk, nj, np_ = model.n_knots, model.n_joints, model.n_params
    s_arr = np.asarray(seed, dtype=float)
    require(s_arr.ndim in (1, 2), "seed_controls must be 1-D or 2-D", s_arr.shape)
    ok = s_arr.shape == (nk, nj) if s_arr.ndim == 2 else s_arr.size == np_
    require(ok and bool(np.all(np.isfinite(s_arr))), "seed_controls invalid")
    x0: np.ndarray = s_arr.ravel()
    c_bnds: list[np.ndarray] = []
    for bnd, fill in (
        (cfg.control_lower_bounds, -np.inf),
        (cfg.control_upper_bounds, np.inf),
    ):
        if bnd is None:
            c_bnds.append(np.full(np_, fill, dtype=float))
        else:
            b_ok = bnd.shape in ((nk, nj), (np_,))
            require(b_ok, "control bound shape mismatch", bnd.shape)
            c_bnds.append(bnd.ravel())
    c_lb, c_ub = c_bnds
    e_lb, e_ub = np.full(np_, -np.inf), np.full(np_, np.inf)
    if cfg.envelope is not None:
        env = cfg.envelope
        require(len(env.names) == nj, "envelope joint count mismatch")
        kt, ts, bs = model.knot_times_s, model.times_s, model.baseline_torque_nm
        b_k = np.stack([np.interp(kt, ts, bs[:, j]) for j in range(nj)], axis=1)
        e_lb = (-env.tau_max_negative_nm[None, :] - b_k).ravel()
        e_ub = (env.tau_max_positive_nm[None, :] - b_k).ravel()
    lb = np.maximum(x0 - cfg.trust_radius, np.maximum(c_lb, e_lb))
    ub = np.minimum(x0 + cfg.trust_radius, np.minimum(c_ub, e_ub))
    require(bool(np.all(lb <= ub)), "empty intersection of trust region and bounds")
    in_b = bool(np.all((x0 >= lb - 1e-12) & (x0 <= ub + 1e-12)))
    require(in_b, "seed_controls outside bounds")
    return s_arr, np.clip(x0, lb, ub), lb, ub, (c_lb, c_ub, e_lb, e_ub)


def optimize_impact_targets_in_trust_region(
    model: ReducedSwingModel,
    seed_controls: np.ndarray,
    spec: TrustRegionTargetSpec | None = None,
) -> TrustRegionTargetReport:
    """Optimize spline controls in a trust region to satisfy impact tolerances."""
    require(isinstance(model, ReducedSwingModel), "model must be ReducedSwingModel")
    cfg = spec or TrustRegionTargetSpec()
    s_arr, x0, lb, ub, raw_b = _prepare_problem(model, seed_controls, cfg)
    nk, nj = model.n_knots, model.n_joints
    s_knots = x0.reshape(nk, nj)
    s_imp = model.evaluate(s_knots, cfg.envelope).impact
    require(
        s_imp.face_deg is not None and s_imp.path_deg is not None,
        "seed impact must have observable face and path",
    )
    s_t = cfg.target.speed_mph
    tgt_spd = float(s_imp.speed_mph) if s_t is None else s_t
    tr = TrustRegion(s_knots, np.full(nj, float(nk)), cfg.trust_radius)
    w = cfg.target.weights
    w_sqrt = np.sqrt([w.face, w.path, w.aoa, w.speed])

    def residual(x: np.ndarray) -> np.ndarray:
        """Compute weighted impact errors, trust-region penalty, and damping."""
        knots = x.reshape(nk, nj)
        imp = model.evaluate(knots, cfg.envelope).impact
        fe, pe, ae = impact_errors_deg(imp, cfg.target)
        errs = w_sqrt * np.array([fe, pe, ae, float(imp.speed_mph) - tgt_spd])
        tr_p = _PENALTY_SCALE * max(0.0, -tr.slack(knots))
        return np.concatenate([errs, [tr_p], 1e-4 * (x - x0)])

    rng = np.random.default_rng(cfg.seed)
    starts = [x0]
    for _ in range(cfg.restarts):
        starts.append(
            np.clip(x0 + rng.normal(scale=_RESTART_SCALE, size=x0.shape), lb, ub)
        )
    sols = [
        least_squares(residual, s, bounds=(lb, ub), max_nfev=cfg.max_nfev)
        for s in starts
    ]
    best = min(sols, key=lambda r: float(r.cost))
    x_fin = np.asarray(best.x, dtype=float)
    raw_dev = tr.deviation(x_fin.reshape(nk, nj))
    if raw_dev > cfg.trust_radius:
        x_fin = x0 + (cfg.trust_radius / raw_dev) * (x_fin - x0)
    f_knots = x_fin.reshape(nk, nj)
    f_out = model.evaluate(f_knots, cfg.envelope)
    l2_dev = tr.deviation(f_knots)
    ensure(l2_dev <= cfg.trust_radius + 1e-9, "trust region radius exceeded", l2_dev)
    fe, pe, ae = impact_errors_deg(f_out.impact, cfg.target)
    se = float(f_out.impact.speed_mph - tgt_spd)
    tol_ok = within_tolerance(f_out.impact, cfg.target, cfg.tolerance)
    tol_ok = tol_ok and abs(se) <= cfg.speed_tol_mph
    bindings, max_util = _collect_bindings(x_fin, f_out, l2_dev, raw_b, cfg)
    ensure(max_util <= 1.0 + 1e-9, "physiological envelope exceeded", max_util)
    f2p = face_to_path_deg(f_out.impact)
    return TrustRegionTargetReport(
        x_fin.reshape(s_arr.shape),
        s_arr,
        f_out,
        fe,
        pe,
        ae,
        se,
        f2p,
        l2_dev,
        tol_ok,
        bindings,
        max_util,
        bool(best.success),
    )


@dataclass(frozen=True, eq=False)
class MatchedSwingAcceptanceSpec:
    """Settings for the #14559 verdict on a matched model (any ``Rollout``).

    ``trust_radius`` is in the rollout trajectory's own units (radians for the
    full-body window, N m of knot delta on the reduced plant), which is why it is
    not shared with :class:`TrustRegionTargetSpec`.  ``speed_mph=None`` on
    ``target`` holds speed at the matched swing's own value.
    """

    target: ImpactTarget = field(default_factory=ImpactTarget)
    tolerance: ImpactTolerance = field(default_factory=ImpactTolerance)
    speed_tol_mph: float = 1.0
    trust_radius: float = 0.5
    envelope: PhysiologicalEnvelope | None = None
    n_knots: int = 6
    seed: int = 0
    max_iterations: int = 100
    restarts: int = 0
    restart_scale_nm: float = 5.0
    binding_tol: float = 1e-6
    binding_utilisation: float = BINDING_UTILISATION_THRESHOLD

    def __post_init__(self) -> None:
        """Validate the acceptance scalars and the solver settings at once."""
        for name in ("speed_tol_mph", "trust_radius", "binding_tol"):
            _require_positive_finite(name, getattr(self, name))
        if self.envelope is not None:
            require(len(self.envelope.names) >= 1, "envelope has no controlled joints")
        # Solver scalars are validated once, by the solver's own config, so an
        # invalid setting fails here rather than after the first rollout.
        self.optimiser_config()

    def optimiser_config(self) -> OptimiserConfig:
        """Solver settings for :func:`solve_impact_trajectory`."""
        return OptimiserConfig(
            n_knots=self.n_knots,
            seed=self.seed,
            max_iterations=self.max_iterations,
            restarts=self.restarts,
            restart_scale_nm=self.restart_scale_nm,
            tolerance=self.tolerance,
            binding_utilisation=self.binding_utilisation,
        )


@dataclass(frozen=True, eq=False)
class MatchedSwingAcceptanceReport:
    """Auditable outcome of :func:`optimize_impact_targets_on_matched_swing`.

    ``deviation_from_fit`` is the trust-region deviation of the solved trajectory
    from the matched swing's own trajectory (not a control-vector norm), and
    ``binding_constraints`` names ``trust_region_radius``, every
    ``envelope:<joint>`` at its torque capacity, and every ``ROM:<joint>:<side>``
    or ``velocity:<joint>`` the solved swing reaches (acceptance line 2, #14559).
    A ROM or velocity breach is reported, never gated: ``tolerances_met`` scores
    acceptance line 1 only, because voiding a verdict on a kinematic breach is a
    tolerance ruling the owner has not made for this gate (D29 covers ladder
    rungs, not this verdict).  ``over_kinematic_limit`` states it in the receipt.
    """

    #: Every rung/verdict wording is limited to the joints the search controlled.
    SCOPE = "within the controlled subset"

    optimized_controls: np.ndarray
    seed_controls: np.ndarray
    outcome: RolloutOutcome
    face_err_deg: float
    path_err_deg: float
    aoa_err_deg: float
    speed_err_mph: float
    face_to_path_deg: float
    deviation_from_fit: float
    trust_radius: float
    tolerances_met: bool
    binding_constraints: tuple[str, ...]
    max_envelope_utilisation: float
    #: Copied from the solver's ``ImpactSolution.solver_success`` (the pre-shrink
    #: L-BFGS-B flag), not the verdict: ``tolerances_met`` is what the acceptance
    #: line scores (#14559).
    solver_success: bool
    #: ROM/rate limits the solved swing reaches, each with its peak and limit
    #: behind it (#14559 acceptance line 2).
    kinematic_bindings: tuple[KinematicBinding, ...] = ()
    #: Labels among ``kinematic_bindings`` whose limit is an assumed population
    #: prior rather than a cited value, so it never reads as miscalibration (D32).
    assumed_kinematic_bindings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Freeze the control arrays so an audited verdict cannot be rewritten."""
        object.__setattr__(self, "optimized_controls", _freeze(self.optimized_controls))
        object.__setattr__(self, "seed_controls", _freeze(self.seed_controls))
        labels = {binding_label(h) for h in self.kinematic_bindings}
        require(
            labels <= set(self.binding_constraints),
            "a kinematic binding is missing from binding_constraints",
            sorted(labels - set(self.binding_constraints)),
        )
        require(
            set(self.assumed_kinematic_bindings) <= labels,
            "assumed_kinematic_bindings must label a collected binding",
            sorted(set(self.assumed_kinematic_bindings) - labels),
        )

    @property
    def over_kinematic_limit(self) -> bool:
        """True when the accepted swing exceeds a ROM or velocity limit (D29)."""
        return over_limit(self.kinematic_bindings)

    def to_summary(self) -> dict[str, Any]:
        """JSON verdict for the real-run report (arrays stay out of it)."""
        return {
            "scope": self.SCOPE,
            "tolerances_met": bool(self.tolerances_met),
            "solver_success": bool(self.solver_success),
            "face_error_deg": float(self.face_err_deg),
            "path_error_deg": float(self.path_err_deg),
            "aoa_error_deg": float(self.aoa_err_deg),
            "speed_error_mph": float(self.speed_err_mph),
            "face_to_path_deg": float(self.face_to_path_deg),
            "achieved_speed_mph": float(self.outcome.speed_mph),
            "deviation_from_fit": float(self.deviation_from_fit),
            "trust_radius": float(self.trust_radius),
            "max_envelope_utilisation": float(self.max_envelope_utilisation),
            "binding_constraints": list(self.binding_constraints),
            "over_kinematic_limit": bool(self.over_kinematic_limit),
            "assumed_kinematic_bindings": list(self.assumed_kinematic_bindings),
            "kinematic_bindings": [
                {
                    "joint": h.joint,
                    "kind": h.kind,
                    "side": h.side,
                    "peak": float(h.peak),
                    "limit": float(h.limit),
                    "utilisation": float(h.utilisation),
                }
                for h in self.kinematic_bindings
            ],
        }


def _matched_bindings(
    sol: Any,
    spec: MatchedSwingAcceptanceSpec,
    kin: tuple[KinematicBinding, ...],
) -> tuple[str, ...]:
    """Trust-region, torque-envelope and kinematic limits the solution sits on."""
    hits = []
    if sol.deviation_from_fit >= spec.trust_radius - spec.binding_tol:
        hits.append("trust_region_radius")
    hits.extend(f"envelope:{name}" for name in sol.binding_joints)
    hits.extend(binding_label(h) for h in kin)
    return tuple(dict.fromkeys(hits))


def _kinematic_evidence(
    envelope: PhysiologicalEnvelope, times: np.ndarray, trajectory: np.ndarray
) -> tuple[tuple[KinematicBinding, ...], tuple[str, ...]]:
    """ROM/rate bindings of the solved swing and which rest on an assumed prior."""
    hits = kinematic_binding(trajectory, times, envelope, degrees=False)
    assumed = tuple(
        binding_label(h)
        for h in hits
        if envelope.limit_is_assumed(h.joint, h.kind, h.side)
    )  # fmt: skip
    return hits, assumed


def optimize_impact_targets_on_matched_swing(
    rollout: Rollout,
    baseline_torque_nm: np.ndarray,
    times_s: np.ndarray,
    spec: MatchedSwingAcceptanceSpec,
) -> MatchedSwingAcceptanceReport:
    """Score SHOW-C3 acceptance (#14559) on the matched model itself.

    The search is the production one (:func:`solve_impact_trajectory`), so a
    reduced-plant regression and a matched-model run cannot drift apart.  The
    verdict reports its deviation from the fit and every limit the solved swing
    reaches -- torque capacity, trust radius, range of motion and joint rate --
    because acceptance line 2 is about what bound the answer, not only about the
    answer.  A kinematic breach is named in the receipt and does not by itself
    flip ``tolerances_met``, which scores acceptance line 1 (see the report).
    """
    require(callable(rollout), "rollout must be callable")
    envelope = spec.envelope
    require(
        envelope is not None,
        "matched-model acceptance needs the physiological envelope",
    )
    base = np.asarray(baseline_torque_nm, dtype=float)
    require(base.ndim == 2, "baseline_torque_nm must be (T, n_joints)", base.shape)
    assert envelope is not None  # narrowing for mypy
    require(
        len(envelope.names) == base.shape[1],
        "envelope must cover exactly the controlled joints",
        (len(envelope.names), base.shape[1]),
    )
    times = np.asarray(times_s, dtype=float)
    require(
        times.ndim == 1 and times.size >= 2,
        "the ROM/velocity binding check needs at least two samples",
        times.shape,
    )
    # The search clips to the envelope; a fit outside it would be scored from a
    # different swing than the one the trust region is centred on.
    envelope.require_inside(base)
    seed = rollout(base)
    require(
        seed.impact.face_deg is not None and seed.impact.path_deg is not None,
        "matched swing must have observable face and path",
    )
    named_speed = spec.target.speed_mph
    tgt_speed = float(seed.impact.speed_mph) if named_speed is None else named_speed
    target = replace(spec.target, speed_mph=tgt_speed)
    trust = TrustRegion(seed.trajectory, np.ones(base.shape[1]), spec.trust_radius)
    sol = solve_impact_trajectory(
        rollout, base, times, target, envelope, trust, spec.optimiser_config()
    )
    fe, pe, ae = impact_errors_deg(sol.outcome.impact, spec.target)
    se = sol.achieved_speed_mph - tgt_speed
    ensure(math.isfinite(se), "achieved speed must be finite", se)
    kin, assumed = _kinematic_evidence(envelope, times, sol.outcome.trajectory)
    return MatchedSwingAcceptanceReport(
        optimized_controls=sol.knots,
        seed_controls=np.zeros_like(sol.knots),
        outcome=sol.outcome,
        face_err_deg=fe,
        path_err_deg=pe,
        aoa_err_deg=ae,
        speed_err_mph=se,
        face_to_path_deg=sol.face_to_path_deg,
        deviation_from_fit=float(sol.deviation_from_fit),
        trust_radius=spec.trust_radius,
        tolerances_met=bool(
            within_tolerance(sol.outcome.impact, spec.target, spec.tolerance)
            and abs(se) <= spec.speed_tol_mph
        ),
        binding_constraints=_matched_bindings(sol, spec, kin),
        max_envelope_utilisation=float(sol.max_utilisation),
        solver_success=bool(sol.solver_success),
        kinematic_bindings=kin,
        assumed_kinematic_bindings=assumed,
    )
