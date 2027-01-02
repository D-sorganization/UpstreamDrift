"""SHOW-C3 (#14559): impact Jacobian and Levenberg-Marquardt damping calibration.

Finite-difference calibration of the weighted impact-residual Jacobian around
the matched swing, and the damping rule that keeps a Gauss-Newton step inside
the trust region.  The plant is injected as
``rollout(controls) -> RolloutOutcome`` so the same calibration runs on the
reduced analytic model (tests) and on the MuJoCo best-match window (the held
C3 run).

Design by Contract:
    Preconditions: finite 1-D controls, positive finite difference step and
    trust radius, matching bound shapes with ``lower <= upper``, and at least
    one observable impact metric at the baseline.
    Postconditions: ``||step|| <= trust_radius`` and the reported damping,
    gain ratio and condition number are finite and deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from src.shared.python.contracts import ensure, require
from src.shared.python.impact_optimization.impact_target import (
    ImpactTarget,
    MeasuredImpact,
)

if TYPE_CHECKING:
    from src.shared.python.impact_optimization.trajectory_optimiser import (
        RolloutOutcome,
    )

    Rollout = Callable[[np.ndarray], RolloutOutcome]
else:
    Rollout = Callable

METRIC_NAMES: tuple[str, str, str, str] = ("face", "path", "aoa", "speed")

_GAIN_LOW = 0.25
_GAIN_HIGH = 0.75
_DAMPING_UP = 4.0
_DAMPING_DOWN = 0.5
_DAMPING_MIN = 1e-12
_DAMPING_MAX = 1e12
_MARQUARDT_TAU = 1e-3
_BINDING_TOL = 1e-12


def impact_residual(impact: MeasuredImpact, target: ImpactTarget) -> np.ndarray:
    """Weighted (face, path, AoA, speed) residual; NaN where unobservable."""
    weights = target.weights
    face = (
        math.nan if impact.face_deg is None else float(impact.face_deg - target.face_deg)
    )
    path = (
        math.nan if impact.path_deg is None else float(impact.path_deg - target.path_deg)
    )
    aoa = float(impact.aoa_deg - target.aoa_deg)
    speed = (
        math.nan
        if target.speed_mph is None
        else float(impact.speed_mph - target.speed_mph)
    )
    values = np.array([face, path, aoa, speed])
    scales = np.sqrt(np.array([weights.face, weights.path, weights.aoa, weights.speed]))
    return scales * values


@dataclass(frozen=True)
class CalibrationSettings:
    """Finite-difference step, trust radius, damping seed and control bounds."""

    step_nm: float = 1.0
    trust_radius_nm: float = 5.0
    damping: float | None = None
    tau: float = _MARQUARDT_TAU
    lower_bounds: np.ndarray | None = None
    upper_bounds: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate the step, radius, damping and bound consistency."""
        for name in ("step_nm", "trust_radius_nm", "tau"):
            value = float(getattr(self, name))
            require(math.isfinite(value) and value > 0.0, f"{name} must be > 0", value)
        if self.damping is not None:
            require(
                math.isfinite(self.damping) and self.damping > 0.0,
                "damping must be > 0",
                self.damping,
            )
        for attr in ("lower_bounds", "upper_bounds"):
            raw = getattr(self, attr)
            if raw is not None:
                arr = np.array(raw, dtype=float, copy=True)
                require(not np.any(np.isnan(arr)), f"{attr} contains NaN")
                object.__setattr__(self, attr, arr)
        if self.lower_bounds is not None and self.upper_bounds is not None:
            require(
                self.lower_bounds.shape == self.upper_bounds.shape,
                "bound shape mismatch",
            )
            require(
                bool(np.all(self.lower_bounds <= self.upper_bounds)),
                "lower bound exceeds upper bound",
            )


@dataclass(frozen=True)
class ImpactCalibration:
    """Impact residual Jacobian at one control point."""

    controls: np.ndarray
    residual: np.ndarray
    matrix: np.ndarray
    steps: np.ndarray
    metric_names: tuple[str, ...] = METRIC_NAMES

    def __post_init__(self) -> None:
        """Validate shapes, finiteness and observability, then freeze arrays."""
        n = int(np.asarray(self.controls).size)
        require(np.asarray(self.controls).ndim == 1 and n > 0, "controls invalid")
        require(
            np.asarray(self.residual).shape == (len(self.metric_names),),
            "residual shape mismatch",
        )
        require(
            np.asarray(self.matrix).shape == (len(self.metric_names), n),
            "matrix shape mismatch",
        )
        require(np.asarray(self.steps).shape == (n,), "step shape mismatch")
        for name in ("controls", "residual", "matrix", "steps"):
            arr = np.array(getattr(self, name), dtype=float, copy=True)
            object.__setattr__(self, name, arr)
        require(bool(np.all(np.isfinite(self.controls))), "controls must be finite")
        require(bool(np.any(np.isfinite(self.residual))), "no observable metric")
        require(
            bool(np.all(np.isfinite(self.steps))) and bool(np.all(self.steps > 0.0)),
            "steps must be positive and finite",
        )
        require(bool(np.any(np.isfinite(self.matrix))), "no finite Jacobian entry")

    @property
    def observable(self) -> np.ndarray:
        """Boolean mask of metric rows finite at the baseline."""
        return np.isfinite(self.residual) & np.all(np.isfinite(self.matrix), axis=1)

    @property
    def column_scales(self) -> np.ndarray:
        """L2 norm of each Jacobian column over the observable rows."""
        block = np.where(self.observable[:, None], self.matrix, 0.0)
        return np.sqrt(np.sum(np.where(np.isfinite(block), block, 0.0) ** 2, axis=0))

    @property
    def active(self) -> np.ndarray:
        """Boolean mask of columns with a finite, nonzero sensitivity."""
        return np.any(np.isfinite(self.matrix), axis=0) & (self.column_scales > 0.0)

    @property
    def singular_values(self) -> np.ndarray:
        """Singular values of the observable, active Jacobian block."""
        block = self.matrix[np.ix_(self.observable, self.active)]
        if block.size == 0:
            return np.zeros(0)
        return np.linalg.svd(block, compute_uv=False)

    @property
    def condition_number(self) -> float:
        """Ratio of the largest to the smallest singular value."""
        values = self.singular_values
        if values.size == 0 or values[-1] <= 0.0:
            return math.inf
        return float(values[0] / values[-1])


def calibrate_impact_jacobian(
    run: Rollout,
    controls: np.ndarray,
    target: ImpactTarget,
    settings: CalibrationSettings | None = None,
) -> ImpactCalibration:
    """Central-difference Jacobian of the weighted impact residual.

    Perturbations are clipped to the control bounds; a blocked side falls back
    to a one-sided difference, and a fully blocked parameter fails closed.
    """
    cfg = settings or CalibrationSettings()
    point = np.array(controls, dtype=float, copy=True)
    require(point.ndim == 1 and point.size > 0, "controls must be 1-D", point.shape)
    require(bool(np.all(np.isfinite(point))), "controls must be finite")
    n = point.size
    lower = np.full(n, -math.inf) if cfg.lower_bounds is None else cfg.lower_bounds
    upper = np.full(n, math.inf) if cfg.upper_bounds is None else cfg.upper_bounds
    require(lower.shape == (n,) and upper.shape == (n,), "bound shape mismatch", n)
    require(
        bool(np.all(lower <= point)) and bool(np.all(point <= upper)),
        "controls outside bounds",
    )

    def residual_at(candidate: np.ndarray) -> np.ndarray:
        return impact_residual(run(candidate).impact, target)

    baseline = residual_at(point)
    require(
        bool(np.any(np.isfinite(baseline))),
        "no observable impact metric at baseline",
        baseline,
    )
    step = float(cfg.step_nm)
    matrix = np.full((baseline.size, n), math.nan)
    steps = np.zeros(n)
    for i in range(n):
        forward = min(step, float(upper[i] - point[i]))
        backward = min(step, float(point[i] - lower[i]))
        require(forward > 0.0 or backward > 0.0, "no room to perturb parameter", i)
        plus, minus = point.copy(), point.copy()
        plus[i] += forward
        minus[i] -= backward
        r_plus = residual_at(plus) if forward > 0.0 else None
        r_minus = residual_at(minus) if backward > 0.0 else None
        if r_plus is not None and r_minus is not None:
            matrix[:, i] = (r_plus - r_minus) / (forward + backward)
            steps[i] = 0.5 * (forward + backward)
        elif r_plus is not None:
            matrix[:, i] = (r_plus - baseline) / forward
            steps[i] = forward
        else:
            matrix[:, i] = (baseline - r_minus) / backward
            steps[i] = backward
    return ImpactCalibration(
        controls=point, residual=baseline, matrix=matrix, steps=steps
    )


def initial_damping(
    calibration: ImpactCalibration, tau: float = _MARQUARDT_TAU
) -> float:
    """Marquardt damping ``tau * max(diag(J^T J))`` from the calibrated Jacobian."""
    require(math.isfinite(tau) and tau > 0.0, "tau must be > 0", tau)
    scales = calibration.column_scales
    largest = float(np.max(scales)) if scales.size else 0.0
    return max(_DAMPING_MIN, tau * largest * largest)


def damped_step(
    calibration: ImpactCalibration, damping: float, trust_radius: float
) -> np.ndarray:
    """Levenberg-Marquardt step clamped to the trust radius."""
    require(
        math.isfinite(damping) and damping > 0.0, "damping must be > 0", damping
    )
    require(
        math.isfinite(trust_radius) and trust_radius > 0.0,
        "trust radius must be > 0",
        trust_radius,
    )
    rows, cols = calibration.observable, calibration.active
    step = np.zeros_like(calibration.controls)
    if not np.any(rows) or not np.any(cols):
        return step
    block = calibration.matrix[np.ix_(rows, cols)]
    residual = calibration.residual[rows]
    normal = block.T @ block
    gradient = block.T @ residual
    scale = np.diag(normal).copy()
    scale[scale <= 0.0] = 1.0
    system = normal + damping * np.diag(scale)
    delta = np.linalg.lstsq(system, -gradient, rcond=None)[0]
    require(bool(np.all(np.isfinite(delta))), "damped step is not finite")
    norm = float(np.linalg.norm(delta))
    if norm > trust_radius:
        delta *= trust_radius / norm
    step[cols] = delta
    ensure(
        float(np.linalg.norm(step)) <= trust_radius + _BINDING_TOL,
        "step outside the trust radius",
    )
    return step


def predicted_reduction(calibration: ImpactCalibration, step: np.ndarray) -> float:
    """Predicted reduction of ``0.5 * ||residual||^2`` for ``step``."""
    delta = np.asarray(step, dtype=float)
    require(delta.shape == calibration.controls.shape, "step shape mismatch")
    rows = calibration.observable
    if not np.any(rows):
        return 0.0
    residual = calibration.residual[rows]
    moved = calibration.matrix[rows] @ delta
    return float(-(residual @ moved) - 0.5 * float(moved @ moved))


def gain_ratio(actual_reduction: float, predicted: float) -> float:
    """Actual over predicted reduction; zero when the prediction is not positive."""
    require(math.isfinite(actual_reduction), "actual reduction must be finite")
    require(math.isfinite(predicted), "predicted reduction must be finite")
    if predicted <= 0.0:
        return 0.0
    return float(actual_reduction / predicted)


def update_damping(damping: float, ratio: float) -> float:
    """Nocedal-Wright damping update from a gain ratio."""
    require(
        math.isfinite(damping) and damping > 0.0, "damping must be > 0", damping
    )
    require(math.isfinite(ratio), "gain ratio must be finite", ratio)
    if ratio < _GAIN_LOW:
        return min(damping * _DAMPING_UP, _DAMPING_MAX)
    if ratio > _GAIN_HIGH:
        return max(damping * _DAMPING_DOWN, _DAMPING_MIN)
    return damping


@dataclass(frozen=True)
class DampedStepResult:
    """One calibrated, trust-region-bounded Levenberg-Marquardt step."""

    calibration: ImpactCalibration
    damping: float
    step: np.ndarray
    predicted_reduction: float
    actual_reduction: float
    gain_ratio: float
    accepted: bool
    feasible: bool
    next_damping: float
    binding_parameters: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate the step length, scores and damping, then freeze the step."""
        step = np.array(self.step, dtype=float, copy=True)
        object.__setattr__(self, "step", step)
        require(step.shape == self.calibration.controls.shape, "step shape mismatch")
        require(
            math.isfinite(self.damping) and self.damping > 0.0, "damping must be > 0"
        )
        for name in ("predicted_reduction", "actual_reduction", "gain_ratio"):
            require(math.isfinite(getattr(self, name)), f"{name} must be finite")
        require(
            math.isfinite(self.next_damping) and self.next_damping > 0.0,
            "next damping must be > 0",
        )


def calibrate_damped_step(
    run: Rollout,
    controls: np.ndarray,
    target: ImpactTarget,
    settings: CalibrationSettings | None = None,
    *,
    feasible: Callable[[RolloutOutcome], bool] | None = None,
) -> DampedStepResult:
    """Calibrate the Jacobian, take one damped step and score it by gain ratio."""
    cfg = settings or CalibrationSettings()
    calibration = calibrate_impact_jacobian(run, controls, target, cfg)
    damping = (
        initial_damping(calibration, cfg.tau)
        if cfg.damping is None
        else float(cfg.damping)
    )
    raw = damped_step(calibration, damping, cfg.trust_radius_nm)
    n = raw.size
    lower = np.full(n, -math.inf) if cfg.lower_bounds is None else cfg.lower_bounds
    upper = np.full(n, math.inf) if cfg.upper_bounds is None else cfg.upper_bounds
    proposed = calibration.controls + raw
    applied = np.clip(proposed, lower, upper)
    step = applied - calibration.controls
    binding = tuple(
        int(i) for i in np.flatnonzero(np.abs(applied - proposed) > _BINDING_TOL)
    )
    predicted = predicted_reduction(calibration, step)
    outcome = run(applied)
    candidate = impact_residual(outcome.impact, target)
    rows = calibration.observable & np.isfinite(candidate)
    before = float(np.sum(calibration.residual[rows] ** 2))
    after = float(np.sum(candidate[rows] ** 2))
    actual = 0.5 * (before - after)
    ratio = gain_ratio(actual, predicted)
    feasible_now = True if feasible is None else bool(feasible(outcome))
    accepted = bool(ratio > 0.0 and actual > 0.0 and feasible_now)
    return DampedStepResult(
        calibration=calibration,
        damping=damping,
        step=step,
        predicted_reduction=predicted,
        actual_reduction=actual,
        gain_ratio=ratio,
        accepted=accepted,
        feasible=feasible_now,
        next_damping=update_damping(damping, ratio),
        binding_parameters=binding,
    )
