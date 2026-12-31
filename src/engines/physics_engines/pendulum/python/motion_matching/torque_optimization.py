"""Bounded Bernstein torque parameterization and optimization for double pendulum (TB-04 #10589).

Parameterizes shoulder and wrist torques using a degree-6 Bernstein basis (7 control points
per joint = 14 total parameters). Bounding control points strictly bounds the continuous torque
everywhere on [0, T] via the partition of unity. Includes curvature and effort regularization.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Any

import numpy as np

from src.engines.pendulum_models.python.double_pendulum_model.physics.double_pendulum import (
    DoublePendulumDynamics,
    DoublePendulumState,
)
from src.engines.physics_engines.pendulum.python.motion_matching.adapters import (
    forward_kinematics_2d,
)
from src.shared.python.motion_matching.bernstein_controls import (
    BernsteinFitResidualPolicy,
    bernstein_curvature_penalty,
    bernstein_effort_penalty,
    evaluate_bernstein_controls,
    solve_bounded_bernstein_least_squares,
)

from src.shared.python.motion_matching.club_only.observation import (
    require_strictly_increasing_timestamps,
)

logger = logging.getLogger(__name__)

# Degree 6 Bernstein basis (7 control points per joint)
COEFFS_PER_JOINT: int = 7
POLY_DEGREE: int = 6


@dataclass(frozen=True)
class BernsteinTorqueProfile:
    """Continuous bounded degree-6 Bernstein torque trajectory for shoulder and wrist."""

    shoulder_controls: np.ndarray  # Shape (7,)
    wrist_controls: np.ndarray  # Shape (7,)
    duration_s: float

    def __post_init__(self) -> None:
        if self.shoulder_controls.shape != (COEFFS_PER_JOINT,):
            raise ValueError(f"shoulder_controls must have shape ({COEFFS_PER_JOINT},)")
        if self.wrist_controls.shape != (COEFFS_PER_JOINT,):
            raise ValueError(f"wrist_controls must have shape ({COEFFS_PER_JOINT},)")
        if not (self.duration_s > 0.0 and math.isfinite(self.duration_s)):
            raise ValueError("duration_s must be finite and strictly positive")

    def evaluate(self, t: float) -> tuple[float, float]:
        """Evaluate continuous joint torques (tau_shoulder, tau_wrist) at time t.

        Strictly bounded: min(c) <= tau(t) <= max(c) for all t in [0, duration_s].
        """
        values = evaluate_bernstein_controls(
            np.vstack((self.shoulder_controls, self.wrist_controls)),
            t / self.duration_s,
        )
        return float(values[0]), float(values[1])

    def curvature_penalty(self, weight: float = 0.05) -> np.ndarray:
        """Penalize second differences Delta^2 c_k = c_{k+2} - 2*c_{k+1} + c_k (torque jerk)."""
        if weight <= 0.0:
            return np.zeros(0, dtype=np.float64)
        return bernstein_curvature_penalty(
            np.vstack((self.shoulder_controls, self.wrist_controls)), weight=weight
        )

    def effort_penalty(self, weight: float = 0.001) -> np.ndarray:
        """Penalize L2 magnitude of control points."""
        if weight <= 0.0:
            return np.zeros(0, dtype=np.float64)
        return bernstein_effort_penalty(
            np.vstack((self.shoulder_controls, self.wrist_controls)),
            weight=weight,
            scale=100.0,
        )

    @property
    def control_points(self) -> np.ndarray:
        """Return controls in the shared actuator-row representation."""
        return np.vstack((self.shoulder_controls, self.wrist_controls))


@dataclass(frozen=True)
class FitTrajectoryResult:
    """Outcome of bounded double pendulum optimization."""

    profile: BernsteinTorqueProfile
    q_traj: np.ndarray  # Shape (N, 2)
    v_traj: np.ndarray  # Shape (N, 2)
    final_cost: float
    final_rmse_m: float
    unforced_rmse_m: float
    converged: bool
    evaluations: int
    iterations: int
    message: str
    t0_evaluated_before_step: bool = True


def rollout_elapsed_times(times: np.ndarray, substeps: int) -> np.ndarray:
    """Return finite elapsed seconds for a strictly increasing planar rollout."""
    if (
        isinstance(substeps, bool)
        or not isinstance(substeps, (int, np.integer))
        or not 0 < substeps <= np.iinfo(np.intp).max
    ):
        raise ValueError("substeps must be a positive integer")
    clock = np.asarray(times)
    if clock.ndim != 1 or not clock.size or clock.dtype.kind not in "iuf":
        raise ValueError("times must be a nonempty real vector")
    if clock.size == 1:
        if not np.isfinite(clock[0]):
            raise ValueError("times must be finite")
        return np.zeros(1)
    with np.errstate(over="ignore", under="ignore"):
        clock = require_strictly_increasing_timestamps(clock, field_name="times")
        elapsed = clock - clock[0]
        if not np.all(np.isfinite(elapsed)):
            raise ValueError("time span must be finite")
        if np.any(np.diff(elapsed) / substeps <= 0.0):
            raise ValueError("time intervals must allow positive substeps")
    return elapsed


def integrate_double_pendulum_rollout(
    dynamics: DoublePendulumDynamics,
    q0: np.ndarray,
    v0: np.ndarray,
    times: np.ndarray,
    profile: BernsteinTorqueProfile,
    *,
    substeps: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate double pendulum trajectory from q0, v0 across actual timestamps.

    The first observation defines zero elapsed torque time. Its state is
    recorded before the first step, including for a one-frame trajectory.
    """
    times = rollout_elapsed_times(times, substeps)
    n_frames = len(times)
    q_traj: np.ndarray = np.zeros((n_frames, 2), dtype=np.float64)
    v_traj: np.ndarray = np.zeros((n_frames, 2), dtype=np.float64)

    # Frame 0 is evaluated at t0 BEFORE any physics step
    state = DoublePendulumState(
        theta1=float(q0[0]),
        theta2=float(q0[1]),
        omega1=float(v0[0]),
        omega2=float(v0[1]),
    )
    q_traj[0] = [state.theta1, state.theta2]
    v_traj[0] = [state.omega1, state.omega2]

    def force_tau1(t: float, _s: DoublePendulumState) -> float:
        return float(profile.evaluate(t)[0])

    def force_tau2(t: float, _s: DoublePendulumState) -> float:
        return float(profile.evaluate(t)[1])

    dynamics.forcing_functions = (force_tau1, force_tau2)

    for i in range(n_frames - 1):
        cur_time = float(times[i])
        dt_frame = float(times[i + 1] - times[i])

        # Substep integration
        dt_sub = dt_frame / substeps
        for _ in range(substeps):
            state = dynamics.step(cur_time, state, dt_sub)
            cur_time += dt_sub

        q_traj[i + 1] = [state.theta1, state.theta2]
        v_traj[i + 1] = [state.omega1, state.omega2]

    return q_traj, v_traj


def _compute_tracking_errors(
    q_traj: np.ndarray,
    l1: float,
    l2: float,
    pivot: np.ndarray,
    target_grip: np.ndarray,
    target_head: np.ndarray,
    observed_mask: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute Euclidean marker tracking residuals and RMS distance error."""
    n_frames = len(q_traj)
    res_list: list[float] = []

    for i in range(n_frames):
        if not observed_mask[i]:
            continue
        wrist_i, head_i = forward_kinematics_2d(
            float(q_traj[i, 0]), float(q_traj[i, 1]), l1, l2, pivot
        )
        res_list.append(float(wrist_i[0] - target_grip[i, 0]))
        res_list.append(float(wrist_i[1] - target_grip[i, 1]))
        res_list.append(float(head_i[0] - target_head[i, 0]))
        res_list.append(float(head_i[1] - target_head[i, 1]))

    res_arr = np.array(res_list, dtype=np.float64)
    # Head and grip distance RMSE
    head_sq = (res_arr[2::4] ** 2) + (res_arr[3::4] ** 2)
    rmse = float(np.sqrt(np.mean(head_sq))) if len(head_sq) > 0 else 0.0
    return res_arr, rmse


@dataclass(frozen=True)
class DoublePendulumFitOptions:
    """Configurable options for bounded double pendulum trajectory optimization."""

    pivot: np.ndarray | None = None
    max_nfev: int = 100
    tau1_bounds: tuple[float, float] = (-250.0, 250.0)
    tau2_bounds: tuple[float, float] = (-150.0, 150.0)
    curvature_weight: float = 0.05
    effort_weight: float = 0.001


@dataclass(frozen=True)
class DoublePendulumFitTarget:
    """Target 2D kinematics and initial conditions for double pendulum fitting."""

    times: np.ndarray
    grip: np.ndarray
    head: np.ndarray
    l1: float
    l2: float
    q0: np.ndarray
    v0: np.ndarray


def _evaluate_unforced_baseline(
    dynamics: DoublePendulumDynamics,
    target: DoublePendulumFitTarget,
    p0: np.ndarray,
    observed_mask: np.ndarray,
    duration: float,
) -> float:
    """Evaluate unforced baseline RMSE."""
    zero_profile = BernsteinTorqueProfile(
        shoulder_controls=np.zeros(COEFFS_PER_JOINT),
        wrist_controls=np.zeros(COEFFS_PER_JOINT),
        duration_s=duration,
    )
    q_unforced, _ = integrate_double_pendulum_rollout(
        dynamics, target.q0, target.v0, target.times, zero_profile
    )
    grip_arr = np.asarray(target.grip, dtype=np.float64)[:, :2]
    head_arr = np.asarray(target.head, dtype=np.float64)[:, :2]
    _, unforced_rmse = _compute_tracking_errors(
        q_unforced, target.l1, target.l2, p0, grip_arr, head_arr, observed_mask
    )
    return unforced_rmse


def validate_fit_target_planar(
    target: Any,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Validate target time series and extract planar observation arrays.

    Returns:
        times, duration, grip_arr, head_arr, observed_mask
    """
    times = np.asarray(target.times, dtype=np.float64)
    duration = float(times[-1] - times[0])
    if duration <= 0.0:
        raise ValueError("Target duration must be strictly positive")

    grip_arr = np.asarray(target.grip, dtype=np.float64)[:, :2]
    head_arr = np.asarray(target.head, dtype=np.float64)[:, :2]
    observed_mask: np.ndarray = np.asarray(
        np.isfinite(grip_arr).all(axis=1) & np.isfinite(head_arr).all(axis=1),
        dtype=bool,
    )
    if not np.any(observed_mask):
        raise ValueError("Target contains no valid observations")
    return times, duration, grip_arr, head_arr, observed_mask


def fit_bounded_double_pendulum(
    target: DoublePendulumFitTarget,
    dynamics: DoublePendulumDynamics,
    options: DoublePendulumFitOptions | None = None,
) -> FitTrajectoryResult:
    """Optimize degree-6 Bernstein control points subject to explicit bounds and regularization."""
    opts = options or DoublePendulumFitOptions()
    p0 = np.zeros(2) if opts.pivot is None else np.asarray(opts.pivot, dtype=float)[:2]
    times, duration, grip_arr, head_arr, observed_mask = validate_fit_target_planar(
        target
    )

    lo = np.concatenate(
        [
            np.full(COEFFS_PER_JOINT, opts.tau1_bounds[0]),
            np.full(COEFFS_PER_JOINT, opts.tau2_bounds[0]),
        ]
    )
    hi = np.concatenate(
        [
            np.full(COEFFS_PER_JOINT, opts.tau1_bounds[1]),
            np.full(COEFFS_PER_JOINT, opts.tau2_bounds[1]),
        ]
    )

    unforced_rmse = _evaluate_unforced_baseline(
        dynamics, target, p0, observed_mask, duration
    )

    n_eval = 0
    residual_policy = BernsteinFitResidualPolicy(
        opts.curvature_weight, opts.effort_weight, 100.0
    )

    def residual_func(params: np.ndarray) -> np.ndarray:
        nonlocal n_eval
        n_eval += 1
        prof = BernsteinTorqueProfile(
            shoulder_controls=params[:COEFFS_PER_JOINT],
            wrist_controls=params[COEFFS_PER_JOINT:],
            duration_s=duration,
        )
        q_rollout, _ = integrate_double_pendulum_rollout(
            dynamics, target.q0, target.v0, times, prof
        )
        tracking_res, _ = _compute_tracking_errors(
            q_rollout, target.l1, target.l2, p0, grip_arr, head_arr, observed_mask
        )
        return residual_policy.assemble(tracking_res, prof.control_points)

    x0: np.ndarray = np.zeros(2 * COEFFS_PER_JOINT, dtype=np.float64)
    opt_res = solve_bounded_bernstein_least_squares(
        residual_func,
        x0,
        lo,
        hi,
        max_evaluations=opts.max_nfev,
    )

    optimal_profile = BernsteinTorqueProfile(
        shoulder_controls=opt_res.x[:COEFFS_PER_JOINT],
        wrist_controls=opt_res.x[COEFFS_PER_JOINT:],
        duration_s=duration,
    )
    best_q, best_v = integrate_double_pendulum_rollout(
        dynamics, target.q0, target.v0, times, optimal_profile
    )
    _, final_rmse = _compute_tracking_errors(
        best_q, target.l1, target.l2, p0, grip_arr, head_arr, observed_mask
    )

    return FitTrajectoryResult(
        profile=optimal_profile,
        q_traj=best_q,
        v_traj=best_v,
        final_cost=float(opt_res.cost),
        final_rmse_m=final_rmse,
        unforced_rmse_m=unforced_rmse,
        converged=bool(opt_res.success),
        evaluations=n_eval,
        iterations=int(getattr(opt_res, "nfev", n_eval)),
        message=str(opt_res.message),
        t0_evaluated_before_step=True,
    )
