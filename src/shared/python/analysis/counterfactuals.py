"""Counterfactual engine, fixed-state isolation, and matched forward rollouts (#15824).

Implements Panel th_8192b541f815 & ADR-0062 contracts:
- Exact fixed-state 7-term acceleration & power ledger with disjoint ZVCF/2 vs ZTCF/1
- Gravity-off & shaft-elastic-off isolation identities
- Per-actuator linear superposition under ``frozen_reaction``
- Four matched deterministic forward rollouts + rigidified shaft parity + player metrics
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.analysis.dynamics_query import (
    AnalyticCoupledFixture,
    CoupledLedgerRequest,
    compute_coupled_ledger,
)
from src.shared.python.analysis.ledger_types import (
    ContactConvention,
    CounterfactualBundleV2,
    CoupledAccelerationLedger,
    HandWrenchFrame,
    PlayerRolloutMetrics,
    PowerBalanceLedger,
    RigidifiedShaftParity,
    RolloutTrajectory,
    WrenchConvention,
    validate_finite_float,
    validate_real_vector,
)
from src.shared.python.simulation_backends.zvcf_v2 import ZvcfContractError

Array = NDArray[np.float64]
ControlLaw = Callable[[float, Array, Array], Array]

__all__ = [
    "ContactConvention",
    "CounterfactualBundleV2",
    "CounterfactualEngine",
    "CoupledAccelerationLedger",
    "HandWrenchFrame",
    "PlayerRolloutMetrics",
    "PowerBalanceLedger",
    "RigidifiedShaftParity",
    "RolloutTrajectory",
    "WrenchConvention",
    "compute_coupled_ledger",
]


def _find_unloading_zero_crossing(
    time_s: Array, power_elastic_w: Array
) -> float | None:
    """Linearly interpolate the first negative-to-positive crossing of ``P_elastic``."""
    for idx in range(len(time_s) - 1):
        p0 = float(power_elastic_w[idx])
        p1 = float(power_elastic_w[idx + 1])
        if p0 < 0.0 <= p1:
            dt = float(time_s[idx + 1] - time_s[idx])
            frac = -p0 / (p1 - p0)
            return float(time_s[idx] + frac * dt)
    return None


@dataclass(frozen=True)
class RolloutSuiteOptions:
    """Optional conventions and control choices for a matched rollout suite."""

    contact_convention: ContactConvention = ContactConvention.FROZEN_REACTION
    hand_wrench_frame: HandWrenchFrame = HandWrenchFrame.WORLD_Z_UP
    wrench_convention: WrenchConvention = WrenchConvention.FORCE_ON_CLUB_BY_HANDS
    control_fn: ControlLaw | None = None
    ablated_actuator_index: int = 0


@dataclass(frozen=True)
class _RolloutSpec:
    """Complete configuration of one deterministic forward rollout."""

    time_grid: Array
    q_init: Array
    qdot_init: Array
    control_fn: ControlLaw
    contact_convention: ContactConvention
    hand_wrench_frame: HandWrenchFrame
    gravity_enabled: bool = True
    rigidified: bool = False
    club_angle_offset: float = 0.0
    switch_time_s: float | None = None
    initial_preload_j: float | None = None
    ablated_actuator_index: int | None = None


class CounterfactualEngine:
    """Evaluates fixed-state counterfactual ledgers and matched forward rollouts."""

    def __init__(self, fixture: AnalyticCoupledFixture) -> None:
        if not isinstance(fixture, AnalyticCoupledFixture):
            raise ZvcfContractError("fixture must be an AnalyticCoupledFixture")
        self.fixture = fixture

    @classmethod
    def from_analytic_fixture(cls, oracle: Mapping[str, Any]) -> CounterfactualEngine:
        """Construct a ``CounterfactualEngine`` from an analytic oracle dictionary."""
        return cls(AnalyticCoupledFixture.from_oracle(oracle))

    def evaluate_fixed_state(
        self,
        *,
        q: Any,
        qdot: Any,
        u: Any,
        contact_convention: ContactConvention = ContactConvention.FROZEN_REACTION,
        hand_wrench_frame: HandWrenchFrame = HandWrenchFrame.WORLD_Z_UP,
        wrench_convention: WrenchConvention = WrenchConvention.FORCE_ON_CLUB_BY_HANDS,
        time_s: float = 0.0,
        active_sets: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    ) -> CoupledAccelerationLedger:
        """Evaluate the exact fixed-state ledger and counterfactual isolations."""
        q_arr = validate_real_vector(q, "q", 2)
        qdot_arr = validate_real_vector(qdot, "qdot", 2)
        u_arr = validate_real_vector(u, "u", 2)
        fx = self.fixture
        active_set, zero_active_set = (
            active_sets if active_sets is not None else (None, None)
        )
        request = CoupledLedgerRequest(
            q=q_arr,
            qdot=qdot_arr,
            u=u_arr,
            M=fx.mass_matrix(q_arr),
            B=fx.B,
            c_vec=fx.coriolis_vec(q_arr, qdot_arr),
            g_vec=fx.gravity_vec(q_arr, gravity_enabled=True),
            Kx=fx.shaft_elastic_vec(q_arr, elastic_enabled=True),
            Dx_dot=fx.shaft_damping_vec(qdot_arr, damping_enabled=True),
            J=fx.J,
            lam=fx.lam_frozen,
            Q_other=fx.Q_other,
            contact_convention=contact_convention,
            hand_wrench_frame=hand_wrench_frame,
            wrench_convention=wrench_convention,
            time_s=time_s,
            active_set=active_set,
            zero_active_set=zero_active_set,
        )
        return compute_coupled_ledger(request)

    def _accel_for_rollout(
        self,
        q: Array,
        qdot: Array,
        u: Array,
        *,
        contact_convention: ContactConvention,
        gravity_enabled: bool,
        rigidified: bool,
        club_angle_offset: float,
    ) -> tuple[Array, float]:
        """Compute instantaneous ``(qddot, P_elastic)`` for a rollout mode."""
        fx = self.fixture
        if rigidified:
            q_eff = np.array([float(q[0]), club_angle_offset], dtype=np.float64)
            qdot_eff = np.array([float(qdot[0]), 0.0], dtype=np.float64)
            m_mat = fx.mass_matrix(q_eff)
            g_vec = fx.gravity_vec(q_eff, gravity_enabled=gravity_enabled)
            bu = fx.B @ u
            f_eff = bu[0] - g_vec[0] + float(fx.Q_other[0])
            a0 = float(f_eff / m_mat[0, 0])
            return np.array([a0, 0.0], dtype=np.float64), 0.0

        kx = fx.shaft_elastic_vec(q, elastic_enabled=True)
        dx = fx.shaft_damping_vec(qdot, damping_enabled=True)
        g_vec = fx.gravity_vec(q, gravity_enabled=gravity_enabled)
        c_vec = fx.coriolis_vec(q, qdot)
        ledger = compute_coupled_ledger(
            CoupledLedgerRequest(
                q=q,
                qdot=qdot,
                u=u,
                M=fx.mass_matrix(q),
                B=fx.B,
                c_vec=c_vec,
                g_vec=g_vec,
                Kx=kx,
                Dx_dot=dx,
                J=(
                    None
                    if contact_convention is ContactConvention.FROZEN_REACTION
                    else fx.J
                ),
                lam=None,
                Q_other=fx.Q_other,
                contact_convention=contact_convention,
            )
        )
        return np.array(ledger.a_full, dtype=np.float64), ledger.power_elastic_w

    def _rollout_derivative(
        self, spec: _RolloutSpec, t_cur: float, q_cur: Array, v_cur: Array
    ) -> tuple[Array, Array]:
        """Return ``(dq/dt, dqdot/dt)`` for one RK4 stage of a rollout."""
        u_cur = spec.control_fn(t_cur, q_cur, v_cur)
        acc, _ = self._accel_for_rollout(
            q_cur,
            v_cur,
            u_cur,
            contact_convention=spec.contact_convention,
            gravity_enabled=spec.gravity_enabled,
            rigidified=spec.rigidified,
            club_angle_offset=spec.club_angle_offset,
        )
        return v_cur, acc

    def _grip_mechanical_power(
        self, q: Array, qdot: Array, acc: Array, spec: _RolloutSpec
    ) -> tuple[Array, float]:
        """Return the declared-frame 6-D hand wrench and grip mechanical power [W]."""
        fx = self.fixture
        w6 = fx.hand_wrench_6d(
            q,
            qdot,
            acc,
            spec.hand_wrench_frame,
            gravity_enabled=spec.gravity_enabled,
            club_angle_offset=spec.club_angle_offset,
        )
        # Mechanical power transferred across the grip joint (world frame invariant)
        w6_world = fx.hand_wrench_6d(
            q,
            qdot,
            acc,
            HandWrenchFrame.WORLD_Z_UP,
            gravity_enabled=spec.gravity_enabled,
            club_angle_offset=spec.club_angle_offset,
        )
        th1 = float(q[0])
        v_grip_world = np.array(
            [
                -fx.L1 * np.sin(th1) * float(qdot[0]),
                0.0,
                fx.L1 * np.cos(th1) * float(qdot[0]),
            ],
            dtype=np.float64,
        )
        omega_club_y = float(qdot[0] + (0.0 if spec.rigidified else qdot[1]))
        p_hand = float(w6_world[:3] @ v_grip_world + w6_world[4] * omega_club_y)
        return w6, p_hand

    def _rollout_player_metrics(
        self,
        spec: _RolloutSpec,
        q_hist: Array,
        qdot_hist: Array,
        w6_hist: Array,
        p_elastic_hist: Array,
        p_hand_hist: Array,
    ) -> PlayerRolloutMetrics:
        """Compute impact, power-peak and work metrics identically per rollout."""
        fx = self.fixture
        time_grid = spec.time_grid
        v_head_imp = fx.clubhead_velocity_world(
            q_hist[-1], qdot_hist[-1], club_angle_offset=spec.club_angle_offset
        )
        impact_speed = float(np.linalg.norm(v_head_imp))
        if spec.rigidified:
            lead_def, toe_droop = 0.0, 0.0
            t_peak_el: float | None = None
            peak_el_w: float | None = None
            t_unload: float | None = None
        else:
            lead_def, toe_droop = fx.clubhead_deflection_m(q_hist[-1])
            peak_idx = int(np.argmax(p_elastic_hist))
            t_peak_el = float(time_grid[peak_idx])
            peak_el_w = float(p_elastic_hist[peak_idx])
            t_unload = _find_unloading_zero_crossing(time_grid, p_elastic_hist)

        peak_force_n = float(np.max(np.linalg.norm(w6_hist[:, :3], axis=1)))
        peak_torque_nm = float(np.max(np.linalg.norm(w6_hist[:, 3:], axis=1)))
        # numpy 2 renamed trapz to trapezoid; support both without a version check.
        integrator = getattr(np, "trapezoid", getattr(np, "trapz", None))
        if integrator is None:  # pragma: no cover - numpy always provides one
            raise ImportError("NumPy must provide trapezoid() or trapz()")
        net_hand_work_j = float(integrator(p_hand_hist, time_grid))
        return PlayerRolloutMetrics(
            impact_clubhead_speed_m_s=impact_speed,
            impact_lead_deflection_m=lead_def,
            impact_toe_droop_m=toe_droop,
            t_peak_elastic_power_s=t_peak_el,
            peak_elastic_power_w=peak_el_w,
            t_unloading_sign_change_s=t_unload,
            peak_hand_wrench_n=peak_force_n,
            peak_hand_torque_nm=peak_torque_nm,
            net_hand_work_j=net_hand_work_j,
        )

    def _integrate_rollout(self, spec: _RolloutSpec) -> RolloutTrajectory:
        """Integrate deterministic RK4 rollout and compute all player metrics."""
        fx = self.fixture
        time_grid = spec.time_grid
        n_steps = len(time_grid)
        q_hist = np.zeros((n_steps, 2), dtype=np.float64)
        qdot_hist = np.zeros((n_steps, 2), dtype=np.float64)
        u_hist = np.zeros((n_steps, 2), dtype=np.float64)
        w6_hist = np.zeros((n_steps, 6), dtype=np.float64)
        p_elastic_hist = np.zeros(n_steps, dtype=np.float64)
        p_hand_hist = np.zeros(n_steps, dtype=np.float64)

        q = np.array(spec.q_init, dtype=np.float64, copy=True)
        qdot = np.array(spec.qdot_init, dtype=np.float64, copy=True)
        if spec.rigidified:
            q[1] = 0.0
            qdot[1] = 0.0

        for idx in range(n_steps):
            t_cur = float(time_grid[idx])
            u_cur = validate_real_vector(spec.control_fn(t_cur, q, qdot), "u", 2)
            acc, p_el = self._accel_for_rollout(
                q,
                qdot,
                u_cur,
                contact_convention=spec.contact_convention,
                gravity_enabled=spec.gravity_enabled,
                rigidified=spec.rigidified,
                club_angle_offset=spec.club_angle_offset,
            )
            w6, p_hand = self._grip_mechanical_power(q, qdot, acc, spec)

            q_hist[idx] = q
            qdot_hist[idx] = qdot
            u_hist[idx] = u_cur
            w6_hist[idx] = w6
            p_elastic_hist[idx] = p_el
            p_hand_hist[idx] = p_hand

            if idx + 1 < n_steps:
                dt = float(time_grid[idx + 1] - t_cur)
                k1_q, k1_v = self._rollout_derivative(spec, t_cur, q, qdot)
                k2_q, k2_v = self._rollout_derivative(
                    spec, t_cur + 0.5 * dt, q + 0.5 * dt * k1_q, qdot + 0.5 * dt * k1_v
                )
                k3_q, k3_v = self._rollout_derivative(
                    spec, t_cur + 0.5 * dt, q + 0.5 * dt * k2_q, qdot + 0.5 * dt * k2_v
                )
                k4_q, k4_v = self._rollout_derivative(
                    spec, t_cur + dt, q + dt * k3_q, qdot + dt * k3_v
                )
                q = q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
                qdot = qdot + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
                if spec.rigidified:
                    q[1] = 0.0
                    qdot[1] = 0.0

        return RolloutTrajectory(
            time_s=time_grid,
            q=q_hist,
            qdot=qdot_hist,
            u=u_hist,
            hand_wrench_6d=w6_hist,
            player_metrics=self._rollout_player_metrics(
                spec, q_hist, qdot_hist, w6_hist, p_elastic_hist, p_hand_hist
            ),
            switch_time_s=spec.switch_time_s,
            initial_preload_j=spec.initial_preload_j,
            ablated_actuator_index=spec.ablated_actuator_index,
        )

    def _validate_suite_inputs(
        self,
        q0: Any,
        qdot0: Any,
        t_start_s: float,
        t_branch_s: float,
        t_impact_s: float,
        dt_s: float,
    ) -> tuple[Array, Array, Array, int, Array, float]:
        """Validate suite inputs and return the rollout grids and branch index."""
        q0_arr = validate_real_vector(q0, "q0", 2)
        qdot0_arr = validate_real_vector(qdot0, "qdot0", 2)
        t0 = validate_finite_float(t_start_s, "t_start_s")
        tb = validate_finite_float(t_branch_s, "t_branch_s")
        t_imp = validate_finite_float(t_impact_s, "t_impact_s")
        dt = validate_finite_float(dt_s, "dt_s")
        if dt <= 0.0:
            raise ZvcfContractError("dt_s must be positive")
        if not (t0 <= tb < t_imp):
            raise ZvcfContractError("require t_start_s <= t_branch_s < t_impact_s")
        n_steps = int(round((t_imp - t0) / dt))
        if n_steps < 2:
            raise ZvcfContractError("rollout grid must contain at least 2 intervals")
        full_grid = np.linspace(t0, t_imp, n_steps + 1, dtype=np.float64)
        branch_idx = int(np.argmin(np.abs(full_grid - tb)))
        branch_grid = full_grid[branch_idx:]
        return (
            q0_arr,
            qdot0_arr,
            full_grid,
            branch_idx,
            branch_grid,
            float(full_grid[branch_idx]),
        )

    def _run_suite_rollouts(
        self,
        q0_arr: Array,
        qdot0_arr: Array,
        full_grid: Array,
        branch_idx: int,
        branch_grid: Array,
        t_branch_exact: float,
        options: RolloutSuiteOptions,
    ) -> tuple[dict[str, RolloutTrajectory], RigidifiedShaftParity]:
        """Run the baseline, counterfactual and rigidified rollouts of the suite."""
        fx = self.fixture
        t0 = float(full_grid[0])
        preload0 = fx.elastic_strain_energy_j(q0_arr)
        base_ctrl, zero_ctrl, ablated_ctrl = self._suite_controls(options)

        base_spec = _RolloutSpec(
            time_grid=full_grid,
            q_init=q0_arr,
            qdot_init=qdot0_arr,
            control_fn=base_ctrl,
            contact_convention=options.contact_convention,
            hand_wrench_frame=options.hand_wrench_frame,
        )
        # 0. Baseline rollout
        baseline = self._integrate_rollout(
            replace(base_spec, initial_preload_j=preload0)
        )
        # 1. Zero-torque ZTCF rollout
        ztcf_rollout = self._integrate_rollout(
            replace(
                base_spec,
                control_fn=zero_ctrl,
                switch_time_s=t0,
                initial_preload_j=preload0,
            )
        )
        # 2. Single-joint torque removal rollout
        ablated_rollout = self._integrate_rollout(
            replace(
                base_spec,
                control_fn=ablated_ctrl,
                switch_time_s=t0,
                initial_preload_j=preload0,
                ablated_actuator_index=options.ablated_actuator_index,
            )
        )
        # 3a. Gravity-off copied-state at t_branch
        q_branch = baseline.q[branch_idx]
        qdot_branch = baseline.qdot[branch_idx]
        grav_copied = self._integrate_rollout(
            replace(
                base_spec,
                time_grid=branch_grid,
                q_init=q_branch,
                qdot_init=qdot_branch,
                gravity_enabled=False,
                switch_time_s=t_branch_exact,
                initial_preload_j=fx.elastic_strain_energy_j(q_branch),
            )
        )
        # 3b. Gravity-off earlier-start at t_start
        grav_earlier = self._integrate_rollout(
            replace(
                base_spec,
                gravity_enabled=False,
                switch_time_s=t0,
                initial_preload_j=preload0,
            )
        )
        # 4. Rigidified shaft with matched mass, inertia, and initial clubhead pose
        # The certificate must read the state the surrogate is actually integrated
        # from; comparing q0 against itself keeps it zero for any lock.
        rigid_q_init = np.array([float(q0_arr[0]), 0.0], dtype=np.float64)
        parity, offset = fx.rigidified_parity_at(q0_arr, surrogate_q_init=rigid_q_init)
        rigid_rollout = self._integrate_rollout(
            replace(
                base_spec,
                q_init=rigid_q_init,
                qdot_init=np.array([float(qdot0_arr[0]), 0.0], dtype=np.float64),
                rigidified=True,
                club_angle_offset=offset,
                switch_time_s=t0,
                initial_preload_j=0.0,
            )
        )
        rollouts = {
            "baseline": baseline,
            "ztcf_zero_torque": ztcf_rollout,
            "single_joint_torque_removal": ablated_rollout,
            "gravity_off_copied_state": grav_copied,
            "gravity_off_earlier_start": grav_earlier,
            "rigidified_shaft": rigid_rollout,
        }
        return rollouts, parity

    def _suite_controls(
        self, options: RolloutSuiteOptions
    ) -> tuple[ControlLaw, ControlLaw, ControlLaw]:
        """Return the baseline, zero-torque and single-actuator-ablated control laws."""
        u_default = self.fixture.default_u
        base_ctrl: ControlLaw = (
            options.control_fn
            if options.control_fn is not None
            else (lambda _t, _q, _v: u_default)
        )

        def zero_ctrl(_t: float, _q: Array, _v: Array) -> Array:
            return np.zeros(2, dtype=np.float64)

        def ablated_ctrl(t: float, q: Array, v: Array) -> Array:
            u_val = np.array(base_ctrl(t, q, v), dtype=np.float64, copy=True)
            u_val[options.ablated_actuator_index] = 0.0
            return u_val

        return base_ctrl, zero_ctrl, ablated_ctrl

    def run_matched_rollout_suite(
        self,
        *,
        q0: Any,
        qdot0: Any,
        t_start_s: float,
        t_branch_s: float,
        t_impact_s: float,
        dt_s: float,
        options: RolloutSuiteOptions | None = None,
    ) -> CounterfactualBundleV2:
        """Run baseline + 4 matched deterministic forward rollouts and fixed-state ledger."""
        opts = options if options is not None else RolloutSuiteOptions()
        grid = self._validate_suite_inputs(
            q0, qdot0, t_start_s, t_branch_s, t_impact_s, dt_s
        )
        q0_arr, qdot0_arr, full_grid, branch_idx, branch_grid, t_branch_exact = grid
        rollouts, parity = self._run_suite_rollouts(
            q0_arr, qdot0_arr, full_grid, branch_idx, branch_grid, t_branch_exact, opts
        )
        baseline = rollouts["baseline"]
        fixed_ledger = self.evaluate_fixed_state(
            q=baseline.q[branch_idx],
            qdot=baseline.qdot[branch_idx],
            u=baseline.u[branch_idx],
            contact_convention=opts.contact_convention,
            hand_wrench_frame=opts.hand_wrench_frame,
            wrench_convention=opts.wrench_convention,
            time_s=t_branch_exact,
        )
        return CounterfactualBundleV2(
            contact_convention=opts.contact_convention,
            hand_wrench_frame=opts.hand_wrench_frame,
            wrench_convention=opts.wrench_convention,
            fixed_state_ledger=fixed_ledger,
            rollouts=rollouts,
            rigidified_shaft_parity=parity,
        )
