"""Fast un-mocked core physics pytest suite for D-sorganization/UpstreamDrift#16552.

Enforces Design-by-Contract (DbC) numeric hygiene and fundamental physical
conservation invariants (INV-PHYS-01..08: finite state, mass-matrix SPD,
kinetic-energy quadratic parity, conservative energy and power-work closure,
linear/angular momentum and S^3 quaternion manifold preservation,
inverse-forward dynamics closure, and bit-for-bit deterministic stepping)
against real analytical/RK4 multibody dynamics, production
``DoublePendulumDynamics``, and real MuJoCo C-engine rollouts with zero mocks.

Panel: th_de13fbba393c / th_c2302e12ade2
Closes #16552
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from src.engines.pendulum_models.python.double_pendulum_model.physics.double_pendulum import (
    DoublePendulumDynamics,
    DoublePendulumParameters,
    DoublePendulumState,
)
from src.shared.python.core.constants import GRAVITY_FLOAT

pytestmark = [pytest.mark.unit, pytest.mark.core_only, pytest.mark.validates_physics]

G_STANDARD = GRAVITY_FLOAT  # Canonical SI gravity (9.80665 m/s^2), z_up_rh


class PhysicsContractError(ValueError):
    """Raised when physical state, timestep, or conservation invariants fail."""


def require_valid_state(
    q: np.ndarray, qd: np.ndarray, nq: int, nv: int
) -> tuple[np.ndarray, np.ndarray]:
    """Fail closed on bool coercion, wrong shape, or non-finite state entries."""
    if isinstance(q, (bool, np.bool_)) or isinstance(qd, (bool, np.bool_)):
        raise PhysicsContractError("Boolean scalar rejected for generalized state.")
    q_arr, qd_arr = np.asarray(q), np.asarray(qd)
    if q_arr.dtype == np.bool_ or qd_arr.dtype == np.bool_:
        raise PhysicsContractError("Boolean array dtype rejected for state.")
    if q_arr.shape != (nq,) or qd_arr.shape != (nv,):
        raise PhysicsContractError(
            f"Expected shapes ({nq},)/({nv},), got {q_arr.shape}/{qd_arr.shape}."
        )
    q_f64, qd_f64 = (
        q_arr.astype(np.float64, copy=True),
        qd_arr.astype(np.float64, copy=True),
    )
    if not (np.all(np.isfinite(q_f64)) and np.all(np.isfinite(qd_f64))):
        raise PhysicsContractError("Non-finite (NaN/Inf) entries rejected in state.")
    return q_f64, qd_f64


@dataclass(frozen=True)
class PlanarDoublePendulum:
    """Exact Lagrangian 2-DOF planar pendulum (point masses at link tips, SI units)."""

    m1: float = 1.5
    m2: float = 1.0
    l1: float = 1.0
    l2: float = 0.8
    g: float = G_STANDARD

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        q_f64, _ = require_valid_state(q, np.zeros(2), 2, 2)
        c2 = math.cos(float(q_f64[1]))
        m11 = (
            (self.m1 + self.m2) * self.l1**2
            + self.m2 * self.l2**2
            + 2.0 * self.m2 * self.l1 * self.l2 * c2
        )
        m12 = self.m2 * self.l2**2 + self.m2 * self.l1 * self.l2 * c2
        m22 = self.m2 * self.l2**2
        return np.array([[m11, m12], [m12, m22]], dtype=np.float64)

    def coriolis_gravity(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        q_f64, qd_f64 = require_valid_state(q, qd, 2, 2)
        q1, q2 = float(q_f64[0]), float(q_f64[1])
        dq1, dq2 = float(qd_f64[0]), float(qd_f64[1])
        s2 = math.sin(q2)
        h = -self.m2 * self.l1 * self.l2 * s2
        c1 = h * (2.0 * dq1 * dq2 + dq2**2)
        c2 = -h * (dq1**2)
        g1 = (self.m1 + self.m2) * self.g * self.l1 * math.sin(
            q1
        ) + self.m2 * self.g * self.l2 * math.sin(q1 + q2)
        g2 = self.m2 * self.g * self.l2 * math.sin(q1 + q2)
        return np.array([c1 + g1, c2 + g2], dtype=np.float64)

    def forward_dynamics(
        self, q: np.ndarray, qd: np.ndarray, tau: np.ndarray
    ) -> np.ndarray:
        q_f64, qd_f64 = require_valid_state(q, qd, 2, 2)
        tau_f64, _ = require_valid_state(tau, np.zeros(2), 2, 2)
        mass = self.mass_matrix(q_f64)
        bias = self.coriolis_gravity(q_f64, qd_f64)
        return np.linalg.solve(mass, tau_f64 - bias)

    def inverse_dynamics(
        self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray
    ) -> np.ndarray:
        q_f64, qd_f64 = require_valid_state(q, qd, 2, 2)
        qdd_f64, _ = require_valid_state(qdd, np.zeros(2), 2, 2)
        return self.mass_matrix(q_f64) @ qdd_f64 + self.coriolis_gravity(q_f64, qd_f64)

    def energies(self, q: np.ndarray, qd: np.ndarray) -> tuple[float, float, float]:
        q_f64, qd_f64 = require_valid_state(q, qd, 2, 2)
        q1, q2 = float(q_f64[0]), float(q_f64[1])
        ke = 0.5 * float(qd_f64 @ self.mass_matrix(q_f64) @ qd_f64)
        y1 = -self.l1 * math.cos(q1)
        y2 = y1 - self.l2 * math.cos(q1 + q2)
        pe = self.m1 * self.g * y1 + self.m2 * self.g * y2
        return ke, pe, ke + pe

    def step_rk4(
        self, q: np.ndarray, qd: np.ndarray, tau: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(dt, (bool, np.bool_)) or not math.isfinite(dt) or dt <= 0.0:
            raise PhysicsContractError(
                f"Timestep dt must be finite and > 0, got {dt!r}."
            )
        q_f64, qd_f64 = require_valid_state(q, qd, 2, 2)
        tau_f64, _ = require_valid_state(tau, np.zeros(2), 2, 2)

        def rhs(
            state_q: np.ndarray, state_qd: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            return state_qd, self.forward_dynamics(state_q, state_qd, tau_f64)

        k1_q, k1_v = rhs(q_f64, qd_f64)
        k2_q, k2_v = rhs(q_f64 + 0.5 * dt * k1_q, qd_f64 + 0.5 * dt * k1_v)
        k3_q, k3_v = rhs(q_f64 + 0.5 * dt * k2_q, qd_f64 + 0.5 * dt * k2_v)
        k4_q, k4_v = rhs(q_f64 + dt * k3_q, qd_f64 + dt * k3_v)

        q_next = q_f64 + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q)
        qd_next = qd_f64 + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        return require_valid_state(q_next, qd_next, 2, 2)


def _const_torque(value: float) -> Callable[[float, DoublePendulumState], float]:
    """Return a typed constant-torque forcing function for DoublePendulumDynamics."""

    def _forcing(_t: float, _state: DoublePendulumState) -> float:
        return value

    return _forcing


def _production_pendulum_energy(
    dynamics: DoublePendulumDynamics, state: DoublePendulumState
) -> float:
    """Compute exact mechanical energy T + V for production DoublePendulumDynamics."""
    mass = np.asarray(dynamics.mass_matrix(state.theta2), dtype=np.float64)
    omega = np.array([state.omega1, state.omega2], dtype=np.float64)
    ke = 0.5 * float(omega @ mass @ omega)
    p = dynamics.parameters
    g, upper, lower = p.projected_gravity, p.upper_segment, p.lower_segment
    pe = -(
        upper.mass_kg * upper.center_of_mass_distance
        + lower.total_mass * upper.length_m
    ) * g * math.cos(state.theta1) - (
        lower.total_mass * lower.center_of_mass_distance * g
    ) * math.cos(state.theta1 + state.theta2)
    return ke + pe


# ---------------------------------------------------------------------------
# 1. Unconditional Fast Un-Mocked Core Physics Tests (core_only + validates_physics)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_q", "bad_qd", "bad_dt"),
    [
        (np.array([np.nan, 0.1]), np.array([0.0, 0.0]), 0.001),
        (np.array([0.1, np.inf]), np.array([0.0, 0.0]), 0.001),
        (np.array([True, False]), np.array([0.0, 0.0]), 0.001),
        (np.array([0.1, 0.2, 0.3]), np.array([0.0, 0.0]), 0.001),
        (np.array([0.1, 0.2]), np.array([0.0, 0.0]), 0.0),
        (np.array([0.1, 0.2]), np.array([0.0, 0.0]), -1e-3),
        (np.array([0.1, 0.2]), np.array([0.0, 0.0]), True),
    ],
)
def test_inv_phys_01_fail_closed_on_non_finite_bool_or_non_positive_dt(
    bad_q: np.ndarray, bad_qd: np.ndarray, bad_dt: float
) -> None:
    """INV-PHYS-01: Stepping fails closed on NaN, Inf, bool, wrong shape, or dt <= 0."""
    plant = PlanarDoublePendulum()
    with pytest.raises(PhysicsContractError):
        plant.step_rk4(bad_q, bad_qd, np.zeros(2), bad_dt)


def test_inv_phys_02_03_07_mass_matrix_spd_and_inverse_forward_closure() -> None:
    """INV-PHYS-02/03/07: Mass matrix is symmetric SPD; ID -> FD round-trips cleanly."""
    rng = np.random.default_rng(16552)
    plant = PlanarDoublePendulum()

    for _ in range(25):
        q = rng.uniform(-math.pi, math.pi, size=2)
        qd = rng.uniform(-5.0, 5.0, size=2)
        qdd_target = rng.uniform(-15.0, 15.0, size=2)
        q_orig, qd_orig = q.copy(), qd.copy()

        mass = plant.mass_matrix(q)
        assert np.allclose(mass, mass.T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(mass) > 1e-8)
        np.linalg.cholesky(mass)

        ke, _, _ = plant.energies(q, qd)
        assert ke >= 0.0
        assert plant.energies(q, np.zeros(2))[0] == 0.0

        tau = plant.inverse_dynamics(q, qd, qdd_target)
        qdd_recovered = plant.forward_dynamics(q, qd, tau)
        assert np.allclose(qdd_recovered, qdd_target, rtol=1e-11, atol=1e-12)
        # Postcondition: caller-owned buffers are never mutated in place.
        assert np.array_equal(q, q_orig)
        assert np.array_equal(qd, qd_orig)


def test_inv_phys_04_05_08_conservative_energy_power_work_and_determinism() -> None:
    """INV-PHYS-04/05/08: Conservative rollout preserves energy; actuated satisfies work-energy."""
    plant = PlanarDoublePendulum()
    dt = 1e-3
    n_steps = 1000  # 1.0 s rollout

    q0 = np.array([0.85, -0.65], dtype=np.float64)
    qd0 = np.array([0.25, -0.40], dtype=np.float64)

    q_a, qd_a = q0.copy(), qd0.copy()
    q_b, qd_b = q0.copy(), qd0.copy()
    _, _, e0 = plant.energies(q0, qd0)
    max_energy_drift = 0.0

    for _ in range(n_steps):
        q_a, qd_a = plant.step_rk4(q_a, qd_a, np.zeros(2), dt)
        q_b, qd_b = plant.step_rk4(q_b, qd_b, np.zeros(2), dt)
        _, _, e_k = plant.energies(q_a, qd_a)
        max_energy_drift = max(max_energy_drift, abs(e_k - e0))

    assert max_energy_drift < 1e-8
    assert np.array_equal(q_a, q_b) and np.array_equal(qd_a, qd_b)

    q_w, qd_w = q0.copy(), qd0.copy()
    tau_const = np.array([1.2, -0.5], dtype=np.float64)
    work_integral = 0.0
    for _ in range(n_steps):
        qd_prev = qd_w.copy()
        q_w, qd_w = plant.step_rk4(q_w, qd_w, tau_const, dt)
        work_integral += float(tau_const @ (0.5 * (qd_prev + qd_w))) * dt

    _, _, e_end = plant.energies(q_w, qd_w)
    assert math.isclose(e_end - e0, work_integral, rel_tol=1e-5, abs_tol=1e-6)


def test_production_double_pendulum_spd_id_fd_energy_and_determinism() -> None:
    """Production DoublePendulumDynamics satisfies SPD, ID/FD closure, energy, work, determinism."""
    base = DoublePendulumParameters.default()
    params = DoublePendulumParameters(
        upper_segment=base.upper_segment,
        lower_segment=base.lower_segment,
        plane_inclination_deg=0.0,
        damping_shoulder=0.0,
        damping_wrist=0.0,
        gravity_m_s2=G_STANDARD,
    )
    dyn_a = DoublePendulumDynamics(parameters=params)
    dyn_b = DoublePendulumDynamics(parameters=params)

    rng = np.random.default_rng(16552)
    for _ in range(15):
        state = DoublePendulumState(
            theta1=float(rng.uniform(-math.pi, math.pi)),
            theta2=float(rng.uniform(-math.pi, math.pi)),
            omega1=float(rng.uniform(-4.0, 4.0)),
            omega2=float(rng.uniform(-4.0, 4.0)),
        )
        mass = np.asarray(dyn_a.mass_matrix(state.theta2), dtype=np.float64)
        assert np.allclose(mass, mass.T, atol=1e-14)
        assert np.all(np.linalg.eigvalsh(mass) > 1e-8)
        np.linalg.cholesky(mass)

        target_acc = (float(rng.uniform(-10.0, 10.0)), float(rng.uniform(-10.0, 10.0)))
        tau = dyn_a.inverse_dynamics(state, target_acc)
        driven = DoublePendulumDynamics(
            parameters=params,
            forcing_functions=(_const_torque(tau[0]), _const_torque(tau[1])),
        )
        _, _, acc1, acc2 = driven.derivatives(0.0, state)
        assert np.allclose([acc1, acc2], target_acc, rtol=1e-11, atol=1e-12)

    state_a = DoublePendulumState(theta1=0.75, theta2=-0.55, omega1=0.3, omega2=-0.4)
    state_b = DoublePendulumState(theta1=0.75, theta2=-0.55, omega1=0.3, omega2=-0.4)
    e0, dt, max_drift = _production_pendulum_energy(dyn_a, state_a), 1e-3, 0.0
    for step_idx in range(1000):
        t = step_idx * dt
        state_a, state_b = dyn_a.step(t, state_a, dt), dyn_b.step(t, state_b, dt)
        e_k = _production_pendulum_energy(dyn_a, state_a)
        assert math.isfinite(e_k)
        max_drift = max(max_drift, abs(e_k - e0))

    assert max_drift < 1e-7 and state_a == state_b

    tau_drive = (1.5, -0.4)
    actuated = DoublePendulumDynamics(
        parameters=params,
        forcing_functions=(_const_torque(tau_drive[0]), _const_torque(tau_drive[1])),
    )
    state_w = DoublePendulumState(theta1=0.75, theta2=-0.55, omega1=0.3, omega2=-0.4)
    work = 0.0
    for step_idx in range(1000):
        prev = state_w
        state_w = actuated.step(step_idx * dt, state_w, dt)
        work += (
            tau_drive[0] * 0.5 * (prev.omega1 + state_w.omega1)
            + tau_drive[1] * 0.5 * (prev.omega2 + state_w.omega2)
        ) * dt
    e_end = _production_pendulum_energy(actuated, state_w)
    assert math.isclose(e_end - e0, work, rel_tol=1e-4, abs_tol=1e-5)


# ---------------------------------------------------------------------------
# 2. Un-Mocked Real MuJoCo C-Engine Dynamics & Conservation Tests
# ---------------------------------------------------------------------------

_MUJOCO_DOUBLE_PENDULUM_XML = """
<mujoco model="unmocked_double_pendulum_16552">
  <option timestep="0.001" gravity="0 0 -9.80665" integrator="RK4">
    <flag energy="enable"/>
  </option>
  <worldbody>
    <body name="link1" pos="0 0 2">
      <joint name="j1" type="hinge" axis="0 1 0" damping="0"/>
      <geom type="capsule" fromto="0 0 0 0 0 -1.0" size="0.03" mass="1.5"/>
      <body name="link2" pos="0 0 -1.0">
        <joint name="j2" type="hinge" axis="0 1 0" damping="0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.8" size="0.025" mass="1.0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="j1" gear="1"/>
    <motor joint="j2" gear="1"/>
  </actuator>
</mujoco>
"""

_MUJOCO_FREE_BODY_XML = """
<mujoco model="unmocked_free_rigid_body_16552">
  <option timestep="0.001" gravity="0 0 0" integrator="RK4">
    <flag energy="enable"/>
  </option>
  <worldbody>
    <body name="rigid_bar" pos="0 0 1">
      <freejoint name="root"/>
      <geom type="capsule" fromto="-0.4 0 0 0.4 0 0" size="0.04" mass="2.5"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.mark.requires_mujoco
def test_mujoco_unmocked_spd_ke_parity_energy_and_id_fd_closure() -> None:
    """Real MuJoCo C engine: SPD M(q), KE parity, energy/work closure, ID/FD, determinism."""
    mujoco = pytest.importorskip("mujoco")

    model = mujoco.MjModel.from_xml_string(_MUJOCO_DOUBLE_PENDULUM_XML)
    data = mujoco.MjData(model)
    data_det = mujoco.MjData(model)

    data.qpos[:] = [0.75, -0.55]
    data.qvel[:] = [0.30, -0.45]
    data_det.qpos[:] = data.qpos[:]
    data_det.qvel[:] = data.qvel[:]
    mujoco.mj_forward(model, data)

    # INV-PHYS-02: Full joint-space inertia matrix symmetric SPD
    mass = np.zeros((model.nv, model.nv), dtype=np.float64)
    try:  # Current API: mj_fullM(model, data, dst)
        mujoco.mj_fullM(model, data, mass)
    except TypeError:  # Legacy API: mj_fullM(model, dst, data.qM)
        mujoco.mj_fullM(model, mass, data.qM)
    assert np.allclose(mass, mass.T, atol=1e-13)
    assert np.all(np.linalg.eigvalsh(mass) > 1e-8)
    np.linalg.cholesky(mass)

    # INV-PHYS-03: Quadratic KE parity with MuJoCo mj_energyVel
    ke_quad = 0.5 * float(data.qvel @ mass @ data.qvel)
    assert ke_quad >= 0.0
    assert math.isclose(ke_quad, float(data.energy[1]), rel_tol=1e-11, abs_tol=1e-13)

    # INV-PHYS-04 & INV-PHYS-08: Conservative energy conservation + deterministic stepping
    e0 = float(data.energy[0] + data.energy[1])
    max_drift = 0.0
    prev_time = float(data.time)
    for _ in range(1000):
        mujoco.mj_step(model, data)
        mujoco.mj_step(model, data_det)
        assert float(data.time) > prev_time
        prev_time = float(data.time)
        assert np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))
        max_drift = max(max_drift, abs(float(data.energy[0] + data.energy[1]) - e0))

    assert max_drift < 1e-5
    assert np.array_equal(data.qpos, data_det.qpos)
    assert np.array_equal(data.qvel, data_det.qvel)

    # INV-PHYS-05: Actuated power-work balance
    data_w = mujoco.MjData(model)
    data_w.qpos[:], data_w.qvel[:] = [0.75, -0.55], [0.30, -0.45]
    mujoco.mj_forward(model, data_w)
    e_w0 = float(data_w.energy[0] + data_w.energy[1])
    tau = np.array([1.2, -0.5], dtype=np.float64)
    data_w.ctrl[:], work_mj, dt = tau, 0.0, float(model.opt.timestep)
    for _ in range(500):
        qvel_prev = data_w.qvel.copy()
        mujoco.mj_step(model, data_w)
        work_mj += float(tau @ (0.5 * (qvel_prev + data_w.qvel))) * dt
    mujoco.mj_forward(model, data_w)
    assert math.isclose(
        float(data_w.energy[0] + data_w.energy[1]) - e_w0,
        work_mj,
        rel_tol=1e-3,
        abs_tol=1e-4,
    )

    # INV-PHYS-07: Inverse dynamics -> forward dynamics acceleration closure
    data.qacc[:] = [2.5, -3.1]
    mujoco.mj_inverse(model, data)
    data.ctrl[:] = data.qfrc_inverse[:]
    mujoco.mj_forward(model, data)
    assert np.allclose(data.qacc, [2.5, -3.1], rtol=1e-9, atol=1e-10)


@pytest.mark.requires_mujoco
def test_mujoco_unmocked_free_body_momentum_and_quaternion_manifold() -> None:
    """INV-PHYS-06 & S^3 manifold: Free body conserves linear/angular momentum & |q|=1."""
    mujoco = pytest.importorskip("mujoco")

    model = mujoco.MjModel.from_xml_string(_MUJOCO_FREE_BODY_XML)
    data = mujoco.MjData(model)

    data.qpos[:] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = [1.2, -0.8, 0.5, 2.0, -1.5, 3.0]
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)

    mass = float(model.body_mass[1])
    p0 = data.subtree_linvel[1].copy() * mass
    angmom0 = data.subtree_angmom[1].copy()

    for _ in range(500):
        mujoco.mj_step(model, data)
        quat_norm = float(np.linalg.norm(data.qpos[3:7]))
        assert abs(quat_norm - 1.0) <= 1e-12

    mujoco.mj_subtreeVel(model, data)
    p_end = data.subtree_linvel[1].copy() * mass
    angmom_end = data.subtree_angmom[1].copy()
    assert np.allclose(p_end, p0, atol=1e-11)
    assert np.allclose(angmom_end, angmom0, atol=1e-5)

    # Forced impulse-momentum closure: Delta P == F_ext * T
    f_ext = np.array([3.0, -1.5, 2.0], dtype=np.float64)
    data.xfrc_applied[1, :3] = f_ext
    n_steps = 500
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
    mujoco.mj_subtreeVel(model, data)
    p_forced = data.subtree_linvel[1].copy() * mass
    expected_delta_p = f_ext * (n_steps * float(model.opt.timestep))
    assert np.allclose(p_forced - p_end, expected_delta_p, rtol=1e-5, atol=1e-9)
