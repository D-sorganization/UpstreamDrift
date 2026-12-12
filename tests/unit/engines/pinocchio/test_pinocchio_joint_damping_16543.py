"""Failing-first TDD & physics contract tests for D-sorganization/UpstreamDrift#16543.

Verifies wiring of _joint_damping_torque(v) (-D * v) into PinocchioPhysicsEngine:
- _step_semi_implicit (O(dt) convergence, drift+control acceleration parity)
- _step_rk4 (O(dt^4) convergence across all 4 RK4 stage velocities v0, v2, v3, v4)
- Controlled mechanical energy dissipation (dE/dt <= 0 under tau=0, D > 0)
- Zero-damping equivalence, tau immutability, and finite-state DbC invariants

Parent Epic: #16527 | Governance Panel: th_5bd525af6bbb | Closes #16543
"""

from __future__ import annotations

import math
import numpy as np
import pytest

pin = pytest.importorskip("pinocchio")
if not hasattr(pin, "buildModelFromUrdf") or type(pin).__module__ == "unittest.mock":
    # The unrelated ``pinocchio`` nose plugin also imports under this name;
    # only the real robotics bindings (with buildModelFromUrdf) qualify.
    pytest.skip("real pinocchio bindings not available", allow_module_level=True)

pytestmark = pytest.mark.unit

from src.engines.physics_engines.pinocchio.python.pinocchio_physics_engine import (  # noqa: E402
    PinocchioPhysicsEngine,
)

# ---------------------------------------------------------------------------
# Self-contained URDF fixtures (canonical SI: m, rad, kg, s, N*m)
# ---------------------------------------------------------------------------

_ROTOR_1DOF_URDF = """<?xml version="1.0"?>
<robot name="rotor_1dof">
  <link name="base_link"/>
  <link name="rotor">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="1.0" ixy="0.0" ixz="0.0" iyy="1.0" iyz="0.0" izz="1.0"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base_link"/>
    <child link="rotor"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-100.0" upper="100.0" effort="1000.0" velocity="1000.0"/>
    <dynamics damping="{damping}"/>
  </joint>
</robot>
"""

_PENDULUM_2DOF_URDF = """<?xml version="1.0"?>
<robot name="pendulum_2dof">
  <link name="base_link"/>
  <link name="link1">
    <inertial>
      <origin xyz="0 0 -0.25" rpy="0 0 0"/>
      <mass value="1.5"/>
      <inertia ixx="0.05" ixy="0.0" ixz="0.0" iyy="0.05" iyz="0.0" izz="0.02"/>
    </inertial>
  </link>
  <link name="link2">
    <inertial>
      <origin xyz="0 0 -0.20" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.03" ixy="0.0" ixz="0.0" iyy="0.03" iyz="0.0" izz="0.01"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-100.0" upper="100.0" effort="1000.0" velocity="1000.0"/>
    <dynamics damping="{d1}"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0 0 -0.50" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-100.0" upper="100.0" effort="1000.0" velocity="1000.0"/>
    <dynamics damping="{d2}"/>
  </joint>
</robot>
"""


def _build_engine(
    urdf_xml: str,
    *,
    damping: np.ndarray,
    gravity_z: float = -9.80665,
) -> PinocchioPhysicsEngine:
    """Instantiate PinocchioPhysicsEngine from inline URDF with explicit damping."""
    engine = PinocchioPhysicsEngine()
    engine.load_from_string(urdf_xml)
    engine.model.damping = np.asarray(damping, dtype=np.float64)
    engine.model.gravity.linear = np.array([0.0, 0.0, gravity_z], dtype=np.float64)
    return engine


def _mechanical_energy(engine: PinocchioPhysicsEngine) -> float:
    """Compute total mechanical energy E = T(q, v) + V(q) via Pinocchio."""
    t_ke = float(
        pin.computeKineticEnergy(engine.model, engine.data, engine.q, engine.v)
    )
    v_pe = float(pin.computePotentialEnergy(engine.model, engine.data, engine.q))
    return t_ke + v_pe


def _step_method(engine: PinocchioPhysicsEngine, method: str, dt: float) -> None:
    if method == "semi_implicit":
        engine._step_semi_implicit(dt)
    elif method == "rk4":
        engine._step_rk4(dt)
    else:
        raise ValueError(f"Unknown integrator method: {method}")


# ---------------------------------------------------------------------------
# 1. Defect Parity: Integrator RHS vs compute_drift + compute_control == a_full
# ---------------------------------------------------------------------------


def test_semi_implicit_acceleration_matches_drift_plus_control() -> None:
    """INV-PIN-DAMP-01: _step_semi_implicit acceleration equals drift + control == a_full.

    FAILS (RED) on origin/main because _step_semi_implicit omits _joint_damping_torque(v)
    while compute_drift_acceleration and compute_control_acceleration include it.
    """
    damping = np.array([0.8, 0.4], dtype=np.float64)
    engine = _build_engine(
        _PENDULUM_2DOF_URDF.format(d1=0.8, d2=0.4),
        damping=damping,
        gravity_z=-9.80665,
    )
    q0 = np.array([0.45, -0.35], dtype=np.float64)
    v0 = np.array([1.8, -1.2], dtype=np.float64)
    tau0 = np.array([2.5, -0.75], dtype=np.float64)
    dt = 1e-3

    engine.q = q0.copy()
    engine.v = v0.copy()
    engine.tau = tau0.copy()

    a_drift = engine.compute_drift_acceleration()
    a_control = engine.compute_control_acceleration(tau0)
    a_expected = a_drift + a_control

    # Reset state cleanly before stepping
    engine.q = q0.copy()
    engine.v = v0.copy()
    engine.tau = tau0.copy()
    engine._step_semi_implicit(dt)

    a_actual = (engine.v - v0) / dt
    np.testing.assert_allclose(a_actual, a_expected, rtol=1e-12, atol=1e-12)
    # Confirm tau buffer was not mutated in place
    np.testing.assert_array_equal(engine.tau, tau0)


# ---------------------------------------------------------------------------
# 2. Exact Single-Step RK4 Stage-Velocity Verification
# ---------------------------------------------------------------------------


def test_rk4_single_step_evaluates_damping_at_all_four_stages() -> None:
    """Verify RK4 evaluates _joint_damping_torque(v) at v0, v2, v3, v4 (not frozen at v0).

    For I=1.0, D=2.0, g=0, tau=0 (dv/dt = -gamma * v, gamma = 2.0):
    Exact 1-step RK4 equals v0 * (1 - z + z^2/2 - z^3/6 + z^4/24), z = gamma * dt.
    FAILS (RED) on origin/main (returns v0) AND fails if damping is frozen at v0.
    """
    gamma = 2.0
    v0 = 4.0
    dt = 0.05  # z = 0.1, well inside RK4 stability bound (< 2.785)
    z = gamma * dt

    engine = _build_engine(
        _ROTOR_1DOF_URDF.format(damping=gamma),
        damping=np.array([gamma]),
        gravity_z=0.0,
    )
    engine.q = np.array([0.0], dtype=np.float64)
    engine.v = np.array([v0], dtype=np.float64)
    engine.tau = np.array([0.0], dtype=np.float64)

    engine._step_rk4(dt)

    rk4_poly = 1.0 - z + (z**2) / 2.0 - (z**3) / 6.0 + (z**4) / 24.0
    v_expected = v0 * rk4_poly
    np.testing.assert_allclose(engine.v[0], v_expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(engine.tau, np.array([0.0], dtype=np.float64))


# ---------------------------------------------------------------------------
# 3. Shrinking-Timestep Convergence: O(dt) Semi-Implicit vs O(dt^4) RK4
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "expected_min_order", "expected_max_order"),
    [
        ("semi_implicit", 0.90, 1.15),
        ("rk4", 3.85, 4.15),
    ],
)
def test_shrinking_timestep_convergence_order(
    method: str,
    expected_min_order: float,
    expected_max_order: float,
) -> None:
    """INV-PIN-DAMP-03 / INV-PIN-DAMP-04: Global convergence on exact damped rotor.

    Analytical solution for I=1.0, D=2.0, g=0, tau=0 over T=0.8 s:
      v(T) = v0 * exp(-gamma * T)
      q(T) = q0 + (v0 / gamma) * (1 - exp(-gamma * T))
    FAILS (RED) on origin/main (order ~ 0.0 because damping is omitted).
    """
    gamma = 2.0
    v0 = 4.0
    t_horizon = 0.8
    v_exact = v0 * math.exp(-gamma * t_horizon)
    q_exact = (v0 / gamma) * (1.0 - math.exp(-gamma * t_horizon))

    dts = [0.04, 0.02, 0.01, 0.005]  # dt * (D / M_diag) <= 0.08 << 0.5
    v_errors: list[float] = []
    q_errors: list[float] = []

    for dt in dts:
        n_steps = round(t_horizon / dt)
        assert math.isclose(n_steps * dt, t_horizon, rel_tol=0.0, abs_tol=1e-12)

        engine = _build_engine(
            _ROTOR_1DOF_URDF.format(damping=gamma),
            damping=np.array([gamma]),
            gravity_z=0.0,
        )
        engine.q = np.array([0.0], dtype=np.float64)
        engine.v = np.array([v0], dtype=np.float64)
        engine.tau = np.array([0.0], dtype=np.float64)

        for _ in range(n_steps):
            _step_method(engine, method, dt)
            assert np.all(np.isfinite(engine.q))
            assert np.all(np.isfinite(engine.v))

        v_errors.append(abs(float(engine.v[0]) - v_exact))
        q_errors.append(abs(float(engine.q[0]) - q_exact))

    # Strict error reduction as dt shrinks
    for coarse_err, fine_err in zip(v_errors[:-1], v_errors[1:], strict=True):
        assert fine_err < coarse_err, f"Error did not decrease: {v_errors}"

    observed_orders = [
        math.log2(v_errors[i] / v_errors[i + 1]) for i in range(len(v_errors) - 1)
    ]
    for order in observed_orders:
        assert expected_min_order <= order <= expected_max_order, (
            f"{method}: observed convergence order {order:.3f} outside "
            f"[{expected_min_order}, {expected_max_order}] (errors={v_errors})"
        )

    # Finest-grid accuracy sanity check
    finest_tol = 5e-2 if method == "semi_implicit" else 1e-8
    assert v_errors[-1] < finest_tol
    assert q_errors[-1] < finest_tol


# ---------------------------------------------------------------------------
# 4. Controlled Mechanical Energy Dissipation (dE/dt <= 0 under tau=0, D > 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "dt", "step_tol", "work_rtol"),
    [
        ("semi_implicit", 1e-3, 1e-4, 2e-2),
        ("rk4", 2e-3, 1e-9, 1e-4),
    ],
)
def test_controlled_mechanical_energy_dissipation_under_zero_torque(
    method: str,
    dt: float,
    step_tol: float,
    work_rtol: float,
) -> None:
    """INV-PIN-DAMP-05: Under tau=0 and D > 0, E(t) decreases monotonically and
    total energy lost matches integral(v^T D v dt).

    FAILS (RED) on origin/main because E(T) remains ~ E(0) with zero dissipation.
    """
    damping = np.array([0.6, 0.3], dtype=np.float64)
    engine = _build_engine(
        _PENDULUM_2DOF_URDF.format(d1=0.6, d2=0.3),
        damping=damping,
        gravity_z=-9.80665,
    )
    engine.q = np.array([0.75, -0.50], dtype=np.float64)
    engine.v = np.array([1.20, -0.80], dtype=np.float64)
    engine.tau = np.zeros(2, dtype=np.float64)

    # Verify damping stability bound dt * max(D / M_diag) <= 0.5
    m_mat = pin.crba(engine.model, engine.data, engine.q)
    sigma_damp = dt * float(np.max(damping / np.diag(m_mat)))
    assert sigma_damp < 0.5, (
        f"Test setup violates damping stability bound: {sigma_damp}"
    )

    t_horizon = 0.5
    n_steps = round(t_horizon / dt)

    energies = [_mechanical_energy(engine)]
    diss_powers = [float(np.dot(engine.v, damping * engine.v))]

    for _ in range(n_steps):
        _step_method(engine, method, dt)
        assert np.all(np.isfinite(engine.q))
        assert np.all(np.isfinite(engine.v))
        energies.append(_mechanical_energy(engine))
        diss_powers.append(float(np.dot(engine.v, damping * engine.v)))

    e_arr = np.asarray(energies, dtype=np.float64)
    p_arr = np.asarray(diss_powers, dtype=np.float64)

    # Stepwise non-increasing mechanical energy: dE/dt <= 0
    step_deltas = np.diff(e_arr)
    assert np.all(step_deltas <= step_tol), (
        f"{method}: energy increased by max {np.max(step_deltas):.3e} J > {step_tol}"
    )

    # Strict net energy dissipation over horizon
    net_energy_loss = float(e_arr[0] - e_arr[-1])
    assert net_energy_loss > 0.05, (
        f"{method}: expected significant damping dissipation, got {net_energy_loss:.6e} J"
    )

    # Work-energy closure: E(0) - E(T) == integral_0^T (v^T D v) dt
    trapezoid = getattr(np, "trapezoid", np.trapz)
    integrated_dissipation = float(trapezoid(p_arr, dx=dt))
    np.testing.assert_allclose(
        net_energy_loss,
        integrated_dissipation,
        rtol=work_rtol,
        atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 5. Zero-Damping Equivalence & Energy Conservation Regression Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["semi_implicit", "rk4"])
def test_zero_damping_equivalence_and_energy_conservation(method: str) -> None:
    """INV-PIN-DAMP-02: When D == 0, stepping matches undamped ABA and conserves energy."""
    engine = _build_engine(
        _PENDULUM_2DOF_URDF.format(d1=0.0, d2=0.0),
        damping=np.zeros(2, dtype=np.float64),
        gravity_z=-9.80665,
    )
    q0 = np.array([0.6, -0.4], dtype=np.float64)
    v0 = np.array([0.9, -0.5], dtype=np.float64)
    engine.q = q0.copy()
    engine.v = v0.copy()
    engine.tau = np.zeros(2, dtype=np.float64)

    # Zero damping torque must be identically zero
    np.testing.assert_array_equal(engine._joint_damping_torque(v0), np.zeros(2))

    e0 = _mechanical_energy(engine)
    dt = 1e-3
    for _ in range(200):
        _step_method(engine, method, dt)

    e_final = _mechanical_energy(engine)
    drift_tol = 5e-3 if method == "semi_implicit" else 1e-6
    assert abs(e_final - e0) <= drift_tol * max(1.0, abs(e0))
