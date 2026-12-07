"""ADR-0062 parity oracle for the pendulum engine (#16152, P2 pendulum row).

ADR-0062 lists the pendulum as ``direct_operator``. It is unconstrained, so
``H = M^-1``, ``B = I``, and it has no elastic, preload or constraint terms.
The decomposition at a fixed state ``(q, v)`` with input ``tau`` is therefore
exact:

    ztcf/1 = a(q, v, 0)   = -M^-1 (C v + g + D v)
    zvcf/2 = a(q, v, tau) - a(q, v, 0) = H B tau = M^-1 tau
    zvbl/1 = a(q, 0, 0)   = -M^-1 g          (viscous D v vanishes at v = 0)
    zvcp/1 = a(q, 0, tau) = zvbl/1 + zvcf/2

This oracle does not reuse the engine's closed-form ``M``, ``C`` or ``g``. It
runs an independent recursive Newton-Euler inverse dynamics on the declared
segment geometry (masses, lengths, COM offsets, COM inertias) and recovers
``M`` column by column and the bias by direct evaluation. No finite
differences are used, so every comparison is held at machine precision.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pytest

from src.engines.pendulum_models.python.double_pendulum_model.physics.double_pendulum import (  # noqa: E501
    DoublePendulumParameters,
    LowerSegmentProperties,
    SegmentProperties,
)
from src.engines.physics_engines.pendulum.python.pendulum_physics_engine import (
    PendulumPhysicsEngine,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

# Machine precision. Never widened to pass (ADR-0062, Validation).
RTOL = 1e-12
ATOL = 1e-12

STATES = [
    (np.array([0.35, -0.2]), np.array([0.5, -0.3]), np.array([1.2, -0.4])),
    (np.array([-1.1, 2.4]), np.array([-3.0, 7.5]), np.array([-25.0, 3.5])),
    (np.array([2.9, -0.05]), np.array([0.0, 0.0]), np.array([0.0, 0.8])),
]


@dataclass(frozen=True)
class _Plant:
    """Declared planar two-link geometry read from the model parameters."""

    m1: float
    m2: float
    l1: float
    lc1: float
    lc2: float
    i1c: float
    i2c: float
    damping: np.ndarray
    g: float

    @classmethod
    def from_parameters(cls, p: DoublePendulumParameters) -> _Plant:
        upper, lower = p.upper_segment, p.lower_segment
        return cls(
            m1=upper.mass_kg,
            m2=lower.total_mass,
            l1=upper.length_m,
            lc1=upper.center_of_mass_distance,
            lc2=lower.center_of_mass_distance,
            i1c=upper.inertia_about_com,
            i2c=lower.inertia_about_com,
            damping=np.array([p.damping_shoulder, p.damping_wrist]),
            g=p.projected_gravity,
        )


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _rnea(
    plant: _Plant,
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    *,
    gravity: bool = True,
    damping: bool = True,
) -> np.ndarray:
    """Joint torques from Newton-Euler force and moment balance on each link.

    Angles are measured from the downward vertical; ``q[1]`` is relative to
    link 1. ``u_i`` points along link ``i`` and ``n_i = du_i/dphi_i``.
    """
    phi = np.array([q[0], q[0] + q[1]])
    omega = np.array([v[0], v[0] + v[1]])
    alpha = np.array([a[0], a[0] + a[1]])
    u = [np.array([np.sin(p), -np.cos(p)]) for p in phi]
    n = [np.array([np.cos(p), np.sin(p)]) for p in phi]
    g_vec = np.array([0.0, -plant.g if gravity else 0.0])

    def point_acc(i: int, r: float) -> np.ndarray:
        return r * (alpha[i] * n[i] - omega[i] ** 2 * u[i])

    acc_c1 = point_acc(0, plant.lc1)
    acc_c2 = point_acc(0, plant.l1) + point_acc(1, plant.lc2)

    # Link 2: force and torque the wrist joint applies to it.
    f2 = plant.m2 * acc_c2 - plant.m2 * g_vec
    tau2 = plant.i2c * alpha[1] + _cross(plant.lc2 * u[1], f2)
    # Link 1: shoulder load, with link 2's reaction at the wrist.
    f1 = plant.m1 * acc_c1 - plant.m1 * g_vec + f2
    tau1 = (
        plant.i1c * alpha[0]
        + tau2
        + _cross(plant.lc1 * u[0], f1)
        + _cross((plant.l1 - plant.lc1) * u[0], f2)
    )
    tau = np.array([tau1, tau2])
    return tau + plant.damping * v if damping else tau


def _mass_matrix(plant: _Plant, q: np.ndarray) -> np.ndarray:
    zero = np.zeros(2)
    columns = [
        _rnea(plant, q, zero, e, gravity=False, damping=False) for e in np.eye(2)
    ]
    return np.column_stack(columns)


def _bias(plant: _Plant, q: np.ndarray, v: np.ndarray, **kw: bool) -> np.ndarray:
    return _rnea(plant, q, v, np.zeros(2), **kw)


def _custom_parameters() -> DoublePendulumParameters:
    return DoublePendulumParameters(
        upper_segment=SegmentProperties(
            length_m=0.62,
            mass_kg=5.3,
            center_of_mass_ratio=0.41,
            inertia_about_com=0.19,
        ),
        lower_segment=LowerSegmentProperties(
            length_m=1.13,
            shaft_mass_kg=0.09,
            clubhead_mass_kg=0.31,
            shaft_com_ratio=0.38,
        ),
        plane_inclination_deg=52.0,
        damping_shoulder=1.7,
        damping_wrist=0.06,
    )


@pytest.fixture(params=["default", "custom"])
def engine_and_plant(request: pytest.FixtureRequest) -> Iterator[tuple]:
    engine = PendulumPhysicsEngine()
    if request.param == "custom":
        engine.dynamics.parameters = _custom_parameters()
        engine.dynamics.refresh_cache()
    yield engine, _Plant.from_parameters(engine.dynamics.parameters)


def _assert_exact(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_engine_plant_matches_independent_newton_euler(
    engine_and_plant: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, plant = engine_and_plant
    m = _mass_matrix(plant, q)
    a_full = np.linalg.solve(m, tau - _bias(plant, q, v))
    engine.set_state(q, v)
    _assert_exact(engine.compute_mass_matrix(), m)
    _assert_exact(engine.compute_bias_forces(), _bias(plant, q, v))
    # Full plant parity: the engine's inverse dynamics at the oracle's a_full
    # returns exactly the applied input.
    _assert_exact(engine.compute_inverse_dynamics(a_full), tau)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_counterfactuals_match_adr_0062_closed_forms(
    engine_and_plant: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, plant = engine_and_plant
    m = _mass_matrix(plant, q)
    a_full = np.linalg.solve(m, tau - _bias(plant, q, v))
    ztcf = np.linalg.solve(m, -_bias(plant, q, v))
    zvcf = np.linalg.solve(m, tau)  # H B tau with H = M^-1, B = I
    zvbl = np.linalg.solve(m, -_bias(plant, q, np.zeros(2)))

    _assert_exact(engine.compute_ztcf(q, v), ztcf)
    _assert_exact(engine.compute_control_acceleration_at_state(q, tau), zvcf)
    _assert_exact(engine.compute_gravity_only_acceleration(q), zvbl)
    _assert_exact(engine.compute_zvcf_v2(q, v, tau), zvcf)
    _assert_exact(engine.compute_zvbl(q), zvbl)
    # a_ZTCF + a_ZVCF = a_full, and ZVCP = ZVBL + ZVCF = a(q, 0, tau).
    _assert_exact(ztcf + zvcf, a_full)
    zvcp = np.linalg.solve(m, tau - _bias(plant, q, np.zeros(2)))
    _assert_exact(zvbl + zvcf, zvcp)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_zvcf_is_velocity_and_live_state_independent(
    engine_and_plant: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, plant = engine_and_plant
    expected = np.linalg.solve(_mass_matrix(plant, q), tau)
    for live_q, live_v in [(q, v), (q + 0.7, -3.0 * v + 1.0), (-q, np.zeros(2))]:
        engine.set_state(live_q, live_v)
        _assert_exact(engine.compute_control_acceleration_at_state(q, tau), expected)
        # a(q, v, tau) - a(q, v, 0) through the engine's own full-state path.
        engine.set_state(q, v)
        delta = (
            engine.compute_drift_acceleration()
            + engine.compute_control_acceleration(tau)
        )
        _assert_exact(delta - engine.compute_ztcf(q, v), expected)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_drift_sub_components_and_per_actuator_split_sum_exactly(
    engine_and_plant: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, plant = engine_and_plant
    m = _mass_matrix(plant, q)
    zero = np.zeros(2)
    gravity = np.linalg.solve(m, -_bias(plant, q, zero, damping=False))
    coriolis = np.linalg.solve(m, -_bias(plant, q, v, gravity=False, damping=False))
    damping = np.linalg.solve(m, -plant.damping * v)
    # D3: gravity is H(-g); this plant has no elastic, preload, Baumgarte or
    # curvature term, so those sub-components are exact zeros.
    _assert_exact(engine.compute_gravity_only_acceleration(q), gravity)
    _assert_exact(gravity + coriolis + damping, engine.compute_ztcf(q, v))
    # D4: per-actuator a_i = H e_i tau_i sums to zvcf/2.
    per_actuator = [
        engine.compute_control_acceleration_at_state(q, e * t)
        for e, t in zip(np.eye(2), tau, strict=True)
    ]
    for a_i, e, t in zip(per_actuator, np.eye(2), tau, strict=True):
        _assert_exact(a_i, np.linalg.solve(m, e) * t)
    _assert_exact(
        sum(per_actuator), engine.compute_control_acceleration_at_state(q, tau)
    )
