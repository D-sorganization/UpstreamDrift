"""ADR-0062 parity oracle for the golf-swing pendulum engine (#16152, P2 row).

``GolfSwingPendulumEngine`` wraps the Tools ``double_pendulum_golf`` model: the
arms are a point mass ``m1`` at the wrist, and the club is a uniform shaft
(mass ``m2``, COM at ``L2/2``, centroidal inertia ``m2 L2^2 / 12``) plus a head
point mass ``mClub`` at the tip. The plant is unconstrained and fully actuated,
so ``H = M^-1`` and ``B = I``. It has no elastic, preload or constraint terms;
its dissipation is viscous plus tanh-regularised Coulomb friction,
``f(v) = b v + mu tanh(v / v_eps)``, which vanishes exactly at ``v = 0``. The
decomposition at a fixed state ``(q, v)`` with input ``tau`` is therefore exact:

    ztcf/1 = a(q, v, 0)   = -M^-1 (C(q, v) v + g(q) + f(v))
    zvcf/2 = a(q, v, tau) - a(q, v, 0) = H B tau = M^-1 tau
    zvbl/1 = a(q, 0, 0)   = -M^-1 g(q)
    zvcp/1 = a(q, 0, tau) = zvbl/1 + zvcf/2

The engine's ``compute_zvcf(q)`` is the gravity-only path, which ADR-0062
renames to ``zvbl/1``; this oracle pins that it equals ``a(q, 0, 0)`` so the P2
rename cannot change its value.

This oracle does not reuse the Tools closed forms (``mass_matrix``,
``coriolis_vector``, ``gravity_vector`` or ``distal_inertia``). It sums
Newton-Euler moments of each body (arm point mass, uniform shaft, head point
mass) about each joint and recovers ``M`` column by column and the bias by
direct evaluation. No finite differences are used, so every comparison is held
at machine precision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from src.engines.physics_engines.pendulum.python.golf_swing_physics_engine import (
    _DEFAULT_GOLF_PARAMS,
    GolfSwingPendulumEngine,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

# Machine precision. Never widened to pass (ADR-0062, Validation).
RTOL = 1e-12
ATOL = 1e-12

# Regularisation velocity of the Tools Coulomb model (friction_torque_vector).
V_EPS = 1e-4

CUSTOM_PARAMS = {
    "m1": 6.2,
    "m2": 0.11,
    "L1": 0.71,
    "L2": 1.07,
    "mClub": 0.205,
    "g": 9.81,
    "b1": 1.3,
    "b2": 0.08,
    "mu1": 0.45,
    "mu2": 0.12,
}

STATES = [
    (np.array([0.35, -0.2]), np.array([0.5, -0.3]), np.array([1.2, -0.4])),
    (np.array([-1.1, 2.4]), np.array([-3.0, 7.5]), np.array([-25.0, 3.5])),
    (np.array([2.9, -0.05]), np.array([0.0, 0.0]), np.array([0.0, 0.8])),
    # Inside the Coulomb regularisation band, where tanh is far from saturated.
    (np.array([0.8, 1.3]), np.array([3e-5, -7e-5]), np.array([4.0, -1.5])),
]


@dataclass(frozen=True)
class _Body:
    """A rigid body on link ``link``: mass, COM distance along it, COM inertia."""

    link: int
    mass: float
    com: float
    inertia: float


@dataclass(frozen=True)
class _Plant:
    """Declared geometry of the Tools golf model, built body by body."""

    l1: float
    bodies: tuple[_Body, ...]
    g: float
    viscous: np.ndarray
    coulomb: np.ndarray

    @classmethod
    def from_params(cls, p: dict[str, float]) -> _Plant:
        bodies = (
            _Body(link=0, mass=p["m1"], com=p["L1"], inertia=0.0),
            _Body(
                link=1,
                mass=p["m2"],
                com=p["L2"] / 2,
                inertia=p["m2"] * p["L2"] ** 2 / 12,
            ),
            _Body(link=1, mass=p["mClub"], com=p["L2"], inertia=0.0),
        )
        return cls(
            l1=p["L1"],
            bodies=bodies,
            g=p["g"],
            viscous=np.array([p["b1"], p["b2"]]),
            coulomb=np.array([p["mu1"], p["mu2"]]),
        )

    def dissipation(self, v: np.ndarray) -> np.ndarray:
        """Resistive joint torque ``f(v)``; zero exactly at ``v = 0``."""
        return self.viscous * v + self.coulomb * np.tanh(v / V_EPS)


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _rnea(
    plant: _Plant,
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    *,
    gravity: bool = True,
    dissipation: bool = True,
) -> np.ndarray:
    """Joint torques from Newton-Euler moment balance of the distal bodies.

    Angles are measured from the downward vertical; ``q[1]`` is relative to
    link 1. ``u_i`` points along link ``i`` and ``n_i = du_i/dphi_i``. The
    torque at joint ``j`` is the sum, over every body distal to ``j``, of
    ``I_c alpha + (p_c - p_j) x m (a_c - g)``.
    """
    phi = np.array([q[0], q[0] + q[1]])
    omega = np.array([v[0], v[0] + v[1]])
    alpha = np.array([a[0], a[0] + a[1]])
    u = [np.array([np.sin(p), -np.cos(p)]) for p in phi]
    n = [np.array([np.cos(p), np.sin(p)]) for p in phi]
    g_vec = np.array([0.0, -plant.g if gravity else 0.0])

    def along(i: int, r: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and acceleration of a point ``r`` along link ``i``."""
        return r * u[i], r * (alpha[i] * n[i] - omega[i] ** 2 * u[i])

    wrist, wrist_acc = along(0, plant.l1)
    tau = np.zeros(2)
    for body in plant.bodies:
        r, acc = along(body.link, body.com)
        if body.link == 1:
            r_shoulder, acc = wrist + r, wrist_acc + acc
        else:
            r_shoulder = r
        force = body.mass * (acc - g_vec)
        spin = body.inertia * alpha[body.link]
        tau[0] += spin + _cross(r_shoulder, force)
        if body.link == 1:
            tau[1] += spin + _cross(r, force)
    return tau + plant.dissipation(v) if dissipation else tau


def _mass_matrix(plant: _Plant, q: np.ndarray) -> np.ndarray:
    zero = np.zeros(2)
    columns = [
        _rnea(plant, q, zero, e, gravity=False, dissipation=False) for e in np.eye(2)
    ]
    return np.column_stack(columns)


def _bias(plant: _Plant, q: np.ndarray, v: np.ndarray, **kw: bool) -> np.ndarray:
    return _rnea(plant, q, v, np.zeros(2), **kw)


@pytest.fixture(params=["default", "custom"])
def engine_and_plant(request: pytest.FixtureRequest) -> tuple:
    params = CUSTOM_PARAMS if request.param == "custom" else None
    engine = GolfSwingPendulumEngine(params=params)
    if not engine._is_initialized:
        pytest.skip("Tools double_pendulum_golf package is not available")
    plant = _Plant.from_params({**_DEFAULT_GOLF_PARAMS, **(params or {})})
    return engine, plant


def _assert_exact(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


def _control_acceleration(
    engine: GolfSwingPendulumEngine, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> np.ndarray:
    engine.set_state(q, v)
    return engine.compute_control_acceleration(tau)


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
    _assert_exact(
        engine.compute_gravity_forces(),
        _bias(plant, q, np.zeros(2), dissipation=False),
    )
    # Full plant parity: the engine's inverse dynamics at the oracle's a_full
    # returns exactly the applied input.
    _assert_exact(engine.compute_inverse_dynamics(a_full), tau)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_counterfactuals_match_adr_0062_closed_forms(
    engine_and_plant: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, plant = engine_and_plant
    zero = np.zeros(2)
    m = _mass_matrix(plant, q)
    a_full = np.linalg.solve(m, tau - _bias(plant, q, v))
    ztcf = np.linalg.solve(m, -_bias(plant, q, v))
    zvcf = np.linalg.solve(m, tau)  # H B tau with H = M^-1, B = I
    zvbl = np.linalg.solve(m, -_bias(plant, q, zero))
    zvcp = np.linalg.solve(m, tau - _bias(plant, q, zero))

    _assert_exact(engine.compute_ztcf(q, v), ztcf)
    _assert_exact(_control_acceleration(engine, q, v, tau), zvcf)
    _assert_exact(engine.compute_zvcf_v2(q, v, tau), zvcf)
    # The gravity-only path is zvbl/1 = a(q, 0, 0): dissipation vanishes at v = 0.
    _assert_exact(engine.compute_zvbl(q), zvbl)
    _assert_exact(ztcf + zvcf, a_full)
    _assert_exact(zvbl + zvcf, zvcp)
    # zvcp/1 through the engine's own full-state path at v = 0.
    engine.set_state(q, zero)
    zvcp_engine = (
        engine.compute_drift_acceleration() + engine.compute_control_acceleration(tau)
    )
    _assert_exact(zvcp_engine, zvcp)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_zvcf_is_velocity_and_live_state_independent(
    engine_and_plant: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, plant = engine_and_plant
    expected = np.linalg.solve(_mass_matrix(plant, q), tau)
    zvbl = np.linalg.solve(_mass_matrix(plant, q), -_bias(plant, q, np.zeros(2)))
    for other_v in [v, -3.0 * v + 1.0, np.zeros(2)]:
        _assert_exact(_control_acceleration(engine, q, other_v, tau), expected)
        # a(q, v, tau) - a(q, v, 0) through the engine's own full-state path.
        engine.set_state(q, other_v)
        delta = (
            engine.compute_drift_acceleration()
            + engine.compute_control_acceleration(tau)
            - engine.compute_ztcf(q, other_v)
        )
        _assert_exact(delta, expected)
    # Counterfactual queries leave the live state untouched and ignore it.
    live_q, live_v = q + 0.7, -2.0 * v + 0.5
    engine.set_state(live_q, live_v)
    _assert_exact(engine.compute_zvbl(q), zvbl)
    engine.compute_ztcf(q, v)
    state_q, state_v = engine.get_state()
    np.testing.assert_array_equal(state_q, live_q)
    np.testing.assert_array_equal(state_v, live_v)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_drift_sub_components_and_per_actuator_split_sum_exactly(
    engine_and_plant: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, plant = engine_and_plant
    m = _mass_matrix(plant, q)
    zero = np.zeros(2)
    gravity = np.linalg.solve(m, -_bias(plant, q, zero, dissipation=False))
    coriolis = np.linalg.solve(m, -_bias(plant, q, v, gravity=False, dissipation=False))
    dissipative = np.linalg.solve(m, -plant.dissipation(v))
    # D3: gravity is H(-g); this plant has no elastic, preload, Baumgarte or
    # curvature term, so those sub-components are exact zeros. Viscous and
    # Coulomb friction together form the damping sub-component.
    _assert_exact(engine.compute_zvbl(q), gravity)
    _assert_exact(gravity + coriolis + dissipative, engine.compute_ztcf(q, v))
    # D4: per-actuator a_i = H e_i tau_i sums to zvcf/2.
    per_actuator = [
        _control_acceleration(engine, q, v, e * t)
        for e, t in zip(np.eye(2), tau, strict=True)
    ]
    for a_i, e, t in zip(per_actuator, np.eye(2), tau, strict=True):
        _assert_exact(a_i, np.linalg.solve(m, e) * t)
    _assert_exact(
        np.sum(per_actuator, axis=0), _control_acceleration(engine, q, v, tau)
    )
