"""ADR-0062 parity oracle for the Pinocchio engine on tree models (#16152, P2).

ADR-0062 lists Pinocchio as ``direct_operator`` for tree models: ``H = M^-1``
from CRBA and ``B = I`` for fully actuated revolute chains. The decomposition
at a fixed state ``(q, v)`` with input ``tau`` is therefore exact:

    ztcf/1 = a(q, v, 0)   = -M^-1 (C(q, v) v + g(q) + D v)
    zvcf/2 = a(q, v, tau) - a(q, v, 0) = H B tau = M^-1 tau
    zvbl/1 = a(q, 0, 0)   = -M^-1 g(q)
    zvcp/1 = a(q, 0, tau) = zvbl/1 + zvcf/2

The fixture is a planar three-link revolute chain (arm, hand, club) written as
URDF, with every link's COM offset along the link and its own COM inertia.
The oracle never calls Pinocchio: it sums Newton-Euler moments of each distal
body about each joint, recovering ``M`` column by column and the bias by
direct evaluation. No finite differences are used, so every comparison is held
at machine precision.

``D`` is the diagonal of URDF ``<dynamics damping=...>`` coefficients, which
Pinocchio parses into ``model.damping`` but ``aba`` does not apply. ADR-0062
places viscous damping in ZTCF only, as the D3 damping sub-component; it is
zero at ``v = 0``, so ``zvbl/1`` and ``zvcf/2`` do not change. The "damped"
chain pins that the engine adds ``-D v`` to its drift and ZTCF. The fixtures
declare no Coulomb ``friction``, which this oracle does not certify.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pytest

pytest.importorskip("pinocchio")

from src.engines.physics_engines.pinocchio.python.pinocchio_physics_engine import (  # noqa: E402,E501
    PinocchioPhysicsEngine,
)

# The conftest adds ``live_simulation``, so the opt-in Pinocchio lane
# (``live_simulation and requires_pinocchio``) collects this file.
pytestmark = [
    pytest.mark.requires_pinocchio,
    pytest.mark.integration,
    pytest.mark.scientific,
]

# Machine precision. Never widened to pass (ADR-0062, Validation).
RTOL = 1e-12
ATOL = 1e-12

# Pinocchio's default gravity is (0, 0, -9.81).
G = 9.81


@dataclass(frozen=True)
class _Link:
    """Planar link: length to the next joint, mass, COM offset, COM inertia."""

    length: float
    mass: float
    com: float
    inertia: float
    damping: float = 0.0


CHAINS = {
    "golfer": (
        _Link(length=0.62, mass=5.3, com=0.27, inertia=0.19),
        _Link(length=0.09, mass=0.6, com=0.04, inertia=8e-4),
        _Link(length=1.10, mass=0.40, com=0.71, inertia=0.031),
    ),
    "skewed": (
        _Link(length=0.40, mass=1.7, com=0.31, inertia=0.05),
        _Link(length=0.85, mass=3.9, com=0.22, inertia=0.41),
        _Link(length=0.30, mass=0.25, com=0.30, inertia=2e-3),
    ),
    "damped": (
        _Link(length=0.62, mass=5.3, com=0.27, inertia=0.19, damping=1.5),
        _Link(length=0.09, mass=0.6, com=0.04, inertia=8e-4, damping=0.5),
        _Link(length=1.10, mass=0.40, com=0.71, inertia=0.031, damping=2.0),
    ),
}

STATES = [
    (
        np.array([0.35, -0.2, 0.9]),
        np.array([0.5, -0.3, 2.0]),
        np.array([1.2, -0.4, 0.3]),
    ),
    (
        np.array([-1.1, 2.4, -0.7]),
        np.array([-3.0, 7.5, -12.0]),
        np.array([-25.0, 3.5, 1.1]),
    ),
    (
        np.array([2.9, -0.05, 1.6]),
        np.array([0.0, 0.0, 0.0]),
        np.array([0.0, 0.8, -0.2]),
    ),
]


def _urdf(chain: tuple[_Link, ...]) -> str:
    """Revolute joints about +x; links hang along -z at q = 0."""
    parts = ['<robot name="planar_chain"><link name="base"/>']
    parent, offset = "base", 0.0
    for i, link in enumerate(chain):
        name = f"link{i}"
        # Out-of-plane inertias only need to be a valid tensor; the x-axis
        # entry is the planar COM inertia the oracle uses.
        parts.append(
            f'<link name="{name}"><inertial><origin xyz="0 0 {-link.com!r}"/>'
            f'<mass value="{link.mass!r}"/><inertia ixx="{link.inertia!r}" '
            f'ixy="0" ixz="0" iyy="{link.inertia!r}" iyz="0" '
            f'izz="{link.inertia / 10!r}"/></inertial></link>'
        )
        parts.append(
            f'<joint name="joint{i}" type="revolute"><parent link="{parent}"/>'
            f'<child link="{name}"/><origin xyz="0 0 {-offset!r}"/>'
            '<axis xyz="1 0 0"/>'
            '<limit lower="-100" upper="100" effort="1e6" velocity="1e6"/>'
            f'<dynamics damping="{link.damping!r}"/></joint>'
        )
        parent, offset = name, link.length
    parts.append("</robot>")
    return "".join(parts)


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _rnea(
    chain: tuple[_Link, ...],
    q: np.ndarray,
    v: np.ndarray,
    a: np.ndarray,
    *,
    gravity: bool = True,
    damping: bool = True,
) -> np.ndarray:
    """Joint torques from Newton-Euler moment balance of the distal bodies.

    In the (y, z) plane, angles are measured from the downward vertical and
    positive about +x; ``q[i]`` is relative to link ``i - 1``. ``u_i`` points
    along link ``i`` and ``n_i = du_i/dphi_i``. The torque at joint ``j`` is the
    sum, over every body ``k >= j``, of
    ``I_k alpha_k + (c_k - p_j) x m_k (a_k - g)``, plus the joint's viscous
    damping ``D_j v_j`` when ``damping`` is set.
    """
    phi, omega, alpha = np.cumsum(q), np.cumsum(v), np.cumsum(a)
    u = [np.array([np.sin(p), -np.cos(p)]) for p in phi]
    n = [np.array([np.cos(p), np.sin(p)]) for p in phi]
    g_vec = np.array([0.0, -G if gravity else 0.0])

    joint_pos, joint_acc = [np.zeros(2)], [np.zeros(2)]
    com_pos, com_force = [], []
    for i, link in enumerate(chain):

        def point(r: float, i: int = i) -> tuple[np.ndarray, np.ndarray]:
            return r * u[i], r * (alpha[i] * n[i] - omega[i] ** 2 * u[i])

        r_c, a_c = point(link.com)
        com_pos.append(joint_pos[i] + r_c)
        com_force.append(link.mass * (joint_acc[i] + a_c - g_vec))
        r_j, a_j = point(link.length)
        joint_pos.append(joint_pos[i] + r_j)
        joint_acc.append(joint_acc[i] + a_j)

    tau = np.zeros(len(chain))
    for j in range(len(chain)):
        for k in range(j, len(chain)):
            tau[j] += chain[k].inertia * alpha[k] + _cross(
                com_pos[k] - joint_pos[j], com_force[k]
            )
    return tau + _damping(chain) * v if damping else tau


def _damping(chain: tuple[_Link, ...]) -> np.ndarray:
    return np.array([link.damping for link in chain])


def _mass_matrix(chain: tuple[_Link, ...], q: np.ndarray) -> np.ndarray:
    zero = np.zeros(len(chain))
    columns = [_rnea(chain, q, zero, e, gravity=False) for e in np.eye(len(chain))]
    return np.column_stack(columns)


def _bias(
    chain: tuple[_Link, ...], q: np.ndarray, v: np.ndarray, **kw: bool
) -> np.ndarray:
    return _rnea(chain, q, v, np.zeros(len(chain)), **kw)


@pytest.fixture(params=sorted(CHAINS))
def engine_and_chain(request: pytest.FixtureRequest) -> tuple:
    chain = CHAINS[request.param]
    engine = PinocchioPhysicsEngine()
    engine.load_from_string(_urdf(chain), extension="urdf")
    return engine, chain


def _assert_exact(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_engine_plant_matches_independent_newton_euler(
    engine_and_chain: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, chain = engine_and_chain
    m = _mass_matrix(chain, q)
    engine.set_state(q, v)
    _assert_exact(engine.compute_mass_matrix(), m)
    # compute_bias_forces is RNEA's C v + g; damping is not part of it.
    _assert_exact(engine.compute_bias_forces(), _bias(chain, q, v, damping=False))
    _assert_exact(engine.compute_gravity_forces(), _bias(chain, q, np.zeros(3)))


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_counterfactuals_match_adr_0062_closed_forms(
    engine_and_chain: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, chain = engine_and_chain
    zero = np.zeros(3)
    m = _mass_matrix(chain, q)
    a_full = np.linalg.solve(m, tau - _bias(chain, q, v))
    ztcf = np.linalg.solve(m, -_bias(chain, q, v))
    zvcf = np.linalg.solve(m, tau)  # H B tau with H = M^-1, B = I
    zvbl = np.linalg.solve(m, -_bias(chain, q, zero))
    zvcp = np.linalg.solve(m, tau - _bias(chain, q, zero))

    _assert_exact(engine.compute_ztcf(q, v), ztcf)
    engine.set_state(q, v)
    _assert_exact(engine.compute_drift_acceleration(), ztcf)
    _assert_exact(engine.compute_control_acceleration_at_state(q, tau), zvcf)
    _assert_exact(engine.compute_gravity_only_acceleration(q), zvbl)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        _assert_exact(engine.compute_zvcf(q), zvbl)
    _assert_exact(ztcf + zvcf, a_full)
    _assert_exact(zvbl + zvcf, zvcp)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_zvcf_is_velocity_and_live_state_independent(
    engine_and_chain: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, chain = engine_and_chain
    m = _mass_matrix(chain, q)
    expected = np.linalg.solve(m, tau)
    zvbl = np.linalg.solve(m, -_bias(chain, q, np.zeros(3)))
    ztcf = np.linalg.solve(m, -_bias(chain, q, v))
    for live_q, live_v in [(q, v), (q + 0.7, -3.0 * v + 1.0), (-q, np.zeros(3))]:
        engine.set_state(live_q, live_v)
        _assert_exact(engine.compute_control_acceleration_at_state(q, tau), expected)
        _assert_exact(engine.compute_gravity_only_acceleration(q), zvbl)
        _assert_exact(engine.compute_ztcf(q, v), ztcf)
        state_q, state_v = engine.get_state()
        np.testing.assert_array_equal(state_q, live_q)
        np.testing.assert_array_equal(state_v, live_v)
        # a(q, v, tau) - a(q, v, 0) through the engine's full-state path.
        engine.set_state(q, v)
        _assert_exact(engine.compute_control_acceleration(tau), expected)


@pytest.mark.parametrize(("q", "v", "tau"), STATES)
def test_drift_sub_components_and_per_actuator_split_sum_exactly(
    engine_and_chain: tuple, q: np.ndarray, v: np.ndarray, tau: np.ndarray
) -> None:
    engine, chain = engine_and_chain
    m = _mass_matrix(chain, q)
    gravity = np.linalg.solve(m, -_bias(chain, q, np.zeros(3)))
    coriolis = np.linalg.solve(m, -_bias(chain, q, v, gravity=False, damping=False))
    damping = np.linalg.solve(m, -_damping(chain) * v)
    # D3: a tree with no springs or preload has gravity, Coriolis and viscous
    # damping; elastic, preload, Baumgarte and curvature are exact zeros.
    _assert_exact(engine.compute_gravity_only_acceleration(q), gravity)
    _assert_exact(gravity + coriolis + damping, engine.compute_ztcf(q, v))
    # D4: per-actuator a_i = H e_i tau_i sums to zvcf/2.
    per_actuator = [
        engine.compute_control_acceleration_at_state(q, e * t)
        for e, t in zip(np.eye(3), tau, strict=True)
    ]
    for a_i, e, t in zip(per_actuator, np.eye(3), tau, strict=True):
        _assert_exact(a_i, np.linalg.solve(m, e) * t)
    _assert_exact(
        np.sum(per_actuator, axis=0),
        engine.compute_control_acceleration_at_state(q, tau),
    )
