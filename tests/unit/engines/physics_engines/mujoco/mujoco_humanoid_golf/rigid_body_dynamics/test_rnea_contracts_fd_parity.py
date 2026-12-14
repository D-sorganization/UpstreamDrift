"""RNEA design-by-contract and finite-difference numerical-parity tests.

The finite-difference reference reconstructs inverse dynamics from the
Lagrangian

    tau = M(q) qdd + [dM/dt] qd - 0.5 d/dq (qd^T M qd) + dU/dq

with ``M(q)`` from CRBA, its q-derivatives by central differences, and the
potential energy ``U(q)`` from an independent forward-kinematics walk over
the same kinematic tree. RNEA must reproduce that reference across
multi-DOF serial and branched chains.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.rigid_body_dynamics.crba import (
    crba,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.rigid_body_dynamics.rnea import (
    rnea,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.spatial_algebra import (
    jcalc,
    mci,
    xtrans,
)

pytestmark = pytest.mark.unit

FD_STEP = 1e-6
PARITY_ATOL = 1e-6
PARITY_RTOL = 1e-6


def _spatial_inertia(
    mass: float, com: list[float], diagonal: list[float]
) -> np.ndarray:
    return mci(
        mass,
        np.asarray(com, dtype=float),
        np.diag(np.asarray(diagonal, dtype=float)),
    )


def _serial_3r_model() -> dict:
    """Planar 3R serial chain with link offsets."""
    return {
        "NB": 3,
        "parent": np.array([-1, 0, 1]),
        "jtype": ["Rz", "Rz", "Rz"],
        "Xtree": [
            xtrans(np.eye(3), np.zeros(3)),
            xtrans(np.eye(3), np.array([0.4, 0.0, 0.0])),
            xtrans(np.eye(3), np.array([0.35, 0.0, 0.05])),
        ],
        "I": [
            _spatial_inertia(5.0, [0.2, 0.0, 0.0], [0.05, 0.06, 0.04]),
            _spatial_inertia(3.0, [0.18, 0.02, 0.0], [0.03, 0.04, 0.02]),
            _spatial_inertia(1.5, [0.12, 0.0, 0.0], [0.01, 0.012, 0.008]),
        ],
        "gravity": np.array([0.0, 0.0, 0.0, 0.0, 0.0, -9.80665]),
    }


def _branched_mixed_model() -> dict:
    """Branched 4-body tree mixing revolute and prismatic joints."""
    return {
        "NB": 4,
        "parent": np.array([-1, 0, 1, 0]),
        "jtype": ["Ry", "Rx", "Rz", "Pz"],
        "Xtree": [
            xtrans(np.eye(3), np.zeros(3)),
            xtrans(np.eye(3), np.array([0.3, 0.0, 0.1])),
            xtrans(np.eye(3), np.array([0.25, 0.05, 0.0])),
            xtrans(np.eye(3), np.array([0.0, 0.2, 0.15])),
        ],
        "I": [
            _spatial_inertia(4.0, [0.25, 0.0, 0.0], [0.04, 0.05, 0.03]),
            _spatial_inertia(2.5, [0.15, 0.0, 0.0], [0.02, 0.03, 0.01]),
            _spatial_inertia(1.5, [0.1, 0.02, 0.0], [0.01, 0.012, 0.008]),
            _spatial_inertia(1.0, [0.0, 0.0, 0.05], [0.005, 0.006, 0.004]),
        ],
        "gravity": np.array([0.0, 0.0, 0.0, 0.0, 0.0, -9.80665]),
    }


_MODEL_FACTORIES = [_serial_3r_model, _branched_mixed_model]


def _fd_gradient(function, q: np.ndarray) -> np.ndarray:
    gradient = np.empty(q.size)
    for i in range(q.size):
        delta = np.zeros(q.size)
        delta[i] = FD_STEP
        gradient[i] = (function(q + delta) - function(q - delta)) / (2.0 * FD_STEP)
    return gradient


def _fd_mass_derivatives(model: dict, q: np.ndarray) -> np.ndarray:
    """``derivatives[k] = dM/dq_k`` by central differences of CRBA."""
    derivatives = np.empty((q.size, q.size, q.size))
    for k in range(q.size):
        delta = np.zeros(q.size)
        delta[k] = FD_STEP
        derivatives[k] = (crba(model, q + delta) - crba(model, q - delta)) / (
            2.0 * FD_STEP
        )
    return derivatives


def _body_com_positions(model: dict, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-frame COM of every body, from the ``Xup`` transform chain."""
    nb = model["NB"]
    rotations = [np.eye(3)] * nb
    origins = [np.zeros(3)] * nb
    coms = np.empty((nb, 3))
    masses = np.empty(nb)
    for i in range(nb):
        xj_transform, _, _ = jcalc(model["jtype"][i], float(q[i]))
        xup = xj_transform @ np.asarray(model["Xtree"][i], dtype=float)
        e_rot = xup[:3, :3]
        r_skew = -e_rot.T @ xup[3:, :3]
        r = np.array([r_skew[2, 1], r_skew[0, 2], r_skew[1, 0]])
        parent = int(model["parent"][i])
        if parent == -1:
            rotations[i] = e_rot.T
            origins[i] = r
        else:
            rotations[i] = rotations[parent] @ e_rot.T
            origins[i] = origins[parent] + rotations[parent] @ r
        inertia = np.asarray(model["I"][i], dtype=float)
        masses[i] = inertia[3, 3]
        c_skew = inertia[:3, 3:] / masses[i]
        c = np.array([c_skew[2, 1], c_skew[0, 2], c_skew[1, 0]])
        coms[i] = origins[i] + rotations[i] @ c
    return coms, masses


def _potential_energy(model: dict, q: np.ndarray) -> float:
    coms, masses = _body_com_positions(model, q)
    g_linear = np.asarray(model["gravity"], dtype=float)[3:]
    return -float(np.sum(masses * (coms @ g_linear)))


def _finite_difference_tau(
    model: dict, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray
) -> np.ndarray:
    mass_matrix = crba(model, q)
    mass_derivatives = _fd_mass_derivatives(model, q)
    gravity_torque = _fd_gradient(
        lambda position: _potential_energy(model, position), q
    )
    # d/dt(M qd) with Mdot = sum_k dM/dq_k qd_k
    mdot_qd = np.einsum("kij,j,k->i", mass_derivatives, qd, qd)
    # dT/dq_i = 0.5 qd^T dM/dq_i qd
    kinetic_gradient = 0.5 * np.einsum("ijk,j,k->i", mass_derivatives, qd, qd)
    return mass_matrix @ qdd + mdot_qd - kinetic_gradient + gravity_torque


@pytest.mark.parametrize("factory", _MODEL_FACTORIES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rnea_matches_finite_difference_lagrangian(factory, seed: int) -> None:
    model = factory()
    rng = np.random.default_rng(seed)
    n = model["NB"]
    q = rng.uniform(-1.2, 1.2, n)
    qd = rng.uniform(-1.5, 1.5, n)
    qdd = rng.uniform(-2.0, 2.0, n)

    expected = _finite_difference_tau(model, q, qd, qdd)
    actual = rnea(model, q, qd, qdd)

    np.testing.assert_allclose(actual, expected, atol=PARITY_ATOL, rtol=PARITY_RTOL)


@pytest.mark.parametrize("factory", _MODEL_FACTORIES)
def test_rnea_zero_velocity_matches_mass_matrix_and_gravity(factory) -> None:
    model = factory()
    rng = np.random.default_rng(7)
    n = model["NB"]
    q = rng.uniform(-1.0, 1.0, n)
    qdd = rng.uniform(-1.0, 1.0, n)

    expected = crba(model, q) @ qdd + rnea(model, q, np.zeros(n), np.zeros(n))
    actual = rnea(model, q, np.zeros(n), qdd)

    np.testing.assert_allclose(actual, expected, atol=PARITY_ATOL, rtol=PARITY_RTOL)


@pytest.mark.parametrize("field", ["q", "qd", "qdd"])
def test_rnea_rejects_non_finite_joint_state(field: str) -> None:
    model = _branched_mixed_model()
    n = model["NB"]
    arguments = {"q": np.zeros(n), "qd": np.zeros(n), "qdd": np.zeros(n)}
    arguments[field] = arguments[field].copy()
    arguments[field][1] = np.nan

    with pytest.raises(ValueError, match=f"{field} must be finite"):
        rnea(model, arguments["q"], arguments["qd"], arguments["qdd"])


def test_rnea_rejects_inconsistent_model_lengths() -> None:
    model = _branched_mixed_model()
    model["parent"] = model["parent"][:3]

    with pytest.raises(ValueError, match="parent"):
        rnea(model, np.zeros(4), np.zeros(4), np.zeros(4))


def test_rnea_rejects_parent_out_of_topological_order() -> None:
    model = _branched_mixed_model()
    model["parent"] = np.array([-1, 2, 0, 0])

    with pytest.raises(ValueError, match="parent"):
        rnea(model, np.zeros(4), np.zeros(4), np.zeros(4))


def test_rnea_rejects_non_finite_model_inertia() -> None:
    model = _branched_mixed_model()
    model["I"][2] = np.full((6, 6), np.nan)

    with pytest.raises(ValueError, match="I"):
        rnea(model, np.zeros(4), np.zeros(4), np.zeros(4))


def test_rnea_rejects_external_force_shape() -> None:
    model = _branched_mixed_model()

    with pytest.raises(ValueError, match="f_ext"):
        rnea(
            model,
            np.zeros(4),
            np.zeros(4),
            np.zeros(4),
            f_ext=np.zeros((6, 3)),
        )
