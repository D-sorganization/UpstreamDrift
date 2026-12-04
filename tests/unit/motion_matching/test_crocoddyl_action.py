"""Unit tests for the engine-free parts of the Crocoddyl action layer (MS-31).

A one-dof fake plant (mass-spring-damper with an actuated effort) stands in
for the Pinocchio plant so the linearly implicit rollout and the tracking
warm start can be checked without any engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.linalg import block_diag

from src.engines.physics_engines.pinocchio.python.crocoddyl_action import (
    INFEASIBLE_COST,
    NodeIntegration,
    TrackingOptions,
    implicit_euler_rollout,
    implicit_euler_substeps,
    make_action_models,
    rk45_node_step,
    tracking_rollout,
)
from src.engines.physics_engines.pinocchio.python.crocoddyl_problem import (
    FitWeights,
    MarkerTargets,
)
from src.shared.python.contracts import PreconditionError

pytestmark = pytest.mark.unit


@dataclass
class _Derivatives:
    dq: np.ndarray
    dv: np.ndarray
    deffort: np.ndarray


class FakePlant:
    """q'' = -k q - c v + u with one actuated coordinate and one unactuated."""

    def __init__(self, k: float = 100.0, c: float = 8000.0) -> None:
        self.n = 2
        self.actuated = np.array([False, True])
        self.lower = np.array([-np.inf, -np.inf])
        self.upper = np.array([np.inf, np.inf])
        self.k = k
        self.c = c

    def acceleration(self, q: np.ndarray, v: np.ndarray, tau: np.ndarray) -> np.ndarray:
        return -self.k * q - self.c * v + tau

    def derivatives(
        self, q: np.ndarray, v: np.ndarray, tau: np.ndarray
    ) -> _Derivatives:
        return _Derivatives(-self.k * np.eye(2), -self.c * np.eye(2), np.eye(2))

    def effort_vector(self, u: np.ndarray) -> np.ndarray:
        tau = np.zeros(2)
        tau[self.actuated] = u
        return tau


def test_implicit_rollout_is_stable_where_explicit_euler_is_not() -> None:
    plant = FakePlant()
    dt = 1.0 / 360.0
    us = np.zeros((200, 1))
    q, v = implicit_euler_rollout(plant, np.array([0.1, 0.1]), np.zeros(2), us, dt)
    assert np.isfinite(q).all()
    assert np.abs(q[-1]).max() < 0.1  # heavily damped, decays
    # explicit Euler with c*dt = 22 diverges
    q_e, v_e = np.array([0.1, 0.1]), np.zeros(2)
    for _ in range(10):
        v_e = v_e + dt * plant.acceleration(q_e, v_e, np.zeros(2))
        q_e = q_e + dt * v_e
    assert np.abs(q_e).max() > 1.0


def test_tracking_rollout_follows_reference_within_bounds() -> None:
    plant = FakePlant(k=0.0, c=0.0)
    dt = 1.0 / 360.0
    t = np.arange(60) * dt
    q_ref = np.stack([np.zeros_like(t), 0.05 * np.sin(2 * np.pi * 2 * t)], axis=1)
    v_ref = np.gradient(q_ref, dt, axis=0)
    a_ref = np.gradient(v_ref, dt, axis=0)
    q, v, us = tracking_rollout(
        plant,
        q_ref,
        v_ref,
        a_ref,
        dt,
        TrackingOptions(kp=400.0, kd=40.0, effort_bounds=np.array([50.0]), ridge=1e-8),
    )
    assert us.shape == (59, 1)
    assert np.abs(us).max() <= 50.0
    assert np.abs(q[:, 1] - q_ref[:, 1]).max() < 2e-3
    assert np.allclose(q[:, 0], 0.0)  # unactuated coordinate untouched


_DT = 1.0 / 360.0
_MAPS = np.array(
    [[[1.0, 0.2], [0.0, 1.0], [0.3, -0.4]], [[-0.5, 1.0], [0.7, 0.1], [0, 0.6]]]
)
_OFFSETS = np.array([[0.1, 0.0, 1.0], [-0.2, 0.3, 0.9]])
_K = np.array([[-50.0, 3.0], [2.0, -80.0]])
_C = np.array([[-400.0, 1.0], [0.5, -900.0]])
_SENS = np.linalg.solve(np.eye(2) - _DT * _C, np.eye(2))  # implicit-Euler S
_WEIGHTS, _BOUNDS = FitWeights(pelvis_yaw=0.5), np.array([30.0])
_X, _U = np.array([0.08, -0.2, 0.5, -1.5]), np.array([4.0])
_DATA_FIELDS = ("Fx", "Fu", "Lx", "Lu", "Lxx", "Luu", "Lxu")


class _LinearPlant:
    """q'' = K q + C v + tau with two linear markers; coordinate 1 is actuated."""

    n = 2
    actuated = np.array([False, True])
    lower = np.array([-0.05, -1.0])
    upper = np.array([0.05, 1.0])

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail

    def acceleration(self, q: Any, v: Any, tau: Any) -> np.ndarray:
        return np.full(2, np.nan) if self.fail else _K @ q + _C @ v + tau

    def derivatives(self, q: Any, v: Any, tau: Any) -> SimpleNamespace:
        return SimpleNamespace(dq=_K.copy(), dv=_C.copy(), deffort=np.eye(2))

    def markers(self, q: np.ndarray) -> np.ndarray:
        return np.einsum("mij,j->mi", _MAPS, q) + _OFFSETS

    def markers_and_jacobians(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.markers(q), _MAPS.copy()

    def effort_vector(self, u: np.ndarray) -> np.ndarray:
        return np.array([0.0, float(u[0])])


class _ActionModelAbstract:
    def __init__(self, state: Any, nu: int, nr: int) -> None:
        self.state, self.nu, self.nr = state, nu, nr


def _action_data(model: Any) -> SimpleNamespace:
    nx, nu = model.state.nx, model.nu
    shapes = ((nx, nx), (nx, nu), (nx,), (nu,), (nx, nx), (nu, nu), (nx, nu))
    data = {k: np.full(s, 7.0) for k, s in zip(_DATA_FIELDS, shapes, strict=True)}
    return SimpleNamespace(xnext=np.zeros(nx), cost=0.0, **data)


_CROCODDYL = SimpleNamespace(
    StateVector=lambda nx: SimpleNamespace(nx=nx),
    ActionModelAbstract=_ActionModelAbstract,
    ActionDataAbstract=_action_data,
)


def _targets(n_nodes: int = 3) -> MarkerTargets:
    valid = np.ones((n_nodes, 2), dtype=bool)
    valid[1:2, 0] = False
    points = np.random.default_rng(7).normal(0.0, 0.2, (n_nodes, 2, 3))
    times = np.asarray(np.arange(n_nodes) * _DT, dtype=np.float64)
    return MarkerTargets(("WaistLeft", "WaistRight"), times, points, valid, np.ones(2))


def _build(plant: Any = None, **integration: Any) -> tuple[list[Any], Any]:
    options = NodeIntegration(**integration) if integration else None
    plant = plant or _LinearPlant()
    targets = _targets()
    return make_action_models(
        _CROCODDYL, plant, targets, _WEIGHTS, _BOUNDS, _DT, options
    )


def _calc(model: Any, u: np.ndarray | None = _U) -> Any:
    data = model.createData()
    model.calc(data, _X, u)
    return data


def test_models_are_constructed_per_node_with_bounds() -> None:
    running, terminal = _build()
    assert [(m.node, m.nu, m.nr) for m in running] == [(0, 1, 1), (1, 1, 1)]
    assert (terminal.state.nx, terminal.nu, terminal.nr) == (4, 0, 1)
    np.testing.assert_array_equal(running[0].u_lb, -_BOUNDS)
    np.testing.assert_array_equal(running[1].cost_model.rows, [1])
    np.testing.assert_allclose(terminal.cost_model.marker_w, [1e4, 1e4])
    assert (terminal.cost_model.wl_i, terminal.cost_model.wr_i) == (0, 1)


@pytest.mark.parametrize("u", [_U, None])
def test_running_calc_implicit_euler_matches_formula(u: np.ndarray | None) -> None:
    model = _build(node_integrator="implicit_euler")[0][0]
    u_arr = np.zeros(1) if u is None else u
    tau = np.array([0.0, u_arr[0]])
    v_next = _X[2:] + _DT * _SENS @ (_K @ _X[:2] + _C @ _X[2:] + tau)
    data = _calc(model, u)
    np.testing.assert_allclose(data.xnext[2:], v_next, rtol=1e-12)
    np.testing.assert_allclose(data.xnext[:2], _X[:2] + _DT * v_next, rtol=1e-12)
    assert data.cost == _DT * model.cost_model.value(_X[:2], _X[2:], u_arr)


def test_running_calc_substeps_and_rk45_use_node_steppers() -> None:
    plant, tau = _LinearPlant(), np.array([0.0, _U[0]])
    sub = _build(plant, node_integrator="implicit_euler", substeps=3)[0][1]
    expected = implicit_euler_substeps(plant, _X[:2], _X[2:], tau, _DT, 3)
    np.testing.assert_array_equal(_calc(sub).xnext, np.concatenate(expected))
    rk = _build(plant, rtol=1e-9, atol=1e-11)[0][0]
    expected = rk45_node_step(plant, _X[:2], _X[2:], tau, _DT, rtol=1e-9, atol=1e-11)
    np.testing.assert_array_equal(_calc(rk).xnext, np.concatenate(expected))


@pytest.mark.parametrize("cached", [True, False])
def test_running_calc_diff_matches_formula(cached: bool) -> None:
    model = _build(node_integrator="implicit_euler")[0][0]
    data = _calc(model) if cached else model.createData()
    model.calcDiff(data, _X, _U)
    dv_dq, dv_du = _DT * _SENS @ _K, _DT * _SENS[:, [1]]
    grad, hess = model.cost_model.gradient_hessian(_X[:2])
    expected = {
        "Fx": np.block([[np.eye(2) + _DT * dv_dq, _DT * _SENS], [dv_dq, _SENS]]),
        "Fu": np.vstack([_DT * dv_du, dv_du]),
        "Lx": np.concatenate([_DT * grad, _DT * _WEIGHTS.velocity * _X[2:]]),
        "Lu": _DT * _WEIGHTS.effort * _U,
        "Lxx": _DT * block_diag(hess, _WEIGHTS.velocity * np.eye(2)),
        "Luu": _DT * _WEIGHTS.effort * np.eye(1),
        "Lxu": np.zeros((4, 1)),
    }
    for name in _DATA_FIELDS:
        np.testing.assert_allclose(getattr(data, name), expected[name], rtol=1e-12)


def test_running_model_failure_paths_are_infeasible_and_zeroed() -> None:
    plant = _LinearPlant(fail=True)
    model = _build(plant, node_integrator="implicit_euler", substeps=2)[0][0]
    data = _calc(model)
    np.testing.assert_array_equal(data.xnext, _X)
    assert (data.cost, model._cache) == (INFEASIBLE_COST, {})
    model.calcDiff(data, _X, _U)
    assert not any(getattr(data, name).any() for name in _DATA_FIELDS)


def test_terminal_model_calc_and_calc_diff() -> None:
    terminal = _build()[1]
    data = _calc(terminal, None)
    np.testing.assert_array_equal(data.xnext, _X)
    assert data.cost == terminal.cost_model.value(_X[:2], _X[2:], None)
    terminal.calcDiff(data, _X, None)
    grad, hess = terminal.cost_model.gradient_hessian(_X[:2])
    np.testing.assert_array_equal(data.Fx, np.eye(4))
    np.testing.assert_allclose(data.Lx[2:], _WEIGHTS.velocity * _X[2:])
    np.testing.assert_allclose(data.Lx[:2], grad)
    expected_lxx = block_diag(hess, _WEIGHTS.velocity * np.eye(2))
    np.testing.assert_allclose(data.Lxx, expected_lxx)


def test_option_and_model_contracts() -> None:
    with pytest.raises(PreconditionError, match="unknown node integrator"):
        NodeIntegration(node_integrator="rk4")
    with pytest.raises(PreconditionError, match="substeps must be at least 1"):
        NodeIntegration(substeps=0)
    with pytest.raises(PreconditionError, match="tracking gains must be nonnegative"):
        TrackingOptions(kp=1.0, kd=-1.0, effort_bounds=_BOUNDS, ridge=0.0)
    with pytest.raises(PreconditionError, match="dt must be positive"):
        make_action_models(_CROCODDYL, _LinearPlant(), _targets(), _WEIGHTS, _BOUNDS, 0)
