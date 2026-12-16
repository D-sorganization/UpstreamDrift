"""Pinocchio closed-loop ``zvcf/2`` and 4-bar oracle (#16152 P2), offline.

Never imports ``pinocchio``: the engine wiring runs on a 4-bar stand-in ``pin``.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import src.engines.physics_engines.pinocchio.python.pinocchio_closed_loop_zvcf as cl
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.simulation_backends.constrained_ztcf_zvcf import AffineOperators

pytestmark = [pytest.mark.unit, pytest.mark.scientific]

Q = np.array([1.1, -1.9, -1.6])
TAU = np.array([0.7, -1.2, 0.4])
_OPERATORS: tuple[str, ...] = ("mass_matrix", "actuation_matrix", "constraint_jacobian")
_OPERATORS += ("bias_forces", "static_bias_forces", "jdot_v")


def _oracle(q: Any, v: Any, tau: Any) -> Any:
    return cl.evaluate_4bar_analytic_oracle(q, v, tau)


# Unit closed-loop tangent (null space of J) at 1.7 rad/s, so J V = 0.
V = 1.7 * np.linalg.svd(_oracle(Q, np.zeros(3), np.zeros(3)).constraint_jacobian)[2][-1]


def _decompose(q: Any, v: Any, tau: Any, **override: Any) -> Any:
    oracle = _oracle(q, v, tau)
    ops = {f: getattr(oracle, f) for f in _OPERATORS} | override
    linear = AffineOperators(*(ops.pop(f) for f in _OPERATORS[:3]))
    return cl.compute_pinocchio_closed_loop_decomposition(
        q, v, tau, operators=linear, **ops
    )


def test_gravity_is_the_canonical_cross_engine_constant() -> None:
    """One gravity source for every engine (#13791); no local literal."""
    np.testing.assert_array_equal(cl.GRAVITY_Z_UP, [0.0, 0.0, -float(GRAVITY_M_S2)])


close = np.testing.assert_allclose


def _inf(x: np.ndarray) -> float:
    return float(np.linalg.norm(x, np.inf))


def test_zvcf_is_pure_control_and_curvature_stays_in_ztcf() -> None:
    res, oracle = _decompose(Q, V, TAU), _oracle(Q, V, TAU)
    assert _inf(oracle.constraint_jacobian @ V) <= 1e-14  # consistent velocity
    assert _inf(oracle.jdot_v) > 1e-2  # Jdot(q, v) @ v != 0
    np.testing.assert_array_equal(oracle.gravity, [0.0, 0.0, -9.80665])
    assert _inf(oracle.constraint_jacobian @ res.a_zvcf) <= 1e-11
    close(res.a_ztcf + res.a_zvcf, res.a_full, atol=1e-10)
    close(res.a_zvcf, oracle.a_zvcf, atol=1e-9)
    close(res.a_full, oracle.a_full, atol=1e-9)
    close(res.a_ztcf, oracle.a_ztcf, atol=1e-9)
    # Curvature closes in ztcf/1: J a_ztcf = -Jdot v, and zvcf/2 ignores v.
    close(oracle.constraint_jacobian @ res.a_ztcf, -oracle.jdot_v, atol=1e-10)
    close(res.a_zvcf, _decompose(Q, 0 * V, TAU).a_zvcf, atol=1e-11)
    naive = np.linalg.solve(oracle.mass_matrix, oracle.actuation_matrix @ TAU)
    assert _inf(res.a_zvcf - naive) > 1e-2


def test_static_companions_and_zero_input() -> None:
    at_rest = _decompose(Q, np.zeros(3), TAU)
    close(at_rest.a_zvbl + at_rest.a_zvcf, at_rest.a_zvcp, atol=1e-10)
    oracle = _oracle(Q, np.zeros(3), TAU)
    close(at_rest.a_zvcp, oracle.a_full, atol=1e-9)
    close(at_rest.a_zvbl, oracle.a_zvbl, atol=1e-9)
    unforced = _decompose(Q, V, np.zeros(3))
    assert _inf(unforced.a_zvcf) <= 1e-12
    assert _inf(unforced.a_zvbl) > 1e-2


def test_zvcf_is_odd_in_tau() -> None:
    total = _decompose(Q, V, -TAU).a_zvcf + _decompose(Q, V, TAU).a_zvcf
    assert _inf(total) <= 1e-11


def test_capability_and_frozen_results() -> None:
    cap = cl.zvcf_capability()
    assert cap.mode == "direct_operator" and cap.supports_closed_chain is True
    res, oracle = _decompose(Q, V, TAU), _oracle(Q, V, TAU)
    for frozen in (res, oracle, cap):
        assert dataclasses.is_dataclass(frozen)
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(frozen, "a_zvcf", None)  # noqa: B010
    with pytest.raises(ValueError):
        res.a_zvcf[0] = 1.0  # read-only arrays, not just a frozen wrapper


def test_caller_arrays_are_unchanged() -> None:
    q, v, tau = Q.copy(), V.copy(), TAU.copy()
    oracle = _oracle(q, v, tau)
    mass = oracle.mass_matrix.copy()
    _decompose(q, v, tau, mass_matrix=mass)
    for after, before in ((q, Q), (v, V), (tau, TAU), (mass, oracle.mass_matrix)):
        np.testing.assert_array_equal(after, before)


_INDEFINITE = np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
_BAD = [("tau", [True, 0, 0]), ("tau", [1, np.nan, 0]), ("q", [1, np.inf, 0])]
_BAD += [("tau", [0.0, 0.0]), ("mass_matrix", -np.eye(3)), ("mass_matrix", np.eye(2))]
_BAD += [("mass_matrix", _INDEFINITE), ("constraint_jacobian", np.zeros((2, 2)))]
_BAD += [("bias_forces", [1.0, 2.0, np.inf])]


@pytest.mark.parametrize(("field", "bad"), _BAD)
def test_rejects_bad_inputs(field: str, bad: Any) -> None:
    state = {"q": Q, "v": V, "tau": TAU}
    operators = {} if field in state else {field: bad}
    state |= {field: bad} if field in state else {}
    with pytest.raises(cl.PinocchioClosedLoopZvcfError):
        _decompose(state["q"], state["v"], state["tau"], **operators)


@pytest.mark.parametrize("bad", [[True, 0.0, 0.0], [np.nan, 0.0, 0.0], [0.0, 0.0]])
def test_oracle_rejects_bad_inputs(bad: Any) -> None:
    with pytest.raises(cl.PinocchioClosedLoopZvcfError):
        _oracle(bad, np.zeros(3), np.zeros(3))


class _FakePin:
    """Serve the analytic 4-bar operators in Pinocchio's call shapes."""

    def crba(self, _model: Any, data: Any, q: np.ndarray) -> np.ndarray:
        data.q = q  # getConstraintsJacobian reads the configuration from data
        return np.triu(_oracle(q, 0 * q, 0 * q).mass_matrix)

    def rnea(self, _m: Any, _d: Any, q: Any, v: Any, _a: Any) -> np.ndarray:
        return _oracle(q, v, 0 * q).bias_forces

    computeJointJacobians = staticmethod(lambda *_args: None)  # noqa: N815

    def getConstraintsJacobian(self, _m: Any, d: Any, *_a: Any) -> Any:  # noqa: N802
        return _oracle(d.q, 0 * d.q, 0 * d.q).constraint_jacobian


def _engine(monkeypatch: pytest.MonkeyPatch, nq: int = 3, damping: Any = None):
    from src.engines.physics_engines.pinocchio.python import (
        pinocchio_physics_engine as module,
    )

    damping = np.zeros(3) if damping is None else damping
    data = SimpleNamespace(q=Q)
    model = SimpleNamespace(nq=nq, nv=3, damping=damping, createData=lambda: data)
    monkeypatch.setattr(module, "pin", _FakePin(), raising=False)
    engine = module.PinocchioPhysicsEngine.__new__(module.PinocchioPhysicsEngine)
    loop = [SimpleNamespace(createData=lambda: None)] * 2
    engine.__dict__.update(model=model, data=data, constraint_models=loop)
    return engine


def test_wiring_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine(monkeypatch)
    oracle = _oracle(Q, V, TAU)
    res = engine.compute_closed_loop_zvcf_decomposition(Q, V, TAU, jdot_v=oracle.jdot_v)
    close(res.a_zvcf, oracle.a_zvcf, atol=1e-9)
    close(res.a_full, oracle.a_full, atol=1e-9)


def test_wiring_damping_in_ztcf(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = _engine(monkeypatch)
    jdot_v = _oracle(Q, V, TAU).jdot_v
    base = plain.compute_closed_loop_zvcf_decomposition(Q, V, TAU, jdot_v=jdot_v)
    damped = _engine(monkeypatch, damping=np.array([0.3, 0.2, 0.1]))
    res = damped.compute_closed_loop_zvcf_decomposition(Q, V, TAU, jdot_v=jdot_v)
    close(res.a_zvcf, base.a_zvcf, atol=1e-12)
    assert _inf(res.a_ztcf - base.a_ztcf) > 1e-3


def test_wiring_rejects_open_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(cl.PinocchioClosedLoopZvcfError):
        _engine(monkeypatch, nq=4).compute_closed_loop_zvcf_decomposition(
            Q, V, TAU, jdot_v=np.zeros(2)
        )
    open_chain = _engine(monkeypatch)
    open_chain.constraint_models = []
    with pytest.raises(cl.PinocchioClosedLoopZvcfError):
        open_chain.compute_closed_loop_zvcf_decomposition(Q, V, TAU, jdot_v=np.zeros(2))
