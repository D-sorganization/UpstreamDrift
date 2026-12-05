"""Analytic oracles for ``zvcf/2`` (#16152). Tolerances stay at machine precision."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.loop_nullspace.constrained_dynamics import kkt_projector
from src.shared.python.simulation_backends.constrained_ztcf_zvcf import (
    constraint_operators,
)
from src.shared.python.simulation_backends.zvcf_v2 import (
    DRIFT_COMPONENTS,
    AdapterCapability,
    AffinePlantState,
    CounterfactualId,
    UnsupportedCounterfactualError,
    affine_counterfactuals,
    read_counterfactual_id,
    require_counterfactual_capability,
)

pytestmark = pytest.mark.unit


def _close(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


# Oracle 1: rigid pendulum (point mass m on a massless rod of length l)

_M, _L, _G, _C = 1.3, 0.9, 9.81, 0.4
_THETA, _OMEGA, _TAU = 0.7, -2.1, 3.5


def _pendulum(v: float) -> AffinePlantState:
    return AffinePlantState(
        mass=np.array([[_M * _L**2]]),
        actuation=np.eye(1),
        gravity=np.array([_M * _G * _L * np.sin(_THETA)]),
        damping=np.array([_C * v]),
    )


def test_pendulum_oracle_matches_closed_form() -> None:
    inertia = _M * _L**2
    out = affine_counterfactuals(_pendulum(_OMEGA), np.array([_TAU]))
    gravity_accel = -_G * np.sin(_THETA) / _L
    _close(out.zvcf, np.array([_TAU / inertia]))
    _close(out.ztcf, np.array([gravity_accel - _C * _OMEGA / inertia]))
    _close(out.zvbl, np.array([gravity_accel]))
    _close(out.zvcp, np.array([gravity_accel + _TAU / inertia]))
    _close(
        out.full,
        np.array([(_TAU - _M * _G * _L * np.sin(_THETA) - _C * _OMEGA) / inertia]),
    )
    _close(out.drift["damping"], np.array([-_C * _OMEGA / inertia]))
    static = affine_counterfactuals(_pendulum(0.0), np.array([_TAU]))
    _close(out.zvcf, static.zvcf)  # H is velocity-independent


# Oracle 2: flexible shaft with spring k and preload p (relative coordinates)

_I1, _I2, _K, _P, _D = 0.8, 0.15, 40.0, 2.5, 0.3
_DELTA, _DELTA_DOT, _TAU_HUB = 0.05, 1.2, 6.0


def _shaft(delta_dot: float) -> AffinePlantState:
    return AffinePlantState(
        mass=np.array([[_I1 + _I2, _I2], [_I2, _I2]]),
        actuation=np.array([[1.0], [0.0]]),
        elastic=np.array([0.0, _K * _DELTA]),
        damping=np.array([0.0, _D * delta_dot]),
        preload=np.array([0.0, _P]),
    )


def test_shaft_oracle_books_spring_and_preload_in_drift_only() -> None:
    out = affine_counterfactuals(_shaft(_DELTA_DOT), np.array([_TAU_HUB]))
    minv = np.array([[1.0, -1.0], [-1.0, (_I1 + _I2) / _I2]]) / _I1
    _close(out.zvcf, np.array([_TAU_HUB / _I1, -_TAU_HUB / _I1]))
    _close(out.drift["elastic"], minv @ np.array([0.0, -_K * _DELTA]))
    _close(out.drift["preload"], minv @ np.array([0.0, _P]))
    _close(out.drift["damping"], minv @ np.array([0.0, -_D * _DELTA_DOT]))
    static_expected = minv @ np.array([0.0, _P - _K * _DELTA])
    _close(out.zvbl, static_expected)
    _close(out.zvcp, static_expected + out.zvcf)
    # The #14943 gravity-only M^-1(-g) is zero here; zvbl/1 is not.
    _close(out.drift["gravity"], np.zeros(2))
    assert np.linalg.norm(out.zvbl) > 1.0


# Oracle 3: four-bar, absolute link angles, unequal inertias, Jdot v != 0

_L1, _L2, _L3 = 0.5, 1.1, 0.8
_ALPHA = 7.0  # Baumgarte gain: beta = 2 alpha J v + alpha^2 phi


def _fourbar_terms(q: np.ndarray, v: np.ndarray, ground: float) -> tuple:
    s, c = np.sin(q), np.cos(q)
    lengths = np.array([_L1, _L2, -_L3])
    jac = np.vstack([-lengths * s, lengths * c])
    phi = np.array([lengths @ c - ground, lengths @ s])
    jdot_v = np.array([-(lengths * c) @ v**2, -(lengths * s) @ v**2])
    return jac, phi, jdot_v


def _fourbar(q: np.ndarray, v: np.ndarray, ground: float) -> AffinePlantState:
    jac, phi, jdot_v = _fourbar_terms(q, v, ground)
    mass = np.array([[0.9, 0.12, 0.0], [0.12, 0.35, -0.05], [0.0, -0.05, 2.2]])
    return AffinePlantState(
        mass=mass,
        actuation=np.eye(3),
        gravity=np.array([4.1, -1.3, 2.7]) * np.cos(q),
        coriolis=np.array([0.11, -0.07, 0.04]) * v**2,
        constraint_jacobian=jac,
        constraint_curvature=jdot_v,
        baumgarte=2.0 * _ALPHA * (jac @ v) + _ALPHA**2 * phi,
        baumgarte_static=_ALPHA**2 * phi,
    )


def _null_space_accel(
    plant: AffinePlantState, force: np.ndarray, rhs_drift: np.ndarray
) -> np.ndarray:
    """Null-space oracle: ``a = g_p + N (N^T M N)^-1 N^T (f - M g_p)``."""
    jac, mass = plant.constraint_jacobian, plant.mass
    _, _, vt = np.linalg.svd(jac)
    basis = vt[jac.shape[0] :].T
    particular = -np.linalg.lstsq(jac, rhs_drift, rcond=None)[0]
    reduced = basis.T @ mass @ basis
    return particular + basis @ np.linalg.solve(
        reduced, basis.T @ (force - mass @ particular)
    )


def _fourbar_case() -> tuple[AffinePlantState, AffinePlantState]:
    t1, t2 = 0.9, 0.2
    t3 = np.arcsin((_L1 * np.sin(t1) + _L2 * np.sin(t2)) / _L3)
    ground = _L1 * np.cos(t1) + _L2 * np.cos(t2) - _L3 * np.cos(t3)
    q = np.array([t1, t2, t3 + 1e-3])  # 1e-3 rad drift: phi, Baumgarte != 0
    v = np.array([1.4, -0.6, 2.3])
    return _fourbar(q, v, ground), _fourbar(q, np.zeros(3), ground)


def test_fourbar_oracle_matches_null_space_method() -> None:
    plant, static = _fourbar_case()
    tau = np.array([3.0, -1.5, 0.8])
    assert np.linalg.norm(plant.constraint_curvature) > 0.5  # Jdot v != 0
    assert np.linalg.norm(plant.baumgarte_static) > 0.0
    out = affine_counterfactuals(plant, tau)
    f0 = -plant.gravity - plant.coriolis
    drift_rhs = plant.constraint_curvature + plant.baumgarte
    _close(out.ztcf, _null_space_accel(plant, f0, drift_rhs))
    _close(out.zvcf, _null_space_accel(plant, tau, np.zeros(2)))
    _close(out.full, _null_space_accel(plant, f0 + tau, drift_rhs))
    _close(out.zvbl, _null_space_accel(static, -static.gravity, static.baumgarte))
    _close(
        out.zvcp,
        _null_space_accel(static, -static.gravity + tau, static.baumgarte),
    )


def test_fourbar_affine_identities_and_sub_component_sums() -> None:
    plant, _ = _fourbar_case()
    tau = np.array([3.0, -1.5, 0.8])
    out = affine_counterfactuals(plant, tau)
    _close(out.ztcf + out.zvcf, out.full)
    _close(out.zvbl + out.zvcf, out.zvcp)
    assert tuple(out.drift) == DRIFT_COMPONENTS
    _close(sum(out.drift.values()), out.ztcf)
    _close(out.per_actuator.sum(axis=1), out.zvcf)
    _close(plant.constraint_jacobian @ out.zvcf, np.zeros(2))
    # The #14943 unprojected M^-1 tau is not the control component here.
    assert np.linalg.norm(out.zvcf - np.linalg.solve(plant.mass, tau)) > 0.1


def test_constraint_operators_reduce_to_minv_without_constraints() -> None:
    mass = np.array([[2.0, 0.3], [0.3, 1.0]])
    h_op, g_op = constraint_operators(mass, np.zeros((0, 2)))
    _close(h_op, np.linalg.inv(mass))
    assert g_op.shape == (2, 0)


# Versioned identifiers and the adapter capability contract (D2, D5)


def test_versioned_identifiers_and_legacy_read() -> None:
    assert {i.value for i in CounterfactualId} == {
        "ztcf/1",
        "zvcf/2",
        "zvbl/1",
        "zvcp/1",
        "zvcf/1",
    }
    legacy = read_counterfactual_id(None)
    assert legacy is CounterfactualId.ZVCF_V1_LEGACY
    assert legacy is not CounterfactualId.ZVBL_V1
    doc = CounterfactualId.ZVCF_V1_LEGACY.__doc__.casefold()
    assert "11553" in doc and "control" in doc and "zvbl/1" in doc
    assert "zvcf_acceleration" in doc
    assert read_counterfactual_id("zvcf/2") is CounterfactualId.ZVCF_V2
    assert not CounterfactualId.ZVCF_V1_LEGACY.writable
    assert CounterfactualId.ZVCF_V2.writable
    with pytest.raises(ValueError, match="unknown counterfactual identifier"):
        read_counterfactual_id("zvcf/3")
    out = affine_counterfactuals(_pendulum(_OMEGA), np.array([_TAU]))
    assert {k: v.value for k, v in out.tags.items()} == {
        "ztcf": "ztcf/1",
        "zvcf": "zvcf/2",
        "zvbl": "zvbl/1",
        "zvcp": "zvcp/1",
    }


def test_capability_contract_fails_closed() -> None:
    assert {c.value for c in AdapterCapability} == {
        "direct_operator",
        "same_branch",
        "unsupported",
    }
    require_counterfactual_capability(
        AdapterCapability.DIRECT_OPERATOR, sub_components=True
    )
    require_counterfactual_capability(AdapterCapability.SAME_BRANCH)
    with pytest.raises(UnsupportedCounterfactualError):
        require_counterfactual_capability(AdapterCapability.UNSUPPORTED)
    with pytest.raises(UnsupportedCounterfactualError, match="sub-components"):
        require_counterfactual_capability(
            AdapterCapability.SAME_BRANCH, sub_components=True
        )


def test_plant_state_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="actuation"):
        AffinePlantState(mass=np.eye(2), actuation=np.eye(3))
    with pytest.raises(ValueError, match="tau"):
        affine_counterfactuals(_pendulum(_OMEGA), np.array([1.0, 2.0]))


def test_near_redundant_closure_keeps_the_affine_identity() -> None:
    """Ill-conditioned rank-2 closure matches kkt_projector and ztcf + zvcf == full."""
    eps = 1e-7
    mass = np.array([[0.9, 0.12, 0.0], [0.12, 0.35, -0.05], [0.0, -0.05, 2.2]])
    jac = np.array([[1.0, 0.0, 0.0], [1.0 - eps, eps, 0.0]])
    h_op, _g = constraint_operators(mass, jac)
    _close(h_op, kkt_projector(mass, jac))
    plant = AffinePlantState(
        mass=mass,
        actuation=np.eye(3),
        gravity=np.ones(3),
        constraint_jacobian=jac,
    )
    out = affine_counterfactuals(plant, np.ones(3))
    _close(out.ztcf + out.zvcf, out.full)
