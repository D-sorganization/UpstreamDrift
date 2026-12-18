"""Failing-first TDD suite for UpstreamDrift#15008 Slice 2 (Refs #15008)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.physics.induced_accel_gravity_audit import (
    InducedAccelAuditError,
    InducedAccelFrameError,
    InducedAccelInputError,
    InducedAccelRolloutInputs,
    InducedAccelSample,
    TwoLinkPendulumParams,
    audit_induced_accel_pointwise,
    audit_induced_accel_rollout,
    two_link_analytic_decomposition,
)

pytestmark = pytest.mark.unit


def _rk4_rollout(
    q0: np.ndarray,
    qd0: np.ndarray,
    tau: np.ndarray,
    params: TwoLinkPendulumParams,
    dt: float,
    steps: int,
) -> tuple[np.ndarray, ...]:
    t = np.arange(steps + 1, dtype=np.float64) * dt
    q_tr = np.zeros((steps + 1, 2), dtype=np.float64)
    qd_tr = np.zeros((steps + 1, 2), dtype=np.float64)
    tau_tr = np.tile(tau, (steps + 1, 1))
    ag_tr = np.zeros((steps + 1, 2), dtype=np.float64)
    ac_tr = np.zeros((steps + 1, 2), dtype=np.float64)
    at_tr = np.zeros((steps + 1, 2), dtype=np.float64)
    q, qd = q0.copy(), qd0.copy()
    for k in range(steps + 1):
        s = two_link_analytic_decomposition(q, qd, tau, params)
        q_tr[k], qd_tr[k] = q, qd
        ag_tr[k], ac_tr[k], at_tr[k] = s.a_grav, s.a_cor, s.a_tau
        if k == steps:
            break

        def rhs(qq: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return vv, two_link_analytic_decomposition(qq, vv, tau, params).a_total

        k1q, k1v = rhs(q, qd)
        k2q, k2v = rhs(q + 0.5 * dt * k1q, qd + 0.5 * dt * k1v)
        k3q, k3v = rhs(q + 0.5 * dt * k2q, qd + 0.5 * dt * k2v)
        k4q, k4v = rhs(q + dt * k3q, qd + dt * k3v)
        q = q + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        qd = qd + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return t, q_tr, qd_tr, tau_tr, ag_tr, ac_tr, at_tr


def test_t1_analytic_oracle_passes_pointwise_and_preserves_buffers() -> None:
    params = TwoLinkPendulumParams()
    q = np.array([0.42, -0.78], dtype=np.float64)
    qd = np.array([2.5, -3.2], dtype=np.float64)
    tau = np.array([1.8, -0.6], dtype=np.float64)
    q_orig, qd_orig, tau_orig = q.copy(), qd.copy(), tau.copy()
    sample = two_link_analytic_decomposition(q, qd, tau, params)
    verdict = audit_induced_accel_pointwise(sample, params)
    assert verdict.passed is True
    assert verdict.gravity_sign_ok is True
    assert verdict.failed_gates == ()
    assert verdict.gravity_parity_err <= 1e-12
    assert verdict.superposition_err <= 1e-12
    assert verdict.power_energy_err <= 1e-12
    assert (
        np.array_equal(q, q_orig)
        and np.array_equal(qd, qd_orig)
        and np.array_equal(tau, tau_orig)
    )


def test_t2_catches_wrong_sign_gravity_contribution_15009() -> None:
    params = TwoLinkPendulumParams()
    q = np.array([0.35, -0.50], dtype=np.float64)
    qd = np.array([1.5, -2.0], dtype=np.float64)
    tau = np.array([0.5, -0.2], dtype=np.float64)
    ref = two_link_analytic_decomposition(q, qd, tau, params)
    buggy = InducedAccelSample(
        q=ref.q,
        qd=ref.qd,
        tau=ref.tau,
        a_grav=-ref.a_grav,  # #15009 defect: gravity added with wrong sign
        a_cor=ref.a_cor,
        a_tau=ref.a_tau,
        a_total=(-ref.a_grav) + ref.a_cor + ref.a_tau,
    )
    verdict = audit_induced_accel_pointwise(buggy, params)
    assert verdict.passed is False
    assert verdict.gravity_sign_ok is False
    assert "GRAVITY_SIGN" in verdict.failed_gates
    assert "POWER_ENERGY" in verdict.failed_gates


def test_t3_catches_superposition_mismatch() -> None:
    params = TwoLinkPendulumParams()
    ref = two_link_analytic_decomposition(
        np.array([0.2, 0.4]),
        np.array([1.0, -1.0]),
        np.array([0.0, 0.0]),
        params,
    )
    drifted = InducedAccelSample(
        q=ref.q,
        qd=ref.qd,
        tau=ref.tau,
        a_grav=ref.a_grav,
        a_cor=ref.a_cor,
        a_tau=ref.a_tau,
        a_total=ref.a_total + np.array([1e-6, 0.0], dtype=np.float64),
    )
    verdict = audit_induced_accel_pointwise(drifted, params, atol=1e-10)
    assert verdict.passed is False
    assert "SUPERPOSITION" in verdict.failed_gates


def test_t4_rollout_energy_and_impulse_pass_exact_and_fail_on_sign_flip() -> None:
    params = TwoLinkPendulumParams()
    t, q_tr, qd_tr, tau_tr, ag_tr, ac_tr, at_tr = _rk4_rollout(
        np.array([0.6, -0.5]),
        np.array([0.4, -0.3]),
        np.zeros(2),
        params,
        dt=1e-3,
        steps=200,
    )
    ok = audit_induced_accel_rollout(
        InducedAccelRolloutInputs(t, q_tr, qd_tr, tau_tr, ag_tr, ac_tr, at_tr),
        params,
    )
    assert ok.passed is True
    assert ok.power_energy_err <= 1e-6
    assert ok.impulse_velocity_err <= 1e-5
    bad = audit_induced_accel_rollout(
        InducedAccelRolloutInputs(t, q_tr, qd_tr, tau_tr, -ag_tr, ac_tr, at_tr),
        params,
    )
    assert bad.passed is False
    assert "GRAVITY_SIGN" in bad.failed_gates
    assert "IMPULSE_CLOSURE" in bad.failed_gates


@pytest.mark.parametrize(
    "bad_q",
    [
        [True, 0.1],
        np.array([np.bool_(False), 0.2], dtype=object),
        [np.nan, 0.1],
        [0.1, np.inf],
        [0.1],
    ],
)
def test_t5_pre_coercion_rejects_bool_nonfinite_and_bad_shape(bad_q: object) -> None:
    with pytest.raises(InducedAccelInputError):
        two_link_analytic_decomposition(bad_q, np.zeros(2), np.zeros(2))


@pytest.mark.parametrize(
    "bad_q",
    [
        ["0.5", "0.5"],
        np.array(["0.5", "0.5"]),
        [1 + 1j, 0.5],
        np.array([1 + 1j, 0.5]),
    ],
)
def test_t5b_pre_coercion_rejects_string_and_complex(bad_q: object) -> None:
    with pytest.raises(InducedAccelInputError):
        two_link_analytic_decomposition(bad_q, np.zeros(2), np.zeros(2))


def test_t6_rejects_non_canonical_frame_and_non_monotonic_time() -> None:
    with pytest.raises(InducedAccelFrameError):
        two_link_analytic_decomposition(
            np.zeros(2), np.zeros(2), np.zeros(2), frame_id="y_up_rh"
        )
    t_bad = np.array([0.0, 0.02, 0.01], dtype=np.float64)
    z = np.zeros((3, 2), dtype=np.float64)
    with pytest.raises(InducedAccelAuditError):
        InducedAccelRolloutInputs(t_bad, z, z, z, z, z, z)


def test_t7_overflowing_scalar_parameter_raises_input_error() -> None:
    with pytest.raises(InducedAccelInputError):
        TwoLinkPendulumParams(m1=10**400)


def test_t7b_overflowing_array_entry_raises_input_error() -> None:
    with pytest.raises(InducedAccelInputError):
        two_link_analytic_decomposition([0.1, 10**400], np.zeros(2), np.zeros(2))
