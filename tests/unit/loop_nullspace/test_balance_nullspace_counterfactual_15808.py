"""WP-0c balance null-space and counterfactual swing vectors (#15808)."""

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.loop_nullspace import balance_swing_intervention as bsi

pytestmark = pytest.mark.unit


@pytest.fixture()
def coupled() -> dict[str, np.ndarray]:
    """8-DOF coupled system: 6 unactuated root DOFs + 2 actuated swing DOFs."""
    rng = np.random.default_rng(15808)
    a = rng.standard_normal((8, 8))
    return {
        "M": a.T @ a + 4.0 * np.eye(8),
        "J_c": np.hstack([np.eye(3), rng.standard_normal((3, 5))]),
        "B": np.eye(8, 2, k=6),
        "G_grip": rng.standard_normal((6, 4)),
        "hull": np.array([[-0.15, -0.25], [0.15, -0.25], [0.15, 0.25], [-0.15, 0.25]]),
    }


@pytest.fixture()
def inputs(coupled: dict[str, np.ndarray]) -> bsi.SwingStepInputs:
    """Neutral counterfactual step inputs on the coupled fixture."""
    return bsi.SwingStepInputs(
        q=np.zeros(8),
        v=np.zeros(8),
        M=coupled["M"],
        J_c=coupled["J_c"],
        B=coupled["B"],
        u_ff=np.zeros(2),
        u_int=np.zeros(2),
        u_bal=np.zeros(2),
        u_min=np.array([-100.0, -100.0]),
        u_max=np.array([100.0, 100.0]),
        dt_s=0.002,
        has_floating_root=True,
    )


def test_tv01_nullspace_projector_and_grip_wrench_invariance(
    coupled: dict[str, np.ndarray],
) -> None:
    """TV-01: N_c is M-orthogonal, annihilates J_c and preserves the club wrench."""
    M, J_c, G_grip = (coupled[key] for key in ("M", "J_c", "G_grip"))
    res = bsi.compute_balance_grip_nullspace_projector(M, J_c, G_grip)
    N_c = res.N_c
    assert N_c.dtype == np.float64 and N_c.shape == (8, 8)
    assert np.linalg.norm(N_c @ N_c - N_c, np.inf) <= 1e-11
    assert np.linalg.norm(J_c @ N_c, np.inf) <= 1e-11
    assert np.linalg.norm(N_c.T @ M @ (np.eye(8) - N_c), np.inf) <= 1e-11
    xi = np.array([12.5, -7.25, 3.1, -9.4])
    assert np.linalg.norm(G_grip @ (res.N_grip @ xi), np.inf) <= 1e-12


def test_tv02_cop_support_hull_margin_and_fail_closed_exit(
    coupled: dict[str, np.ndarray],
) -> None:
    """TV-02: the CoP margin is exact inside the hull and fails closed near an edge."""
    hull, spec = coupled["hull"], bsi.BalanceMarginSpec(0.02, 20.0, False)
    pt = np.array([0.05, -0.10])
    in_hull, ok, margin = bsi.evaluate_cop_support_margin(pt, 720.0, hull, spec)
    assert in_hull is True and ok is True
    assert np.isclose(margin, 0.10, atol=1e-12)
    pt = np.array([0.145, 0.0])
    _, ok, margin = bsi.evaluate_cop_support_margin(pt, 720.0, hull, spec)
    assert np.isclose(margin, 0.005, atol=1e-12)
    assert ok is False


def test_tv03_five_channel_torque_closure_and_saturation(
    inputs: bsi.SwingStepInputs,
) -> None:
    """TV-03: the five channels close to 1e-13 and respect the hard envelope."""
    step = bsi.step_counterfactual_swing_intervention(
        replace(
            inputs,
            v=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, -2.0]),
            u_ff=np.array([80.0, -40.0]),
            u_int=np.array([35.0, -15.0]),
            u_bal=np.array([5.0, -2.0]),
        )
    )
    ledger = step.torque_ledger
    assert np.allclose(ledger.u_realized, [100.0, -57.0], atol=1e-13)
    assert np.allclose(ledger.u_sat, [-20.0, 0.0], atol=1e-13)
    closure = ledger.u_ff + ledger.u_int + ledger.u_bal + ledger.u_sat
    assert np.linalg.norm(closure - ledger.u_realized, np.inf) <= 1e-13


def test_tv04_zero_intervention_reproduces_admitted_baseline(
    inputs: bsi.SwingStepInputs, coupled: dict[str, np.ndarray]
) -> None:
    """TV-04: zero torques + nonzero bias reproduce the direct baseline (epic #4)."""
    from src.shared.python.loop_nullspace.constrained_dynamics import (
        constrained_acceleration,
    )

    h = np.array([0.0, 0.0, -9.81, 0.0, 0.0, 0.05, 1.25, -0.75])
    jdot_v = np.array([0.30, -0.20, 0.10])
    q = np.array([0.0, 0.0, 0.92, 0.0, 0.0, 0.1, 0.4, -0.6])
    v = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 3.2, -4.1])
    result = bsi.step_counterfactual_swing_intervention(
        replace(inputs, q=q, v=v, h=h, Jdot_v=jdot_v)
    )
    expected_a, _ = constrained_acceleration(
        coupled["M"], h, np.zeros(8), coupled["J_c"], jdot_v
    )
    assert np.linalg.norm(result.a_constrained - expected_a, np.inf) <= 1e-12
    assert (
        np.linalg.norm(result.v_next - (v + inputs.dt_s * expected_a), np.inf) <= 1e-12
    )
    assert np.linalg.norm(result.q_next - (q + inputs.dt_s * v), np.inf) <= 1e-12
    assert np.linalg.norm(result.torque_ledger.u_realized, np.inf) == 0.0


def test_tv05_owner_option_a_feedback_rms_and_work_gate() -> None:
    """TV-05: 3% of capacity is admitted with an exact work split; 6% is rejected."""
    u_cap, qd_act = np.array([100.0, 200.0]), np.array([[2.0, -1.0], [2.0, 1.0]])
    admitted, rms, pos, neg, total, reason = bsi.audit_feedback_capacity_gate(
        np.array([[3.0, -6.0], [3.0, 6.0]]), u_cap, qd_act, 0.01
    )
    assert admitted is True and np.isclose(rms, 0.03, atol=1e-12)
    assert pos >= 0.0 >= neg and np.isclose(pos + neg, total)
    admitted, rms, pos, neg, total, reason = bsi.audit_feedback_capacity_gate(
        np.array([[6.0, -12.0], [6.0, 12.0]]), u_cap, qd_act, 0.01
    )
    assert admitted is False and reason == "FEEDBACK_CAPACITY_RMS_EXCEEDED"


def test_tv06_actuated_floating_root_rejected(inputs: bsi.SwingStepInputs) -> None:
    """TV-06: actuator authority on root DOF [0:6] is rejected fail-closed."""
    B_bad = np.array(inputs.B, dtype=np.float64)
    B_bad[2, 0] = 1e-6
    with pytest.raises(bsi.ActuatedRootViolationError):
        bsi.step_counterfactual_swing_intervention(replace(inputs, B=B_bad))


def test_tv07_non_finite_and_boolean_coercion_rejected(
    coupled: dict[str, np.ndarray],
) -> None:
    """TV-07: NaN and bool/np.bool_ inputs fail closed before array coercion."""
    M_nan = coupled["M"].copy()
    M_nan[0, 0] = np.nan
    with pytest.raises(bsi.NonFiniteStateError):
        bsi.compute_balance_grip_nullspace_projector(
            M_nan, coupled["J_c"], coupled["G_grip"]
        )
    bad_hull: np.ndarray = np.array(
        [[False, -0.25], [0.15, -0.25], [0.15, 0.25], [-0.15, 0.25]], dtype=object
    )
    spec = bsi.BalanceMarginSpec(0.02, 20.0, False)
    with pytest.raises((bsi.BooleanCoercionError, bsi.BalanceNullspaceError)):
        bsi.evaluate_cop_support_margin(np.array([0.0, 0.0]), 500.0, bad_hull, spec)


@pytest.mark.parametrize(
    "qd_act",
    [
        np.array([[np.inf, 1.0], [2.0, 1.0]]),
        np.array([[np.nan, 1.0], [2.0, 1.0]]),
        np.array([[True, False], [True, False]]),
        np.array([[1.0]]),
    ],
)
def test_tv08_capacity_gate_rejects_bad_qd_act(qd_act: np.ndarray) -> None:
    """TV-08: qd_act is held to the same finite/non-bool/exact-shape contract."""
    with pytest.raises(bsi.BalanceNullspaceError):
        bsi.audit_feedback_capacity_gate(
            np.array([[3.0, -6.0], [3.0, 6.0]]),
            np.array([100.0, 200.0]),
            qd_act,
            0.01,
        )


@pytest.mark.parametrize(
    "hull",
    [
        # Duplicate consecutive vertex: zero-length edge.
        np.array(
            [[-0.15, -0.25], [0.15, -0.25], [0.15, -0.25], [0.15, 0.25], [-0.15, 0.25]]
        ),
        # Concave (positive-area but non-convex) CCW polygon.
        np.array(
            [[-0.15, -0.25], [0.15, -0.25], [0.0, 0.0], [0.15, 0.25], [-0.15, 0.25]]
        ),
    ],
)
def test_tv09_degenerate_or_concave_hull_rejected(hull: np.ndarray) -> None:
    """TV-09: zero-length edges and non-convex hulls fail closed, never NaN."""
    spec = bsi.BalanceMarginSpec(0.02, 20.0, False)
    with pytest.raises(bsi.BalanceNullspaceError):
        bsi.evaluate_cop_support_margin(np.array([0.0, 0.0]), 500.0, hull, spec)
