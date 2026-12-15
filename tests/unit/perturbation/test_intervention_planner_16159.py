"""Contract tests for the #16159 P1 null-space constrained inversion planner."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.perturbation.intervention_planner import (
    CoefficientAxis,
    InterventionPlan,
    accept_after_native_replay,
    plan_torque_intervention,
)

pytestmark = pytest.mark.unit

_AXES = (
    CoefficientAxis("hip_torque", "Nm", "backswing_peak"),
    CoefficientAxis("shoulder_torque", "Nm", "downswing_peak"),
    CoefficientAxis("wrist_torque", "Nm", "release"),
)


def _plan(
    jacobian: object,
    basis: object,
    target: object,
    bounds: object = (1.0, 1.0, 1.0),
    **o: object,
) -> InterventionPlan:
    kwargs: dict[str, object] = {
        "axes": _AXES,
        "delivery_jacobian": jacobian,
        "preservation_basis": basis,
        "target_delivery": target,
        "torque_bounds": bounds,
    }
    kwargs.update(o)
    return plan_torque_intervention(**kwargs)  # type: ignore[arg-type]


def test_reachable_plan_hits_target_and_preserves_basis() -> None:
    jacobian = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    basis = np.array([[0.0], [0.0], [1.0]])
    plan = _plan(jacobian, basis, (0.5, -0.25))
    assert plan.status == "reachable"
    assert plan.achieved_delivery == pytest.approx((0.5, -0.25))
    assert plan.delivery_residual == pytest.approx(0.0, abs=1e-12)
    assert plan.preserved_leakage == pytest.approx(0.0, abs=1e-12)
    assert [change.delta for change in plan.changes] == pytest.approx([0.5, -0.25, 0.0])
    assert [change.name for change in plan.changes] == [a.name for a in _AXES]
    assert all(change.unit == "Nm" for change in plan.changes)
    assert [change.swing_phase for change in plan.changes] == [
        axis.swing_phase for axis in _AXES
    ]


def test_delta_lies_in_the_preservation_null_space() -> None:
    rng = np.random.default_rng(16159)
    basis, _ = np.linalg.qr(rng.normal(size=(5, 2)))
    jacobian = rng.normal(size=(3, 5))
    target = rng.normal(size=3)
    plan = _plan(
        jacobian,
        basis,
        target,
        bounds=(10.0,) * 5,
        axes=tuple(
            CoefficientAxis(f"c{index}", "Nm", "downswing_peak") for index in range(5)
        ),
    )
    delta = np.array([change.delta for change in plan.changes])
    assert np.linalg.norm(basis.T @ delta) <= 1e-12


def test_solution_is_minimum_norm_among_equivalent_solutions() -> None:
    jacobian = np.array([[1.0, 1.0, 0.0]])
    basis = np.array([[0.0], [0.0], [1.0]])
    plan = _plan(jacobian, basis, (1.0,))
    delta = np.array([change.delta for change in plan.changes])
    assert plan.status == "reachable"
    assert delta == pytest.approx([0.5, 0.5, 0.0])
    assert np.linalg.norm(delta) == pytest.approx(1.0 / np.sqrt(2.0))


def test_unreachable_target_is_reported_not_raised() -> None:
    jacobian = np.array([[0.0, 1.0, 0.0]])
    basis = np.array([[0.0], [1.0], [0.0]])
    plan = _plan(jacobian, basis, (1.0,))
    assert plan.status == "unreachable"
    assert plan.delivery_residual == pytest.approx(1.0)
    assert plan.detail is not None and "residual" in plan.detail


def test_torque_bound_violation_is_infeasible() -> None:
    plan = _plan(np.eye(3), np.zeros((3, 0)), (1.0, 0.0, 0.0), bounds=(0.5, 1.0, 1.0))
    assert plan.status == "infeasible"
    assert plan.detail is not None and "hip_torque" in plan.detail


def test_zero_target_is_reachable_with_zero_change() -> None:
    plan = _plan(np.eye(3), np.zeros((3, 0)), (0.0, 0.0, 0.0))
    assert plan.status == "reachable"
    assert [change.delta for change in plan.changes] == pytest.approx([0.0, 0.0, 0.0])
    blocked = _plan(np.eye(2), np.eye(2), (0.1, 0.0), bounds=(1.0, 1.0), axes=_AXES[:2])
    assert blocked.status == "unreachable"


@pytest.mark.parametrize(
    ("jacobian", "basis", "target", "options", "match"),
    [
        (np.array([[np.nan, 0.0, 0.0]]), np.zeros((3, 0)), (0.1,), {}, "delivery"),
        (np.eye(2), np.zeros((2, 0)), (0.1, 0.2), {}, "delivery_jacobian"),
        (np.eye(3), np.zeros((3, 0)), (0.1, 0.2), {}, "target_delivery"),
        (
            np.eye(3),
            np.array([[1.0], [1.0], [0.0]]),
            (0.1, 0.0, 0.0),
            {},
            "preservation",
        ),
        (
            np.eye(3),
            np.zeros((3, 0)),
            (0.1, 0.0, 0.0),
            {"bounds": (1.0, 0.0, 1.0)},
            "torque",
        ),
        (np.eye(3), np.zeros((3, 0)), (0.1, 0.0, 0.0), {"axes": _AXES[:2]}, "axes"),
        (np.eye(3), np.zeros((3, 0)), (0.1, 0.0, 0.0), {"tolerance": 0.0}, "tolerance"),
    ],
)
def test_rejects_invalid_inputs(
    jacobian: object,
    basis: object,
    target: object,
    options: dict[str, object],
    match: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=match):
        _plan(jacobian, basis, target, **options)


def test_native_replay_acceptance_requires_reachable_and_clear() -> None:
    plan = _plan(np.eye(3), np.zeros((3, 0)), (0.1, 0.0, 0.0))
    assert accept_after_native_replay(
        plan, replay_delivery_residual=1e-12, replay_feasible=True
    )
    assert not accept_after_native_replay(
        plan, replay_delivery_residual=1e-3, replay_feasible=True
    )
    assert not accept_after_native_replay(
        plan, replay_delivery_residual=1e-12, replay_feasible=False
    )
    with pytest.raises(ValueError, match="replay_delivery_residual"):
        accept_after_native_replay(
            plan, replay_delivery_residual=float("nan"), replay_feasible=True
        )
    blocked = _plan(
        np.array([[0.0, 1.0, 0.0]]), np.array([[0.0], [1.0], [0.0]]), (1.0,)
    )
    with pytest.raises(ValueError, match="reachable"):
        accept_after_native_replay(
            blocked, replay_delivery_residual=0.0, replay_feasible=True
        )
