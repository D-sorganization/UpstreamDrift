"""Estimated-GRF conic solver (#18083): constraints, infeasibility, DbC."""

from __future__ import annotations

import dataclasses
import math
import sys
from typing import Any
import warnings

import numpy as np
import pytest

from src.shared.python.motion_matching.estimated_grf_solver import (
    EstimatedGRFPayloadError,
    EstimatedGRFProblemSpec,
    EstimatedGRFSolveStatus,
    FootContactSpec,
    SolverUnavailable,
    solve_estimated_grf,
    verify_solve_result,
)

pytestmark = pytest.mark.unit
pytest.importorskip("clarabel")

_FOOT = np.array([[-0.10, -0.05], [0.15, -0.05], [0.15, 0.05], [-0.10, 0.05]])


def _foot(**overrides: Any) -> FootContactSpec:
    kwargs: dict[str, Any] = {
        "foot_id": "left",
        "contact_origin_m": np.array([0.0, 0.15, 0.0]),
        "support_polygon_xy_m": _FOOT,
        "friction_mu": 0.5,
        "tau_z_max_nm": 20.0,
    }
    kwargs.update(overrides)
    return FootContactSpec(**kwargs)


def _problem(target: Any, **overrides: Any) -> EstimatedGRFProblemSpec:
    right = _foot(foot_id="right", contact_origin_m=np.array([0.0, -0.15, 0.0]))
    contacts = overrides.pop("contacts", (_foot(), right))
    return EstimatedGRFProblemSpec(target, contacts, **overrides)


@pytest.mark.parametrize("seed", range(5))
def test_feasible_noisy_targets_meet_issue_ceilings(seed: int) -> None:
    rng = np.random.default_rng(seed)
    target = np.array([180.0, -60.0, 800.0, 10.0, -25.0, 12.0])
    problem = _problem(target * (1.0 + 0.05 * rng.standard_normal(6)))
    result = solve_estimated_grf(problem)

    assert result.status is EstimatedGRFSolveStatus.OPTIMAL
    assert result.feasible
    assert result.diagnostics.dynamics_residual_scaled <= 1e-6
    assert result.diagnostics.max_friction_cone_violation_n <= 1e-6
    assert result.diagnostics.max_cop_violation_m <= 1e-6
    assert result.diagnostics.max_torsion_violation_nm <= 1e-6
    for fx, fy, fz, _, _, tz in result.contact_wrenches_6d:
        assert math.hypot(fx, fy) <= 0.5 * fz + 1e-6
        assert abs(tz) <= 20.0 + 1e-6
    assert not result.contact_wrenches_6d.flags.writeable
    assert not result.cop_xy_m.flags.writeable
    assert verify_solve_result(problem, result)


@pytest.mark.parametrize(
    "target",
    [
        [0.0, 0.0, -500.0, 0.0, 0.0, 0.0],  # tensile
        [900.0, 0.0, 200.0, 0.0, 0.0, 0.0],  # beyond the friction cone
        [0.0, 0.0, 700.0, 0.0, -300.0, 0.0],  # CoP far ahead of both soles
    ],
)
def test_infeasible_targets_report_status_without_forces(target: list[float]) -> None:
    problem = _problem(np.array(target))
    result = solve_estimated_grf(problem)

    assert result.status is EstimatedGRFSolveStatus.PRIMAL_INFEASIBLE
    assert not result.feasible
    assert result.diagnostics.infeasibility_reason
    assert np.isnan(result.contact_wrenches_6d).all()
    assert np.isnan(result.net_wrench_6d).all()
    assert not result.cop_valid.any()
    assert verify_solve_result(problem, result)


def test_unloaded_feet_have_no_cop_and_swing_foot_carries_nothing() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        unloaded = solve_estimated_grf(_problem(np.zeros(6)))
    assert unloaded.feasible and not unloaded.cop_valid.any()
    assert np.isnan(unloaded.cop_xy_m).all()

    contacts = (_foot(), _foot(foot_id="swing", in_contact=False))
    stance = solve_estimated_grf(
        _problem(np.array([0.0, 0.0, 700.0, 105.0, 0.0, 0.0]), contacts=contacts)
    )
    assert stance.feasible
    assert np.allclose(stance.contact_wrenches_6d[1], 0.0, atol=1e-6)


def test_verifier_rejects_forged_records() -> None:
    problem = _problem(np.array([40.0, 15.0, 750.0, 5.0, -10.0, 3.0]))
    good = solve_estimated_grf(problem)
    forged_forces = good.contact_wrenches_6d.copy()
    forged_forces[0, 0] += 500.0
    bad_problem = _problem(np.array([0.0, 0.0, -500.0, 0.0, 0.0, 0.0]))
    infeasible = solve_estimated_grf(bad_problem)
    forgeries = [
        (problem, dataclasses.replace(good, contact_wrenches_6d=forged_forces)),
        (problem, dataclasses.replace(good, cop_xy_m=np.zeros((2, 2)))),
        (problem, dataclasses.replace(good, feasible=False)),
        (problem, infeasible),  # claims a solvable problem is infeasible
        (bad_problem, dataclasses.replace(infeasible, feasible=True)),
        (bad_problem, good),
    ]
    for spec, record in forgeries:
        assert not verify_solve_result(spec, record)


def test_missing_clarabel_raises_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "clarabel", None)
    with pytest.raises(SolverUnavailable) as info:
        solve_estimated_grf(_problem(np.zeros(6)))
    assert info.value.code == "SOLVER_UNAVAILABLE"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"friction_mu": True}, "BOOL_NOT_NUMERIC"),
        ({"contact_origin_m": [0.0, np.True_, 0.0]}, "BOOL_NOT_NUMERIC"),
        ({"friction_mu": "0.5"}, "NOT_NUMERIC"),
        ({"friction_mu": -0.2}, "INVALID_PHYSICAL_BOUND"),
        ({"tau_z_max_nm": float("nan")}, "NON_FINITE_VALUE"),
        ({"tau_z_max_nm": 10**400}, "NON_FINITE_VALUE"),
        ({"contact_origin_m": np.zeros(2)}, "BAD_SHAPE"),
        ({"in_contact": 1}, "NOT_BOOL"),
        ({"support_polygon_xy_m": np.zeros((2, 2))}, "DEGENERATE_SUPPORT_POLYGON"),
        ({"support_polygon_xy_m": _FOOT[::-1]}, "DEGENERATE_SUPPORT_POLYGON"),
        (
            {"support_polygon_xy_m": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]},
            "DEGENERATE_SUPPORT_POLYGON",
        ),
    ],
)
def test_contact_validation(overrides: dict[str, Any], code: str) -> None:
    with pytest.raises(EstimatedGRFPayloadError) as info:
        _foot(**overrides)
    assert info.value.code == code


def test_problem_validation() -> None:
    for overrides in (
        {"contacts": ()},
        {"units": "imperial"},
        {"reference_wrenches_6d": np.zeros((1, 6))},
    ):
        with pytest.raises(EstimatedGRFPayloadError):
            _problem(np.zeros(6), **overrides)
