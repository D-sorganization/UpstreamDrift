"""Failing-first tests for the motion_matching -> loop_nullspace bridge (#18080)."""

from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.loop_nullspace_adapter import (
    AdapterValidationError,
    AllocationInvariantError,
    ComponentExtrema,
    ExtremaContractError,
    SolverUnavailable,
    TrajectoryAllocationRequest,
    allocate_motion_trajectory,
    build_allocation_request_from_simulator,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
ADAPTER = ROOT / "src/shared/python/motion_matching/loop_nullspace_adapter.py"
NAMES = tuple(f"{h}_{i}" for h in ("lead", "trail") for i in range(6))


def _extrema(scale: float = 500.0) -> ComponentExtrema:
    return ComponentExtrema(np.full(12, -scale), np.full(12, scale), NAMES)


def _fields(**changes: Any) -> dict[str, Any]:
    t = np.linspace(0.0, 0.4, 9)
    wave = np.sin(2 * np.pi * t)[:, None] * [40.0, 25.0, 0.0, 8.0, -5.0, 3.0]
    net = wave + [0.0, 0.0, 120.0, 0.0, 0.0, 0.0]
    return {
        "timestamps_s": t,
        "net_club_wrenches": net,
        "component_extrema": _extrema(),
        "capacity_weights": np.ones(12),
        "smoothness_weight": 1.0,
        "friction_mu": 0.8,
        "grip_couple_max_nm": 25.0,
    } | changes


def _request(**changes: Any) -> TrajectoryAllocationRequest:
    return TrajectoryAllocationRequest(**_fields(**changes))


def _forged(lead_bias: float = 0.0, shift: float = 0.0) -> Any:
    """A solver that claims success; the adapter must recompute the verdict."""

    def solve(request: TrajectoryAllocationRequest) -> dict[str, Any]:
        half = 0.5 * request.net_club_wrenches
        lead, trail = half.copy(), half.copy()
        lead[:, 0] += lead_bias + shift
        trail[:, 0] -= shift
        return {
            "lead_hand_wrenches": lead,
            "trail_hand_wrenches": trail,
            "feasible": True,
            "solver_status": "solved",
            "diagnostics": {"iterations": 7},
        }

    return solve


def test_result_carries_extrema_diagnostics_and_is_read_only() -> None:
    req = _request()
    res = allocate_motion_trajectory(req, allocate_fn=_forged())
    assert res.component_extrema is req.component_extrema
    assert res.diagnostics["iterations"] == 7
    assert res.max_conservation_residual <= 1e-6
    with pytest.raises(ValueError):
        res.lead_hand_wrenches[0, 0] = 1.0


@pytest.mark.parametrize(
    ("fn", "code"),
    [
        (_forged(lead_bias=1e-3), "WRENCH_CONSERVATION_VIOLATION"),
        (_forged(shift=900.0), "EXTREMA_VIOLATION"),
    ],
)
def test_forged_feasible_record_is_rejected(fn: Any, code: str) -> None:
    with pytest.raises(AllocationInvariantError) as exc:
        allocate_motion_trajectory(_request(), allocate_fn=fn)
    assert exc.value.code == code


def test_missing_and_inverted_extrema_refused() -> None:
    sim, fields = _fields(), _fields(component_extrema=None)
    del fields["timestamps_s"], fields["net_club_wrenches"]
    with pytest.raises(ExtremaContractError) as exc:
        build_allocation_request_from_simulator(sim, **fields)
    assert exc.value.code == "MISSING_COMPONENT_EXTREMA"
    lo = np.eye(12)[3] * 12.0
    with pytest.raises(ExtremaContractError) as exc:
        ComponentExtrema(lo, np.full(12, 10.0), NAMES)
    assert exc.value.code == "INVERTED_EXTREMA_BOUNDS"


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"smoothness_weight": True}, "BOOL_NOT_ALLOWED"),
        ({"capacity_weights": np.array([True] * 12)}, "BOOL_NOT_ALLOWED"),
        ({"grip_couple_max_nm": 10**400}, "NON_FINITE_VALUE"),
        ({"friction_mu": "0.8"}, "WRONG_TYPE"),
        ({"friction_mu": 0.0}, "OUT_OF_RANGE"),
        ({"capacity_weights": np.zeros(12)}, "OUT_OF_RANGE"),
        ({"timestamps_s": np.linspace(0.0, 1.0, 8)}, "SHAPE_MISMATCH"),
        ({"timestamps_s": np.zeros(9)}, "SHAPE_MISMATCH"),
        ({"frame_id": "y_up"}, "INVALID_FRAME_OR_UNITS"),
    ],
)
def test_invalid_inputs_are_typed_refusals(changes: dict, code: str) -> None:
    with pytest.raises(AdapterValidationError) as exc:
        _request(**changes)
    assert exc.value.code == code


def test_missing_clarabel_raises_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    with pytest.raises(SolverUnavailable) as exc:
        allocate_motion_trajectory(_request())
    assert exc.value.code == "SOLVER_UNAVAILABLE"


def _squeeze_request(smoothness_weight: float) -> TrajectoryAllocationRequest:
    low = np.full((9, 12), -500.0)
    low[::2, 0] = 40.0  # lead fx floor on alternate frames
    return _request(
        component_extrema=ComponentExtrema(low, np.full((9, 12), 500.0), NAMES),
        smoothness_weight=smoothness_weight,
        grip_normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        friction_mu=2.0,
    )


def test_real_solver_closes_bounds_cones_and_smooths() -> None:
    pytest.importorskip("clarabel")
    rough = allocate_motion_trajectory(_squeeze_request(0.0))
    req = _squeeze_request(0.01)
    before = req.net_club_wrenches.copy()
    smooth = allocate_motion_trajectory(req)
    assert rough.feasible and smooth.feasible
    assert smooth.tau_dot_l2_sq < rough.tau_dot_l2_sq
    assert smooth.max_conservation_residual <= 1e-6
    assert np.array_equal(req.net_club_wrenches, before)
    for hand in (smooth.lead_hand_wrenches, smooth.trail_hand_wrenches):
        assert np.all(np.linalg.norm(hand[:, 3:], axis=1) <= 25.0 * (1 + 1e-6))
        tangential = np.linalg.norm(hand[:, :2], axis=1)
        assert np.all(tangential <= 2.0 * hand[:, 2] * (1 + 1e-6))


def test_real_solver_reports_infeasible_and_needs_grip_normals() -> None:
    pytest.importorskip("clarabel")
    tight = dataclasses.replace(_squeeze_request(1.0), component_extrema=_extrema(1.0))
    res = allocate_motion_trajectory(tight)
    assert not res.feasible
    assert res.lead_hand_wrenches.shape == (0, 6)
    with pytest.raises(AdapterValidationError) as exc:
        allocate_motion_trajectory(_request())
    assert exc.value.code == "MISSING_GRIP_NORMALS"


def test_dependency_is_one_way_and_solver_free() -> None:
    assert "DefaultSolver" not in ADAPTER.read_text(encoding="utf-8")
    for path in (ROOT / "src/shared/python/loop_nullspace").glob("*.py"):
        assert "loop_nullspace_adapter" not in path.read_text(encoding="utf-8")
