"""Solvers that only compute torques must not claim a tracking error (#17484)."""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.motion_pipeline.contracts import TorqueFrame
from src.shared.python.motion_pipeline.matching.base import MotionMatchingResult
from src.shared.python.motion_pipeline.matching.cmc import CMCMatchingSolver
from src.shared.python.motion_pipeline.matching.inverse_dyn_pinocchio import (
    PinocchioInverseDynMatchingSolver,
)

from ._local_fixtures import make_pendulum_reference_trajectory, make_simple_rig

pytestmark = pytest.mark.unit

TORQUE_NM = 1.5


def _cmc_result(monkeypatch: pytest.MonkeyPatch) -> MotionMatchingResult:
    """Run the CMC torque-only solver on a pendulum reference."""
    return CMCMatchingSolver().match(
        make_pendulum_reference_trajectory(num_frames=5), make_simple_rig(num_joints=1)
    )


def _pinocchio_result(monkeypatch: pytest.MonkeyPatch) -> MotionMatchingResult:
    """Run ``match`` with only the Pinocchio calls replaced."""
    solver = PinocchioInverseDynMatchingSolver(enable_shadow=False)
    monkeypatch.setitem(sys.modules, "pinocchio", SimpleNamespace())
    monkeypatch.setattr(
        solver,
        "_resolve_model",
        lambda pin, rig: (SimpleNamespace(nq=1), None, "urdf", "production_urdf", True),
    )

    def torque_frames(*, times: np.ndarray, **_: object) -> list[TorqueFrame]:
        return solver._tau_frames(times, np.full((len(times), 1), TORQUE_NM))

    monkeypatch.setattr(solver, "_compute_torque_frames", torque_frames)
    return solver.match(
        make_pendulum_reference_trajectory(num_frames=5), make_simple_rig(num_joints=1)
    )


@pytest.mark.parametrize("solve", [_cmc_result, _pinocchio_result])
def test_no_fit_is_reported_without_a_simulation(
    solve: Callable[[pytest.MonkeyPatch], MotionMatchingResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require absent fit metrics when no tracked motion was simulated."""
    result = solve(monkeypatch)

    assert result.fit_metrics is None
    assert result.residual_report is None
    assert result.to_contract().error_metrics == {}


def test_pinocchio_result_keeps_its_torques_and_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve torque output and solver status while removing false fit."""
    result = _pinocchio_result(monkeypatch)

    assert result.success is True
    assert result.message == "Pinocchio RNEA inverse-dynamics solve OK"
    assert result.torque_trajectory is not None
    assert [frame.tau for frame in result.torque_trajectory.frames] == [[TORQUE_NM]] * 5
    assert result.metadata["model_source"] == "urdf"
    assert result.solve_time is not None and result.solve_time >= 0.0
