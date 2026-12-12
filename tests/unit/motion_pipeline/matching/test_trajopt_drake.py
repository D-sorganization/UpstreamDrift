"""Unit tests for matching.trajopt_drake (epic #8390, B2/#8397)."""

from __future__ import annotations

import ast
import inspect
from unittest.mock import patch


import pytest
from pydantic import ValidationError

import src.shared.python.motion_pipeline.matching.trajopt_drake as trajopt_module
from src.shared.python.motion_pipeline.contracts import JointStateFrame
from src.shared.python.motion_pipeline.matching.base import MotionMatchingResult
from src.shared.python.motion_pipeline.matching.trajopt_drake import (
    DrakeTrajoptMatchingSolver,
)

from ._local_fixtures import make_pendulum_reference_trajectory, make_simple_rig

pytestmark = pytest.mark.unit


def test_drake_trajopt_solver_constructs() -> None:
    assert DrakeTrajoptMatchingSolver() is not None


def test_drake_trajopt_without_pydrake_reports_dependency_missing() -> None:
    """Absence of pydrake must degrade to a failed result with an install
    hint — never an exception (guarded optional dependency policy)."""
    with patch(
        "src.shared.python.motion_pipeline.matching.trajopt_drake._drake_available",
        return_value=False,
    ):
        s = DrakeTrajoptMatchingSolver()
        ref = make_pendulum_reference_trajectory(num_frames=5)
        rig = make_simple_rig(num_joints=1)
        result = s.match(ref, rig)
    assert result.success is False
    assert "pydrake" in result.message
    assert result.metadata.get("status") == "dependency_missing"


def test_drake_trajopt_under_mocked_pydrake_degrades_cleanly() -> None:
    """tests/unit's conftest installs a spec-less pydrake MagicMock; the
    availability probe must treat that as unavailable (not raise ValueError).

    The real dependency-present solves live in
    tests/integration/motion_pipeline/test_trajopt_drake_live.py where
    pydrake is not mocked (the #8131 acceptance test moved there when the
    solver was implemented — epic #8390, B2/#8397).
    """
    s = DrakeTrajoptMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=5)
    rig = make_simple_rig(num_joints=1)
    result = s.match(ref, rig)
    assert isinstance(result, MotionMatchingResult)
    # Under the unit-conftest mock the backend reports dependency_missing;
    # in an environment with importable real pydrake it solves. Both are
    # valid here — what is forbidden is an exception.
    assert result.metadata.get("backend") == "drake_trajopt"


def test_joint_state_frame_rejects_qd_kwarg_issue_16522() -> None:
    """``qd=`` is not a field; it must raise instead of dropping velocities."""
    with pytest.raises(ValidationError):
        JointStateFrame(timestamp=0.0, q=[0.1, 0.2], qd=[1.0, 2.0])  # type: ignore[call-arg]


def test_joint_state_frame_rejects_unknown_field_issue_16522() -> None:
    with pytest.raises(ValidationError):
        JointStateFrame(timestamp=0.0, q=[0.1], bogus=1.0)  # type: ignore[call-arg]


def test_joint_state_frame_preserves_qdot_issue_16522() -> None:
    frame = JointStateFrame(timestamp=0.0, q=[0.1, 0.2], qdot=[3.0, 4.0], frame_index=0)
    assert frame.qdot == [3.0, 4.0]
    assert frame.num_dofs == 2


def test_trajopt_drake_passes_qdot_not_qd_issue_16522() -> None:
    """AST check: pydrake is absent in the unit env, so the collocation
    frame construction cannot be exercised directly here."""
    tree = ast.parse(inspect.getsource(trajopt_module))
    velocity_kwargs: list[set[str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "JointStateFrame":
                kwargs = {kw.arg for kw in node.keywords if kw.arg}
                if "qdot" in kwargs or "qd" in kwargs:
                    velocity_kwargs.append(kwargs)
    assert velocity_kwargs, "expected a JointStateFrame call carrying velocities"
    for kwargs in velocity_kwargs:
        assert "qd" not in kwargs
        assert "qdot" in kwargs
