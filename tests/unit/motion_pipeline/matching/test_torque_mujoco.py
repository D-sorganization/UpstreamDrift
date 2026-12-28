"""Unit tests for matching.torque_mujoco."""

from __future__ import annotations

import math

import pytest

from src.shared.python.motion_pipeline.contracts import (
    Axis,
    JointDef,
    JointStateFrame,
    JointTrajectory,
    SkeletonRig,
)
from src.shared.python.motion_pipeline.matching.base import MotionMatchingResult
from src.shared.python.motion_pipeline.matching.torque_mujoco import (
    MuJoCoTorqueMatchingSolver,
)

from ._local_fixtures import make_pendulum_reference_trajectory, make_simple_rig


def test_mujoco_torque_solver_constructs_without_mujoco() -> None:
    s = MuJoCoTorqueMatchingSolver()
    assert s is not None


def test_mujoco_torque_solver_match_returns_result_with_invariants() -> None:
    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=20)
    rig = make_simple_rig(num_joints=1)
    result = s.match(ref, rig)
    assert isinstance(result, MotionMatchingResult)
    assert result.metadata.get("backend") == "mujoco_torque"
    if result.metadata["simulation_ran"]:
        assert result.residual_report is not None
        assert result.residual_report["num_frames"] == ref.num_frames
    else:
        assert result.residual_report is None


def test_mujoco_torque_success_reflects_real_execution() -> None:
    """``success`` must mirror whether a real solve produced torques (#7047).

    The placeholder ``<mujoco/>`` model produces all-zero torques (no real
    inverse-dynamics), so ``success`` must be False - never a hardcoded
    True. ``mujoco_available`` records whether the wheel imported.
    """
    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=15)
    rig = make_simple_rig(num_joints=1)
    result = s.match(ref, rig)

    try:
        import mujoco  # noqa: F401

        have_mujoco = True
    except ImportError:
        have_mujoco = False

    # Importability is recorded honestly...
    assert result.metadata.get("mujoco_available") is have_mujoco
    assert result.metadata.get("model_source") == "generated_mjcf"
    assert result.metadata.get("model_nq") == rig.num_dofs
    assert result.metadata.get("placeholder_model") is False
    if have_mujoco:
        assert "placeholder" not in (result.message or "").lower()
    else:
        assert result.success is False
        assert "unavailable" in (result.message or "").lower()


@pytest.mark.unit
def test_mujoco_torque_refuses_dimension_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=15)
    rig = make_simple_rig(num_joints=1)

    class FakeModel:
        nq = 0
        nv = 0

    class FakeData:
        def __init__(self, model: FakeModel) -> None:
            self.model = model

    class FakeMuJoCo:
        class MjModel:
            @staticmethod
            def from_xml_string(xml: str) -> FakeModel:
                assert "<mujoco" in xml
                return FakeModel()

        MjData = FakeData

    monkeypatch.setitem(__import__("sys").modules, "mujoco", FakeMuJoCo)

    result = s.match(ref, rig)

    assert result.success is False
    assert result.metadata["model_nq"] == 0
    assert result.metadata["n_dof"] == rig.num_dofs
    assert "does not match trajectory DOFs" in (result.message or "")


def test_mujoco_torque_metrics_are_finite_not_hardcoded() -> None:
    """fit_metrics must be computed from real residuals and be finite (#7047)."""
    pytest.importorskip("mujoco")
    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=20)
    rig = make_simple_rig(num_joints=1)
    result = s.match(ref, rig)
    assert result.fit_metrics is not None
    rmse = result.fit_metrics.get("rmse")
    max_error = result.fit_metrics.get("max_error")
    assert rmse is not None and math.isfinite(rmse)
    assert max_error is not None and math.isfinite(max_error)
    # Status must not be the old hardcoded placeholder string.
    assert "placeholder" not in (result.metadata.get("status") or "")


def test_mujoco_torque_solver_with_explicit_request() -> None:
    from src.shared.python.motion_pipeline.matching.base import MotionMatchingRequest

    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=10)
    rig = make_simple_rig(num_joints=1)
    req = MotionMatchingRequest(id="custom-id", reference=ref, rig=rig)
    result = s.match(ref, rig, request=req)
    assert result.request_id == "custom-id"


def test_mujoco_torque_phantom_pendulum_tracking_with_mujoco() -> None:
    """Spec calls for tracking RMSE < 1e-3 rad once the real solver lands."""
    pytest.importorskip("mujoco")
    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=30)
    rig = make_simple_rig(num_joints=1)
    result = s.match(ref, rig)
    assert result.fit_metrics is not None
    assert result.fit_metrics.get("rmse", 1.0) < 1.0


@pytest.mark.unit
def test_mujoco_torque_detects_large_error_on_inconsistent_derivatives() -> None:
    """Red-first regression for #17484: fitted trajectory differs from reference."""
    pytest.importorskip("mujoco")
    import numpy as np

    rig = make_simple_rig(num_joints=1)
    t = np.arange(30, dtype=float) / 100.0
    q_vals = 1.5 * np.sin(2.0 * np.pi * t)
    frames = [
        JointStateFrame(
            timestamp=float(ts),
            q=[float(q_vals[i])],
            qdot=[0.0],
            qddot=[0.1],
            frame_index=i,
        )
        for i, ts in enumerate(t)
    ]
    ref = JointTrajectory(id="inconsistent_derivs", skeleton=rig, frames=frames)
    solver = MuJoCoTorqueMatchingSolver()
    result = solver.match(ref, rig)

    assert result.fit_metrics is not None and result.residual_report is not None
    assert result.fit_metrics["rmse"] > 0.3
    assert result.fit_metrics["max_error"] > 0.5
    assert math.isfinite(result.fit_metrics["max_feedback_torque"])
    assert result.fit_metrics["max_feedback_torque"] > 0.0
    assert (
        result.tracked_trajectory is not None and result.tracked_trajectory is not ref
    )
    assert result.fit_metrics["rmse"] == pytest.approx(
        solver._compute_rmse(ref, result.tracked_trajectory)
    )
    assert result.fit_metrics["max_error"] == pytest.approx(
        result.residual_report["max_residual"]
    )
    assert result.success is False
    assert "rmse" in (result.message or "").lower()


@pytest.mark.unit
def test_mujoco_torque_detects_diverged_rollout_when_torques_wrong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrong torques must produce a diverged rollout with large error (#17484)."""
    pytest.importorskip("mujoco")
    import numpy as np

    def _corrupted_callback(model: object | None, data: object | None):
        return lambda q_row, v_row, a_row: np.full_like(q_row, -5.0, dtype=np.float64)

    monkeypatch.setattr(
        MuJoCoTorqueMatchingSolver,
        "_per_frame_callback",
        staticmethod(_corrupted_callback),
    )
    result = MuJoCoTorqueMatchingSolver().match(
        make_pendulum_reference_trajectory(num_frames=30), make_simple_rig(num_joints=1)
    )
    assert result.tracked_trajectory is not None and result.fit_metrics is not None
    assert result.fit_metrics["rmse"] > 0.5 and result.fit_metrics["max_error"] > 1.0
    assert result.success is False


@pytest.mark.unit
def test_mujoco_torque_metrics_compare_reference_against_simulated_trajectory() -> None:
    """Healthy solve compares reference against simulated trajectory (#17484)."""
    pytest.importorskip("mujoco")
    solver = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=30)
    result = solver.match(ref, make_simple_rig(num_joints=1))

    assert result.success is True
    assert (
        result.tracked_trajectory is not None and result.tracked_trajectory is not ref
    )
    assert result.fit_metrics is not None and result.residual_report is not None
    assert 0.0 < result.fit_metrics["rmse"] < 0.05
    assert result.fit_metrics["max_error"] > 0.0
    assert result.fit_metrics["rmse"] == pytest.approx(
        solver._compute_rmse(ref, result.tracked_trajectory)
    )
    assert result.fit_metrics["max_error"] == pytest.approx(
        result.residual_report["max_residual"]
    )
    assert solver._validate_result(ref, result) is True


@pytest.mark.unit
def test_mujoco_torque_unavailable_does_not_report_zero_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a rollout there is no tracking error to report (#17484)."""
    import sys

    monkeypatch.setitem(sys.modules, "mujoco", None)
    result = MuJoCoTorqueMatchingSolver().match(
        make_pendulum_reference_trajectory(num_frames=15), make_simple_rig(num_joints=1)
    )
    assert result.success is False and result.tracked_trajectory is None
    assert result.residual_report is None
    assert result.fit_metrics is not None
    assert "rmse" not in result.fit_metrics and "max_error" not in result.fit_metrics


def _arm_rig() -> SkeletonRig:
    """Spine, shoulder, elbow and wrist: nine hinges in one chain."""
    chain: dict[str, tuple[list[float], list[Axis]]] = {
        "spine": ([0.0, 0.0, 1.0], ["X", "Y", "Z"]),
        "shoulder": ([0.0, 0.2, 0.5], ["X", "Y", "Z"]),
        "elbow": ([0.0, 0.3, 0.0], ["X"]),
        "wrist": ([0.0, 0.25, -0.1], ["X", "Z"]),
    }
    names = list(chain)
    return SkeletonRig(
        id="arm",
        root_joint="spine",
        joints={
            name: JointDef(
                name=name,
                parent=names[i - 1] if i else None,
                children=names[i + 1 : i + 2],
                tpose_offset=chain[name][0],
                axes=chain[name][1],
            )
            for i, name in enumerate(names)
        },
    )


def _sine_reference(rig: SkeletonRig, frames: int, amplitude: float) -> JointTrajectory:
    return JointTrajectory(
        id="sine",
        skeleton=rig,
        frames=[
            JointStateFrame(
                timestamp=i / 100.0,
                q=[
                    amplitude * math.sin(2.0 * math.pi * i / 100.0 + dof)
                    for dof in range(rig.num_dofs)
                ],
                frame_index=i,
            )
            for i in range(frames)
        ],
    )


@pytest.mark.unit
@pytest.mark.parametrize("offset_scale", [1.0, 100.0])
def test_mujoco_torque_tracks_a_one_second_multi_joint_motion(
    offset_scale: float,
) -> None:
    """Track both ordinary and long chains, including large raw BVH offsets."""
    pytest.importorskip("mujoco")
    rig = _arm_rig()
    for joint in rig.joints.values():
        joint.tpose_offset = [offset_scale * value for value in joint.tpose_offset]
    result = MuJoCoTorqueMatchingSolver().match(_sine_reference(rig, 101, 0.5), rig)
    assert result.success is True, result.message
    assert result.fit_metrics is not None
    assert 0.0 < result.fit_metrics["rmse"] < 0.05
    feedback = result.fit_metrics["max_feedback_torque"]
    assert 0.0 < feedback < 0.5 * result.fit_metrics["max_torque"]


@pytest.mark.unit
def test_mujoco_torque_refuses_a_rollout_that_mujoco_reset() -> None:
    """MuJoCo resets a bad state to the rest pose; that is not a tracked motion."""
    pytest.importorskip("mujoco")
    rig = make_simple_rig(num_joints=1)
    result = MuJoCoTorqueMatchingSolver().match(_sine_reference(rig, 30, 1e12), rig)
    assert result.success is False
    assert result.tracked_trajectory is None
    assert "reset" in (result.message or "")
    assert result.fit_metrics is not None and "rmse" not in result.fit_metrics


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"max_rmse": True}, TypeError),
        ({"max_rmse": "0.5"}, TypeError),
        ({"max_rmse": float("nan")}, ValueError),
        ({"max_rmse": float("inf")}, ValueError),
        ({"max_rmse": 0.0}, ValueError),
        ({"max_rmse": -0.25}, ValueError),
        ({"max_substep_s": False}, TypeError),
        ({"max_substep_s": "0.001"}, TypeError),
        ({"max_substep_s": float("nan")}, ValueError),
        ({"max_substep_s": float("inf")}, ValueError),
        ({"max_substep_s": 0.0}, ValueError),
        ({"max_substep_s": -0.001}, ValueError),
        ({"cost_weights": "invalid"}, TypeError),
    ],
)
def test_mujoco_torque_dbc_rejects_invalid_constructor_params(
    kwargs: dict[str, object], exc_type: type[Exception]
) -> None:
    """DbC preconditions reject bool, NaN, Inf, out-of-range, and wrong types."""
    with pytest.raises(exc_type):
        MuJoCoTorqueMatchingSolver(**kwargs)  # type: ignore[arg-type]


@pytest.mark.unit
def test_mujoco_torque_dbc_rejects_wrong_match_argument_types() -> None:
    """match() validates argument types fail-closed."""
    solver = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=10)
    rig = make_simple_rig(num_joints=1)
    with pytest.raises(ValueError, match="must be provided"):
        solver.match(None, rig)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="reference"):
        solver.match("not-a-trajectory", rig)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="rig"):
        solver.match(ref, "not-a-rig")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="request"):
        solver.match(ref, rig, request="not-a-request")  # type: ignore[arg-type]


def _branching_rig(declaration_order: tuple[str, ...]) -> SkeletonRig:
    """One physical two-branch rig whose joints are declared in the given order."""
    joints = {
        "hips": JointDef(
            name="hips",
            parent=None,
            children=["left", "right"],
            tpose_offset=[0.0, 0.0, 1.0],
            axes=["X", "Y"],
        ),
        "left": JointDef(
            name="left",
            parent="hips",
            children=["left_tip"],
            tpose_offset=[0.3, 0.1, 0.0],
            axes=["Y"],
        ),
        "right": JointDef(
            name="right",
            parent="hips",
            children=[],
            tpose_offset=[-0.2, 0.0, -0.1],
            axes=["X", "Z"],
        ),
        "left_tip": JointDef(
            name="left_tip",
            parent="left",
            children=[],
            tpose_offset=[0.0, 0.25, -0.2],
            axes=["X"],
        ),
    }
    return SkeletonRig(
        id="branching",
        root_joint="hips",
        joints={name: joints[name] for name in declaration_order},
    )


def _branching_reference(rig: SkeletonRig) -> JointTrajectory:
    """Per-joint motion that does not depend on the joint declaration order."""
    phase = {"hips": 0.0, "left": 1.0, "right": 2.0, "left_tip": 3.0}
    dofs = [
        phase[name] + 0.5 * axis
        for name, joint in rig.joints.items()
        for axis in range(len(joint.axes))
    ]
    return JointTrajectory(
        id="branching-sine",
        skeleton=rig,
        frames=[
            JointStateFrame(
                timestamp=i / 100.0,
                q=[0.4 * math.sin(2.0 * math.pi * i / 100.0 + p) for p in dofs],
                frame_index=i,
            )
            for i in range(30)
        ],
    )


@pytest.mark.unit
@pytest.mark.parametrize("rust_outer_loop", ["0", "1"])
@pytest.mark.parametrize(
    "declaration_order",
    [
        ("hips", "left", "right", "left_tip"),
        ("left_tip", "right", "left", "hips"),
    ],
    ids=["breadth_first", "children_before_parents"],
)
def test_mujoco_torque_is_independent_of_joint_declaration_order(
    declaration_order: tuple[str, ...],
    rust_outer_loop: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each joint keeps its own torque and motion in any joint order (#17493)."""
    pytest.importorskip("mujoco")
    import numpy as np

    monkeypatch.setenv("RUST_OUTER_LOOP", rust_outer_loop)

    def solve(order: tuple[str, ...]) -> tuple[MotionMatchingResult, dict, dict]:
        rig = _branching_rig(order)
        result = MuJoCoTorqueMatchingSolver().match(_branching_reference(rig), rig)
        assert result.success is True, result.message
        assert result.torque_trajectory is not None
        assert result.tracked_trajectory is not None
        tau = np.array([f.tau for f in result.torque_trajectory.frames])
        q = np.array([f.q for f in result.tracked_trajectory.frames])
        columns = np.array(result.torque_trajectory.rig_joint_names)
        return (
            result,
            {name: tau[:, columns == name] for name in order},
            {name: q[:, columns == name] for name in order},
        )

    expected, expected_tau, expected_q = solve(("hips", "left", "left_tip", "right"))
    actual, actual_tau, actual_q = solve(declaration_order)

    for name in declaration_order:
        np.testing.assert_allclose(
            actual_tau[name], expected_tau[name], atol=1e-8, err_msg=f"{name} torque"
        )
        np.testing.assert_allclose(
            actual_q[name], expected_q[name], atol=1e-8, err_msg=f"{name} position"
        )
    assert actual.fit_metrics is not None and expected.fit_metrics is not None
    assert actual.fit_metrics["rmse"] == pytest.approx(expected.fit_metrics["rmse"])
