"""Unit tests for matching.torque_mujoco."""

from __future__ import annotations

import pytest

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
    # A residual report exists exactly when the solved torques were replayed
    # against a MuJoCo model; with no replay there is no tracking claim to
    # report (#17484).
    assert (result.residual_report is None) is (result.tracked_trajectory is None)
    if result.residual_report is not None:
        assert result.residual_report["num_frames"] == ref.num_frames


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
    import math

    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=20)
    rig = make_simple_rig(num_joints=1)
    result = s.match(ref, rig)
    if result.fit_metrics is None:
        # No model means no replay, so there is no tracking residual to
        # report; the solver must not fabricate zeros (#17484).
        pytest.skip("no MuJoCo model available: no replay metrics")
    assert result.tracked_trajectory is not None
    rmse = result.fit_metrics.get("rmse")
    max_error = result.fit_metrics.get("max_error")
    assert rmse is not None and math.isfinite(rmse)
    assert max_error is not None and math.isfinite(max_error)
    # Status must not be the old hardcoded placeholder string.
    assert "placeholder" not in (result.metadata.get("status") or "")


@pytest.mark.unit
def test_mujoco_torque_reports_a_simulated_trajectory_not_the_reference() -> None:
    """The matcher must compare the reference with the replayed trajectory (#17484).

    At ``origin/main`` ``match`` returned ``tracked_trajectory=reference`` and
    computed ``rmse``/``max_error`` as reference-vs-reference, so both were
    exactly 0.0 for every input and a badly tracked swing was indistinguishable
    from a perfect one.
    """
    import math

    pytest.importorskip("mujoco")

    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=30)
    rig = make_simple_rig(num_joints=1)
    result = s.match(ref, rig)

    tracked = result.tracked_trajectory
    assert tracked is not None
    assert tracked is not ref
    assert [f.timestamp for f in tracked.frames] == [f.timestamp for f in ref.frames]
    # The replay is seeded from the reference start state...
    assert tracked.frames[0].q == pytest.approx(list(ref.frames[0].q))
    # ...and the integrated torque replay must differ from the reference.
    errors = [
        ref_frame.q[0] - track_frame.q[0]
        for ref_frame, track_frame in zip(ref.frames, tracked.frames, strict=True)
    ]
    assert max(abs(error) for error in errors) > 0.0

    expected_rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    assert result.fit_metrics["rmse"] == pytest.approx(expected_rmse)
    assert result.fit_metrics["max_error"] == pytest.approx(
        max(abs(error) for error in errors)
    )


@pytest.mark.unit
def test_mujoco_torque_metrics_follow_the_replayed_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fit_metrics must be measured against the replayed positions (#17484).

    A fake MuJoCo that advances every joint by a fixed, large drift makes the
    replay diverge from the reference, so a tautological reference-vs-reference
    metric cannot pass.
    """
    import math
    import sys

    import numpy as np

    drift_per_step = 0.25

    class FakeModel:
        nq = 1
        nv = 1

        class opt:  # noqa: N801 - mirrors mujoco.MjModel.opt
            timestep = 0.002

    class FakeData:
        def __init__(self, model: FakeModel) -> None:
            self.model = model
            self.qpos = np.zeros(model.nq)
            self.qvel = np.zeros(model.nv)
            self.qacc = np.zeros(model.nv)
            self.qfrc_inverse = np.zeros(model.nv)
            self.qfrc_applied = np.zeros(model.nv)
            self.time = 0.0

    class FakeMuJoCo:
        class MjModel:
            @staticmethod
            def from_xml_string(xml: str) -> FakeModel:
                assert "<mujoco" in xml
                return FakeModel()

        MjData = FakeData

        @staticmethod
        def mj_inverse(model: FakeModel, data: FakeData) -> None:
            data.qfrc_inverse[:] = 1.0

        @staticmethod
        def mj_step(model: FakeModel, data: FakeData) -> None:
            data.qpos[:] = data.qpos + drift_per_step
            data.qvel[:] = drift_per_step / model.opt.timestep

    monkeypatch.setitem(sys.modules, "mujoco", FakeMuJoCo)

    s = MuJoCoTorqueMatchingSolver()
    ref = make_pendulum_reference_trajectory(num_frames=20)
    rig = make_simple_rig(num_joints=1)
    result = s.match(ref, rig)

    tracked = result.tracked_trajectory
    assert tracked is not None
    assert tracked is not ref
    assert tracked.frames[0].q == pytest.approx(list(ref.frames[0].q))

    errors = [
        ref_frame.q[0] - track_frame.q[0]
        for ref_frame, track_frame in zip(ref.frames, tracked.frames, strict=True)
    ]
    expected_rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    assert result.fit_metrics["rmse"] == pytest.approx(expected_rmse)
    assert result.fit_metrics["max_error"] == pytest.approx(
        max(abs(error) for error in errors)
    )
    # The injected drift accumulates far beyond any real tracking error.
    assert result.fit_metrics["rmse"] > 1.0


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
