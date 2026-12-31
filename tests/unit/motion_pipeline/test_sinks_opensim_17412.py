"""Unit tests for the OpenSim STO/MOT mocap sink adapter (#17412)."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_pipeline.contracts import (
    JointDef,
    JointStateFrame,
    JointTrajectory,
    MarkerFrame,
    MarkerTrajectory,
    MotionTrajectory,
    SkeletonRig,
)
from src.shared.python.motion_pipeline.sinks import (
    LossyConversionError,
    get_sink,
    list_sinks,
    write_any,
)
from src.shared.python.motion_pipeline.sources.sto_mot_adapter import (
    OpenSimSTOMOTAdapter,
)

pytestmark = pytest.mark.unit


def _make_skeleton() -> SkeletonRig:
    return SkeletonRig(
        id="test-rig",
        joints={
            "pelvis_tilt": JointDef(
                name="pelvis_tilt", parent=None, axes=["X"], children=["hip_flexion_r"]
            ),
            "hip_flexion_r": JointDef(
                name="hip_flexion_r", parent="pelvis_tilt", axes=["X"]
            ),
        },
        root_joint="pelvis_tilt",
    )


def _make_joint_trajectory(*, with_qdot: bool = False) -> JointTrajectory:
    skel = _make_skeleton()
    frames = [
        JointStateFrame(
            timestamp=0.0,
            q=[0.123456789012345, -0.987654321098765],
            qdot=[1.0, -0.5] if with_qdot else None,
            frame_index=0,
        ),
        JointStateFrame(
            timestamp=0.01,
            q=[0.234567890123456, -0.876543210987654],
            qdot=[1.1, -0.4] if with_qdot else None,
            frame_index=1,
        ),
    ]
    return JointTrajectory(id="traj-1", skeleton=skel, frames=frames)


class _DummyProjectable:
    def to_joint_trajectory(self) -> JointTrajectory:
        return _make_joint_trajectory()


@pytest.mark.parametrize("ext", [".sto", ".mot"])
def test_opensim_sink_registered_and_exact_binary64_round_trip(
    tmp_path: Path, ext: str
) -> None:
    assert "opensim_sto_mot" in list_sinks()
    sink = get_sink(f"trial{ext}")
    assert sink.format_name == "opensim_sto_mot"

    traj = _make_joint_trajectory()
    out = tmp_path / f"roundtrip{ext}"
    res = write_any(traj, out, allow_lossy=True)
    assert res.path == out
    assert res.format_name == "opensim_sto_mot"
    assert res.frame_count == 2
    assert res.lossy is True
    assert res.dropped_fields == ("id",)

    loaded = OpenSimSTOMOTAdapter().load(out)
    assert isinstance(loaded, MotionTrajectory)
    assert list(loaded.skeleton.joints.keys()) == ["pelvis_tilt", "hip_flexion_r"]
    for src_f, dst_f in zip(traj.frames, loaded.trajectory.frames, strict=True):
        assert math.isclose(
            src_f.timestamp, dst_f.timestamp, abs_tol=1e-12, rel_tol=0.0
        )
        for sv, dv in zip(src_f.q, dst_f.q, strict=True):
            assert math.isclose(sv, dv, abs_tol=1e-12, rel_tol=0.0)


def test_opensim_sink_requires_opt_in_for_the_unrecoverable_trajectory_id(
    tmp_path: Path,
) -> None:
    """The reader synthesises its own trajectory id, so every write is lossy."""
    out = tmp_path / "bare.mot"
    with pytest.raises(LossyConversionError, match="id"):
        write_any(_make_joint_trajectory(), out)
    assert not out.exists()


def test_opensim_sink_reports_motion_provenance_identity_and_created_at(
    tmp_path: Path,
) -> None:
    """A ``MotionTrajectory`` carrying only provenance is still lossy."""
    traj = _make_joint_trajectory()
    motion = MotionTrajectory(
        id="motion-1",
        skeleton=traj.skeleton,
        trajectory=traj,
        source_provenance={"format": "bvh", "source_file": "swing.bvh"},
    )
    out = tmp_path / "provenance.mot"
    with pytest.raises(LossyConversionError, match="source_provenance"):
        write_any(motion, out)
    assert not out.exists()

    res = write_any(motion, out, allow_lossy=True)
    assert res.lossy is True
    assert {"id", "created_at", "source_provenance"} <= set(res.dropped_fields)


def test_opensim_sink_reports_every_motion_field_a_reload_cannot_restore(
    tmp_path: Path,
) -> None:
    """No declared ``MotionTrajectory`` field outside the carried pair is exempt."""
    traj = _make_joint_trajectory()
    traj.metadata["operator"] = "ds"
    motion = MotionTrajectory(
        id="motion-1",
        skeleton=traj.skeleton,
        trajectory=traj,
        marker_reference=MarkerTrajectory(
            id="m-1",
            markers=["LASI"],
            frames=[MarkerFrame(timestamp=0.0, positions={"LASI": [0.1, 0.2, 0.3]})],
        ),
        subject={"height_m": 1.8},
        sport="golf",
        club="driver",
        source_provenance={"format": "bvh"},
        metadata={"capture": "rig-a"},
    )
    res = write_any(motion, tmp_path / "inventory.mot", allow_lossy=True)
    reported = set(res.dropped_fields)
    unreachable = set(MotionTrajectory.model_fields) - {"skeleton", "trajectory"}
    assert unreachable <= reported
    assert {"trajectory_id", "trajectory_metadata"} <= reported


def test_opensim_sink_fails_closed_on_lossy_drops_and_allows_opt_in(
    tmp_path: Path,
) -> None:
    # 1. qdot dropped when writing JointTrajectory
    traj_with_qdot = _make_joint_trajectory(with_qdot=True)
    out_qdot = tmp_path / "with_qdot.mot"
    with pytest.raises(LossyConversionError):
        write_any(traj_with_qdot, out_qdot)
    assert not out_qdot.exists()

    res_qdot = write_any(traj_with_qdot, out_qdot, allow_lossy=True)
    assert res_qdot.lossy is True
    assert "qdot" in res_qdot.dropped_fields

    # 2. marker_reference dropped when writing MotionTrajectory
    traj = _make_joint_trajectory()
    motion = MotionTrajectory(
        id="motion-1",
        skeleton=traj.skeleton,
        trajectory=traj,
        marker_reference=MarkerTrajectory(
            id="m-1",
            markers=["LASI"],
            frames=[MarkerFrame(timestamp=0.0, positions={"LASI": [0.1, 0.2, 0.3]})],
        ),
    )
    out_mot = tmp_path / "with_markers.sto"
    with pytest.raises(LossyConversionError):
        write_any(motion, out_mot)
    res_mot = write_any(motion, out_mot, allow_lossy=True)
    assert res_mot.lossy is True
    assert "marker_reference" in res_mot.dropped_fields

    # 3. projectable payload via to_joint_trajectory()
    out_proj = tmp_path / "projected.mot"
    with pytest.raises(LossyConversionError):
        write_any(_DummyProjectable(), out_proj)
    res_proj = write_any(_DummyProjectable(), out_proj, allow_lossy=True)
    assert res_proj.lossy is True
    assert "projected_to_joints" in res_proj.dropped_fields


def test_opensim_sink_rejects_unsupported_payload_and_whitespace_names(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError):
        write_any("not-a-trajectory", tmp_path / "bad.mot")

    ws_skel = SkeletonRig(
        id="ws-rig",
        joints={"bad joint": JointDef(name="bad joint", parent=None, axes=["X"])},
        root_joint="bad joint",
    )
    ws_traj = JointTrajectory(
        id="ws-traj",
        skeleton=ws_skel,
        frames=[JointStateFrame(timestamp=0.0, q=[0.1], frame_index=0)],
    )
    with pytest.raises(ValueError, match="whitespace"):
        write_any(ws_traj, tmp_path / "bad_ws.sto", allow_lossy=True)


def test_opensim_sink_expands_multi_dof_joints_and_reports_the_lost_skeleton(
    tmp_path: Path,
) -> None:
    skel = SkeletonRig(
        id="multi-dof",
        joints={
            "hip_r": JointDef(name="hip_r", parent=None, axes=["X", "Y"]),
        },
        root_joint="hip_r",
    )
    traj = JointTrajectory(
        id="multi-traj",
        skeleton=skel,
        frames=[JointStateFrame(timestamp=0.0, q=[0.3, -0.4], frame_index=0)],
    )
    out = tmp_path / "multi.mot"
    with pytest.raises(LossyConversionError, match="skeleton"):
        write_any(traj, out)
    res = write_any(traj, out, allow_lossy=True)
    assert res.dropped_fields == ("id", "skeleton")
    loaded = OpenSimSTOMOTAdapter().load(out)
    assert list(loaded.skeleton.joints.keys()) == ["hip_r_X", "hip_r_Y"]
    for sv, dv in zip(traj.frames[0].q, loaded.trajectory.frames[0].q, strict=True):
        assert math.isclose(sv, dv, abs_tol=1e-12, rel_tol=0.0)


def test_opensim_sink_reports_dropped_offsets_and_motion_context(
    tmp_path: Path,
) -> None:
    traj = _make_joint_trajectory()
    motion = MotionTrajectory(
        id="motion-1", skeleton=traj.skeleton, trajectory=traj, club="driver"
    )
    traj.skeleton.joints["hip_flexion_r"].tpose_offset = [0.0, -0.4, 0.0]
    res = write_any(motion, tmp_path / "context.mot", allow_lossy=True)
    assert set(res.dropped_fields) == {
        "id",
        "club",
        "created_at",
        "trajectory_id",
        "skeleton",
    }


def test_opensim_sink_rejects_repeated_column_names(tmp_path: Path) -> None:
    """The reader merges repeated names, so the file could not be loaded again."""
    joints = {
        "hip": JointDef(name="hip", parent=None, axes=["X", "Y"]),
        "hip_X": JointDef(name="hip_X", parent="hip", axes=["X"]),
    }
    traj = JointTrajectory(
        id="repeated",
        skeleton=SkeletonRig(id="rig", joints=joints, root_joint="hip"),
        frames=[JointStateFrame(timestamp=0.0, q=[0.1, 0.2, 0.3], frame_index=0)],
    )
    out = tmp_path / "repeated.mot"
    with pytest.raises(ValueError, match="hip_X"):
        write_any(traj, out, allow_lossy=True)
    assert not out.exists()


@pytest.mark.parametrize("lost", [{"up_axis": "+Z"}, {"scale": 2.0}])
def test_opensim_sink_reports_a_lost_up_axis_or_scale(
    tmp_path: Path, lost: dict[str, Any]
) -> None:
    traj = _make_joint_trajectory()
    traj.skeleton = traj.skeleton.model_copy(update=lost)
    out = tmp_path / "rig.mot"
    with pytest.raises(LossyConversionError, match="skeleton"):
        write_any(traj, out)
    assert not out.exists()


def _repoint_root(skeleton: SkeletonRig) -> SkeletonRig:
    """Declare the trailing joint as root while the column order is unchanged."""
    return skeleton.model_copy(update={"root_joint": "hip_flexion_r"})


def _unlink_children(skeleton: SkeletonRig) -> SkeletonRig:
    """Drop every declared child link while each parent link stays intact."""
    joints = {
        name: joint.model_copy(update={"children": []})
        for name, joint in skeleton.joints.items()
    }
    return skeleton.model_copy(update={"joints": joints})


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(_repoint_root, id="root_joint"),
        pytest.param(_unlink_children, id="children"),
    ],
)
def test_opensim_sink_reports_a_lost_root_joint_or_child_chain(
    tmp_path: Path, mutate: Callable[[SkeletonRig], SkeletonRig]
) -> None:
    """The reader derives root and children from column order, so both are lost."""
    traj = _make_joint_trajectory()
    traj.skeleton = mutate(traj.skeleton)
    out = tmp_path / "shape.mot"
    with pytest.raises(LossyConversionError, match="skeleton"):
        write_any(traj, out)
    assert not out.exists()
    res = write_any(traj, out, allow_lossy=True)
    assert "skeleton" in res.dropped_fields


def test_opensim_sink_reports_lost_labels_frame_numbers_and_rig(
    tmp_path: Path,
) -> None:
    traj = _make_joint_trajectory()
    traj.frames[1].frame_index = 7
    other_rig = traj.skeleton.model_copy(update={"scale": 1.1})
    motion = MotionTrajectory(id="motion-1", skeleton=other_rig, trajectory=traj)
    out = tmp_path / "labels.mot"
    res = write_any(motion, out, allow_lossy=True)
    assert set(res.dropped_fields) == {
        "skeleton",
        "frame_index",
        "id",
        "created_at",
        "trajectory_id",
    }

    labelled = _make_joint_trajectory()
    labelled.skeleton.joints["pelvis_tilt"].semantic_label = "pelvis"
    with pytest.raises(LossyConversionError, match="skeleton"):
        write_any(labelled, out)
