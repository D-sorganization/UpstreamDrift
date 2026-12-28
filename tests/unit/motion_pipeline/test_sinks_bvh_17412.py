"""Unit tests for the BVH mocap sink adapter (#17412)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_pipeline.contracts import (
    JointDef,
    JointLimit,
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
from src.shared.python.motion_pipeline.sources.bvh_adapter import BVHAdapter

pytestmark = pytest.mark.unit


def _make_bvh_skeleton() -> SkeletonRig:
    return SkeletonRig(
        id="bvh-test-rig",
        joints={
            "Hips": JointDef(
                name="Hips",
                parent=None,
                children=["Spine"],
                tpose_offset=[0.0, 1.0, 0.0],
                axes=["X", "Y", "Z"],
            ),
            "Spine": JointDef(
                name="Spine",
                parent="Hips",
                children=[],
                tpose_offset=[0.0, 0.25, 0.0],
                axes=["X", "Y", "Z"],
            ),
        },
        root_joint="Hips",
    )


def _make_bvh_trajectory(*, with_qdot: bool = False) -> JointTrajectory:
    skel = _make_bvh_skeleton()
    frames = [
        JointStateFrame(
            timestamp=0.0,
            q=[0.1, -0.2, 0.3, -0.05, 0.15, -0.25],
            qdot=[0.0] * 6 if with_qdot else None,
            frame_index=0,
        ),
        JointStateFrame(
            timestamp=0.01,
            q=[0.12, -0.18, 0.31, -0.04, 0.16, -0.22],
            qdot=[0.1] * 6 if with_qdot else None,
            frame_index=1,
        ),
    ]
    return JointTrajectory(id="bvh-traj", skeleton=skel, frames=frames)


class _DummyProjectable:
    def to_joint_trajectory(self) -> JointTrajectory:
        return _make_bvh_trajectory()


def test_bvh_sink_registered_and_round_trips_within_tolerance(tmp_path: Path) -> None:
    assert "bvh" in list_sinks()
    sink = get_sink("swing.bvh")
    assert sink.format_name == "bvh"

    traj = _make_bvh_trajectory()
    out = tmp_path / "swing.bvh"
    res = write_any(traj, out)
    assert res.path == out
    assert res.format_name == "bvh"
    assert res.frame_count == 2
    assert res.lossy is False
    assert res.dropped_fields == ()

    loaded = BVHAdapter().load(out)
    assert list(loaded.skeleton.joints.keys()) == ["Hips", "Spine"]
    assert len(loaded.frames) == 2
    for src_f, dst_f in zip(traj.frames, loaded.frames, strict=True):
        assert math.isclose(src_f.timestamp, dst_f.timestamp, abs_tol=1e-9, rel_tol=0.0)
        for sv, dv in zip(src_f.q, dst_f.q, strict=True):
            assert math.isclose(sv, dv, abs_tol=1e-6, rel_tol=0.0)


def test_bvh_sink_fails_closed_on_lossy_drops_and_allows_opt_in(tmp_path: Path) -> None:
    traj_qdot = _make_bvh_trajectory(with_qdot=True)
    out_qdot = tmp_path / "qdot.bvh"
    with pytest.raises(LossyConversionError):
        write_any(traj_qdot, out_qdot)
    assert not out_qdot.exists()

    res_qdot = write_any(traj_qdot, out_qdot, allow_lossy=True)
    assert res_qdot.lossy is True
    assert "qdot" in res_qdot.dropped_fields

    traj = _make_bvh_trajectory()
    motion = MotionTrajectory(
        id="motion-bvh",
        skeleton=traj.skeleton,
        trajectory=traj,
        marker_reference=MarkerTrajectory(
            id="m-1",
            markers=["LASI"],
            frames=[MarkerFrame(timestamp=0.0, positions={"LASI": [0.1, 0.2, 0.3]})],
        ),
    )
    out_mot = tmp_path / "mot.bvh"
    with pytest.raises(LossyConversionError):
        write_any(motion, out_mot)
    res_mot = write_any(motion, out_mot, allow_lossy=True)
    assert res_mot.lossy is True
    assert "marker_reference" in res_mot.dropped_fields

    out_proj = tmp_path / "proj.bvh"
    with pytest.raises(LossyConversionError):
        write_any(_DummyProjectable(), out_proj)
    res_proj = write_any(_DummyProjectable(), out_proj, allow_lossy=True)
    assert res_proj.lossy is True
    assert "projected_to_joints" in res_proj.dropped_fields


def test_bvh_sink_rejects_unsupported_payload_and_whitespace_names(
    tmp_path: Path,
) -> None:
    with pytest.raises(TypeError):
        write_any("not-a-trajectory", tmp_path / "bad.bvh")

    ws_skel = SkeletonRig(
        id="ws-bvh",
        joints={"Bad Joint": JointDef(name="Bad Joint", parent=None)},
        root_joint="Bad Joint",
    )
    ws_traj = JointTrajectory(
        id="ws-bvh-traj",
        skeleton=ws_skel,
        frames=[JointStateFrame(timestamp=0.0, q=[0.1, 0.2, 0.3], frame_index=0)],
    )
    with pytest.raises(ValueError, match="whitespace"):
        write_any(ws_traj, tmp_path / "ws.bvh")


def _rig(joints: dict[str, JointDef], q: list[float], **kwargs: Any) -> JointTrajectory:
    return JointTrajectory(
        id="rig-traj",
        skeleton=SkeletonRig(id="rig", joints=joints, root_joint="Hips"),
        frames=[JointStateFrame(timestamp=0.0, q=q, frame_index=0)],
        **kwargs,
    )


def test_bvh_sink_keeps_each_value_with_its_joint(tmp_path: Path) -> None:
    """``q`` follows ``skeleton.joints``; the file follows the hierarchy."""
    joints = {
        "Hips": JointDef(name="Hips", axes=["X"]),
        "LegR": JointDef(name="LegR", parent="Hips", axes=["Z"]),
        "Spine": JointDef(name="Spine", parent="Hips", axes=["-Y"]),
        "FootR": JointDef(name="FootR", parent="LegR", axes=["X"]),
    }
    out = tmp_path / "branches.bvh"
    write_any(_rig(joints, [math.radians(v) for v in (1, 2, 3, 4)]), out)
    lines = [line.split() for line in out.read_text(encoding="utf-8").splitlines()]
    names = [line[1] for line in lines if line[0] in ("ROOT", "JOINT")]
    channels = [line[2:] for line in lines if line[0] == "CHANNELS"]
    assert names == ["Hips", "LegR", "FootR", "Spine"]
    assert channels == [["Xrotation"], ["Zrotation"], ["Xrotation"], ["Yrotation"]]
    assert [float(v) for v in lines[-1]] == pytest.approx([1, 2, 4, -3])


def test_bvh_sink_refuses_loose_joints_and_translations(tmp_path: Path) -> None:
    loose = {
        "Hips": JointDef(name="Hips", axes=["X"]),
        "Club": JointDef(name="Club", axes=["X"]),
    }
    with pytest.raises(ValueError, match="Club"):
        write_any(_rig(loose, [0.1, 0.2]), tmp_path / "loose.bvh")

    # A pelvis height of 0.9 m must not become a rotation of 51.6 degrees.
    moved = {"translational_coordinates": ["Hips"]}
    traj = _rig({"Hips": JointDef(name="Hips", axes=["X"])}, [0.9], metadata=moved)
    with pytest.raises(ValueError, match="translations"):
        write_any(traj, tmp_path / "moved.bvh")


def test_bvh_sink_strict_rejects_dropped_bvh_translations(tmp_path: Path) -> None:
    """BVHAdapter-style translation metadata must not be silently dropped."""
    cases: list[tuple[dict[str, Any], tuple[str, ...]]] = [
        (
            {"root_translation": [[0.0, 1.0, 0.0], [0.1, 1.0, 0.0]]},
            ("root_translation",),
        ),
        (
            {"joint_translations": {"Spine": [[0.0, 0.1, 0.0]]}},
            ("joint_translations",),
        ),
        (
            {
                "root_translation": [[0.0, 1.0, 0.0]],
                "joint_translations": {"Spine": [[0.0, 0.1, 0.0]]},
                "translation_units": "cm",
            },
            ("root_translation", "joint_translations"),
        ),
    ]
    for idx, (metadata, expected) in enumerate(cases):
        traj = _make_bvh_trajectory()
        traj.metadata = dict(metadata)
        out = tmp_path / f"translations_{idx}.bvh"
        with pytest.raises(LossyConversionError):
            write_any(traj, out, allow_lossy=False)
        assert not out.exists()

        res = write_any(traj, out, allow_lossy=True)
        assert res.lossy is True
        assert res.dropped_fields == expected
        assert out.exists()


def test_bvh_sink_strict_rejects_translations_via_motion_trajectory(
    tmp_path: Path,
) -> None:
    traj = _make_bvh_trajectory()
    traj.metadata = {"root_translation": [[0.0, 1.0, 0.0]]}
    motion = MotionTrajectory(
        id="motion-translations", skeleton=traj.skeleton, trajectory=traj
    )
    out = tmp_path / "motion_translations.bvh"
    with pytest.raises(LossyConversionError):
        write_any(motion, out, allow_lossy=False)
    assert not out.exists()


def test_bvh_sink_ignores_empty_translation_metadata(tmp_path: Path) -> None:
    traj = _make_bvh_trajectory()
    traj.metadata = {"root_translation": [], "joint_translations": {}}
    res = write_any(traj, tmp_path / "empty_translations.bvh", allow_lossy=False)
    assert res.lossy is False
    assert res.dropped_fields == ()


def test_bvh_sink_reports_lost_timing_limits_and_context(tmp_path: Path) -> None:
    traj = _make_bvh_trajectory()
    traj.frames[1].timestamp = 0.02
    traj.frames[0].timestamp = 0.01
    traj.skeleton.up_axis = "+Z"
    joint = traj.skeleton.joints["Spine"]
    joint.limits = [JointLimit(lower=-1.0, upper=1.0) for _ in range(3)]
    motion = MotionTrajectory(
        id="motion", skeleton=traj.skeleton, trajectory=traj, club="driver"
    )
    out = tmp_path / "context.bvh"
    with pytest.raises(LossyConversionError):
        write_any(motion, out)
    res = write_any(motion, out, allow_lossy=True)
    assert res.dropped_fields == ("club", "limits", "up_axis_or_scale", "timestamps")


def test_bvh_sink_reports_lost_labels_frame_numbers_and_rig(tmp_path: Path) -> None:
    traj = _make_bvh_trajectory()
    other_rig = traj.skeleton.model_copy(update={"scale": 1.1})
    traj.skeleton.joints["Spine"].semantic_label = "lumbar"
    traj.frames[1].frame_index = 7
    motion = MotionTrajectory(id="motion", skeleton=other_rig, trajectory=traj)
    out = tmp_path / "labels.bvh"
    with pytest.raises(LossyConversionError):
        write_any(motion, out)
    res = write_any(motion, out, allow_lossy=True)
    assert res.dropped_fields == ("skeleton", "semantic_label", "frame_index")
