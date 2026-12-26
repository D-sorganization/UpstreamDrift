"""End-to-end tests running the real MotionPipeline on bundled golden files (#17476)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.shared.python.motion_pipeline.contracts import (
    JointDef,
    JointStateFrame,
    JointTrajectory,
    Keypoint,
    KeypointFrame,
    KeypointSequence,
    Marker,
    MarkerFrame,
    MarkerTrajectory,
    MotionMatchingResult,
    SkeletonRig,
)
from src.shared.python.motion_pipeline.orchestrator import (
    AdapterOverride,
    MotionPipeline,
    PipelineConfig,
    Stage,
)
from src.shared.python.motion_pipeline.scaling import (
    build_default_skeleton,
    keypoints_to_marker_trajectory,
    scale_skeleton,
)
from src.shared.python.motion_pipeline.sources.base import UnsupportedFormatError
from src.shared.python.motion_pipeline.sources.registry import load_any

pytestmark = [pytest.mark.unit, pytest.mark.motion_pipeline]

GOLDEN_DIR = (
    Path(__file__).resolve().parents[4]
    / "tests"
    / "data"
    / "motion_pipeline"
    / "golden"
)
REQUIRED_GOLDEN_FILES = (
    "alphapose.json",
    "hrnet.json",
    "mediapipe.json",
    "openpose_keypoints.json",
    "sample.bvh",
    "sample.mot",
    "sample.sto",
    "sample.trc",
)


def _discover_loadable_goldens() -> list[Path]:
    loadable: list[Path] = []
    for path in sorted(GOLDEN_DIR.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            load_any(path)
        except UnsupportedFormatError:
            continue
        loadable.append(path)
    return loadable


_LOADABLE_GOLDENS = _discover_loadable_goldens()


def test_required_golden_files_are_loadable() -> None:
    loaded_names = {p.name for p in _LOADABLE_GOLDENS}
    missing = [name for name in REQUIRED_GOLDEN_FILES if name not in loaded_names]
    assert not missing, f"Required golden files not loadable: {missing}"


@pytest.mark.parametrize(
    "golden_path", _LOADABLE_GOLDENS, ids=[p.name for p in _LOADABLE_GOLDENS]
)
def test_real_pipeline_runs_end_to_end_on_loadable_golden_file(
    golden_path: Path,
) -> None:
    """Real MotionPipeline (no stage mocks) succeeds end-to-end on each golden file."""
    pytest.importorskip("mujoco")
    config = PipelineConfig(
        adapter=AdapterOverride(format="auto"),
        ik_backend="geometric",
        matching_backend="mujoco",
    )
    result = MotionPipeline(config).run(golden_path)

    assert isinstance(result, MotionMatchingResult)
    assert result.success is True, f"{golden_path.name} failed: {result.message}"
    assert result.matched_trajectory is not None

    matched = result.matched_trajectory
    expected_dofs = matched.skeleton.num_dofs
    assert expected_dofs >= 1
    assert matched.trajectory.frames

    prev_ts: float | None = None
    for frame in matched.trajectory.frames:
        assert frame.num_dofs == expected_dofs
        assert all(math.isfinite(val) for val in frame.q)
        if prev_ts is not None:
            assert frame.timestamp >= prev_ts
        prev_ts = frame.timestamp

    assert result.error_metrics
    assert all(math.isfinite(v) for v in result.error_metrics.values())
    assert result.torques is not None and result.torques.frames
    assert any(abs(t) > 0.0 for f in result.torques.frames for t in f.tau)

    audit_log = result.metadata.get("audit_log", [])
    assert [e["stage"] for e in audit_log] == [s.value for s in Stage]
    assert all(e["success"] is True for e in audit_log)


def test_scale_skeleton_rejects_invalid_types_with_type_error() -> None:
    rig = SkeletonRig(
        id="dbc-rig",
        joints={"root": JointDef(name="root", parent=None, axes=["X"])},
        root_joint="root",
    )
    joint_traj = JointTrajectory(
        id="dbc-joint-traj",
        skeleton=rig,
        frames=[JointStateFrame(timestamp=0.0, q=[0.0])],
    )
    frame = MarkerFrame(
        timestamp=0.0, markers={"RASI": Marker(name="RASI", x=0.1, y=0.2, z=0.3)}
    )
    with pytest.raises(TypeError, match="MarkerFrame or MarkerTrajectory"):
        scale_skeleton(rig, joint_traj)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="SkeletonRig"):
        scale_skeleton(True, joint_traj)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="marker_to_segment"):
        scale_skeleton(rig, frame, marker_to_segment="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="segment_pairs"):
        scale_skeleton(rig, frame, segment_pairs="bad")  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_seq", ["not-a-sequence", True, 123])
def test_keypoints_to_marker_trajectory_rejects_wrong_types(bad_seq: object) -> None:
    with pytest.raises(TypeError, match="KeypointSequence"):
        keypoints_to_marker_trajectory(bad_seq)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("bad_x", "exc_type", "match"),
    [
        (float("nan"), ValueError, "finite"),
        (float("inf"), ValueError, "finite"),
        (True, TypeError, "real number"),
    ],
)
def test_keypoints_to_marker_trajectory_rejects_bad_coords(
    bad_x: object, exc_type: type[Exception], match: str
) -> None:
    kp = Keypoint.model_construct(x=bad_x, y=0.0, z=None, confidence=1.0)
    frame = KeypointFrame.model_construct(
        timestamp=0.0, keypoints=[kp], schema_name="COCO_17", frame_index=0
    )
    seq = KeypointSequence.model_construct(
        id="bad", frames=[frame], calibration=None, metadata={}
    )
    with pytest.raises(exc_type, match=match):
        keypoints_to_marker_trajectory(seq)


def test_build_default_skeleton_dbc_and_root_collision() -> None:
    with pytest.raises(TypeError, match="MarkerTrajectory or KeypointSequence"):
        build_default_skeleton(False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty trajectory"):
        build_default_skeleton(MarkerTrajectory.model_construct(id="e", frames=[]))
    with pytest.raises(ValueError, match="empty marker frame"):
        build_default_skeleton(
            MarkerTrajectory(id="e", frames=[MarkerFrame(timestamp=0.0)])
        )
    with pytest.raises(ValueError, match="at least one frame"):
        keypoints_to_marker_trajectory(
            KeypointSequence.model_construct(id="e", frames=[])
        )

    root_named = MarkerTrajectory(
        id="root-collision",
        frames=[
            MarkerFrame(
                timestamp=0.0,
                markers={
                    "root": Marker(name="root", x=0.1, y=0.2, z=0.3),
                    "tip": Marker(name="tip", x=0.4, y=0.5, z=0.6),
                },
            )
        ],
    )
    rig = build_default_skeleton(root_named)
    assert rig.root_joint == "_pipeline_root"
    assert {"_pipeline_root", "root", "tip"} == set(rig.joints.keys())
    assert rig.num_dofs == 5
