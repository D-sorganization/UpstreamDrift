"""End-to-end tests running the real MotionPipeline on bundled golden files (#17476)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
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
    MotionTrajectory,
    SkeletonRig,
)
from src.shared.python.motion_pipeline.orchestrator import (
    AdapterOverride,
    InvalidInputError,
    MotionPipeline,
    PipelineConfig,
    Stage,
    StageResult,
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
    missing = set(REQUIRED_GOLDEN_FILES) - {p.name for p in _LOADABLE_GOLDENS}
    assert not missing, f"Required golden files not loadable: {sorted(missing)}"


@pytest.mark.parametrize(
    "golden_path", _LOADABLE_GOLDENS, ids=[p.name for p in _LOADABLE_GOLDENS]
)
def test_real_pipeline_runs_end_to_end_on_loadable_golden_file(
    golden_path: Path,
) -> None:
    """Real MotionPipeline (no stage mocks) succeeds end-to-end on each golden file."""
    pytest.importorskip("mujoco")
    cfg = PipelineConfig(
        adapter=AdapterOverride(format="auto"),
        ik_backend="geometric",
        matching_backend="mujoco",
    )
    result = MotionPipeline(cfg).run(golden_path)

    assert isinstance(result, MotionMatchingResult)
    assert result.success is True, f"{golden_path.name} failed: {result.message}"
    assert result.matched_trajectory is not None

    matched = result.matched_trajectory
    dofs = matched.skeleton.num_dofs
    assert dofs >= 1 and matched.trajectory.frames
    timestamps = [f.timestamp for f in matched.trajectory.frames]
    assert timestamps == sorted(timestamps)
    assert all(
        f.num_dofs == dofs and all(math.isfinite(v) for v in f.q)
        for f in matched.trajectory.frames
    )
    assert result.error_metrics and all(
        math.isfinite(v) for v in result.error_metrics.values()
    )
    assert result.torques is not None and result.torques.frames
    assert any(abs(t) > 0.0 for f in result.torques.frames for t in f.tau)

    audit = result.metadata.get("audit_log", [])
    assert [e["stage"] for e in audit] == [s.value for s in Stage]
    assert all(e["success"] is True for e in audit)


def test_scale_skeleton_rejects_invalid_types_with_type_error() -> None:
    rig = SkeletonRig(
        id="dbc-rig",
        joints={"root": JointDef(name="root", parent=None, axes=["X"])},
        root_joint="root",
    )
    jtraj = JointTrajectory(
        id="dbc-j", skeleton=rig, frames=[JointStateFrame(timestamp=0.0, q=[0.0])]
    )
    frame = MarkerFrame(
        timestamp=0.0, markers={"RASI": Marker(name="RASI", x=0.1, y=0.2, z=0.3)}
    )
    with pytest.raises(TypeError, match="MarkerFrame or MarkerTrajectory"):
        scale_skeleton(rig, jtraj)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="SkeletonRig"):
        scale_skeleton(True, jtraj)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="marker_to_segment"):
        scale_skeleton(rig, frame, marker_to_segment="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="segment_pairs"):
        scale_skeleton(rig, frame, segment_pairs="bad")  # type: ignore[arg-type]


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


def test_default_skeleton_dbc_and_root_collision() -> None:
    for bad in ("bad", True, 123):
        with pytest.raises(TypeError, match="KeypointSequence"):
            keypoints_to_marker_trajectory(bad)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="MarkerTrajectory or KeypointSequence"):
        build_default_skeleton(False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty trajectory"):
        build_default_skeleton(MarkerTrajectory.model_construct(id="e", frames=[]))
    with pytest.raises(ValueError, match="empty marker frames"):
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


def _pipeline() -> MotionPipeline:
    return MotionPipeline(PipelineConfig(adapter=AdapterOverride(format="auto")))


def _swing(n_frames: int = 40) -> MarkerTrajectory:
    """A hand on a 0.7 m circle around a fixed shoulder; metres."""
    frames = []
    for idx in range(n_frames):
        angle = 0.05 * idx
        hand = Marker(
            name="HAND", x=0.7 * math.sin(angle), y=1.4 - 0.7 * math.cos(angle), z=0.0
        )
        shoulder = Marker(name="SHO", x=0.0, y=1.4, z=0.0)
        frames.append(
            MarkerFrame(timestamp=0.01 * idx, markers={"HAND": hand, "SHO": shoulder})
        )
    return MarkerTrajectory(id="swing", frames=frames)


def test_result_reports_that_the_inferred_rig_misses_the_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The matching rmse is 0 by construction; the marker fit must say the truth."""

    def fake_matching(trajectory: MotionTrajectory, _rig: SkeletonRig) -> StageResult:
        result = MotionMatchingResult(
            request_id="swing",
            success=True,
            matched_trajectory=trajectory,
            error_metrics={"rmse": 0.0},
        )
        return StageResult(success=True, data=result, metadata={})

    pipeline = _pipeline()
    monkeypatch.setattr(pipeline, "_run_motion_matching", fake_matching)
    result = pipeline.run(_swing())
    assert result.error_metrics["rmse"] == 0.0
    assert result.metadata["marker_fit"]["ik_marker_max_error"] > 0.5
    assert result.metadata["skeleton_inferred"] is True
    assert "not anatomical" in (result.message or "")


def test_default_skeleton_covers_markers_that_appear_late() -> None:
    traj = _swing()
    traj.frames[0].markers.clear()
    del traj.frames[1].markers["HAND"]
    assert set(build_default_skeleton(traj).joints) == {"root", "SHO", "HAND"}


def test_undetected_keypoints_are_left_out_and_nothing_seen_is_refused() -> None:
    def sequence(confidence: float) -> KeypointSequence:
        points = [
            Keypoint(x=0.0, y=0.0, confidence=confidence, name="nose"),
            Keypoint(x=5.0, y=6.0, confidence=confidence, name="hip"),
        ]
        frame = KeypointFrame(timestamp=0.0, keypoints=points, schema_name="COCO_17")
        return KeypointSequence(id="k", frames=[frame])

    seen = sequence(1.0)
    seen.frames[0].keypoints[0].confidence = 0.0
    assert list(keypoints_to_marker_trajectory(seen).frames[0].markers) == ["hip"]
    with pytest.raises(InvalidInputError, match="empty marker frames"):
        _pipeline().run(sequence(0.0))


@pytest.mark.parametrize(
    ("filename", "wrist_index"),
    [
        ("alphapose.json", 9),
        ("hrnet.json", 9),
        ("mediapipe.json", 15),
        ("openpose_keypoints.json", 7),
    ],
)
def test_anonymous_detector_points_use_schema_indices(
    filename: str, wrist_index: int
) -> None:
    source = load_any(GOLDEN_DIR / filename)
    assert isinstance(source, KeypointSequence)
    first = source.frames[0]
    first.keypoints[0].confidence = 0.0
    wrist = first.keypoints[wrist_index]
    converted = keypoints_to_marker_trajectory(source)
    assert "nose" not in converted.frames[0].markers
    assert converted.frames[0].markers["left_wrist"].x == wrist.x
    assert wrist.name is None
    rig = build_default_skeleton(source)
    assert rig.joints["left_wrist"].parent == "left_elbow"
    assert rig.metadata["body_model_schema"] == first.schema_name.lower()
    assert rig.metadata["source_id"] == source.id


def test_shortened_detector_frame_does_not_change_label_convention_mid_capture() -> (
    None
):
    source = load_any(GOLDEN_DIR / "hrnet.json")
    assert isinstance(source, KeypointSequence)
    source.frames[1].keypoints.pop(0)
    converted = keypoints_to_marker_trajectory(source)
    assert all("left_wrist" not in f.markers for f in converted.frames)
    assert all("coco_17_0" in f.markers for f in converted.frames)
    assert build_default_skeleton(source).root_joint == "root"


def test_custom_rig_keeps_the_existing_index_labels_for_anonymous_points() -> None:
    source = load_any(GOLDEN_DIR / "hrnet.json")
    assert isinstance(source, KeypointSequence)
    rig = SkeletonRig(
        id="indexed",
        root_joint="coco_17_0",
        joints={"coco_17_0": JointDef(name="coco_17_0", parent=None, axes=["Z"])},
    )
    scaled = _pipeline()._run_scaling(source, rig)
    assert scaled.success
    assert "coco_17_0" in scaled.data[0].frames[0].markers


@pytest.mark.parametrize("value", [True, np.bool_(False), np.inf, -np.inf, np.nan])
def test_bad_confidence_fails_before_and_after_conversion(value: float) -> None:
    source = load_any(GOLDEN_DIR / "hrnet.json")
    assert isinstance(source, KeypointSequence)
    source.frames[0].keypoints[0].confidence = value
    with pytest.raises(ValueError, match="confidence"):
        keypoints_to_marker_trajectory(source)
    with pytest.raises(ValueError, match="confidence"):
        Keypoint(x=0, y=0, confidence=value)
