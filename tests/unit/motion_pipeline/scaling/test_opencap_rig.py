"""Verify OpenCap inference against marker motion in metres (#18096)."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.shared.python.motion_pipeline import Marker, MarkerFrame, MarkerTrajectory
from src.shared.python.motion_pipeline.contracts import CanonicalObservations
from src.shared.python.motion_pipeline.ik.geometric_backend import forward_kinematics
from src.shared.python.motion_pipeline.orchestrator import (
    AdapterOverride,
    MotionPipeline,
    PipelineConfig,
)
from src.shared.python.motion_pipeline.scaling import build_default_skeleton
from src.shared.python.motion_pipeline.sinks.trc_sink import TRCSinkAdapter
from src.shared.python.motion_pipeline.sources import trc_adapter
from src.shared.python.motion_pipeline.sources.loader import load_source
from tests.unit.motion_pipeline.sources.opencap_fixtures import (
    OPENCAP_AUGMENTED_MARKERS,
    OPENCAP_DETECTOR_KEYPOINTS,
    write_opencap_session,
    write_trc,
)


pytestmark = pytest.mark.unit


def _pipeline(fmt: str) -> MotionPipeline:
    return MotionPipeline(PipelineConfig(adapter=AdapterOverride(format=fmt)))


def _swing() -> MarkerTrajectory:
    """Rotate the right arm about the shoulder and flex the left knee."""
    frames = []
    for i in range(13):
        angle = i / 12
        points = {
            "RHJC_study": (0.1, 1.0, 0.0),
            "LHJC_study": (-0.1, 1.0, 0.0),
            "C7_study": (0.0, 1.6, 0.0),
            "r_shoulder_study": (0.2, 1.5, 0.0),
            "L_shoulder_study": (-0.2, 1.5, 0.0),
            "RShoulder": (2.0 + i, 3.0, 4.0),
        }
        for sign, side in ((1, "l"), (-1, "m")):
            for joint, length in (("elbow", 0.3), ("wrist", 0.6)):
                points[f"r_{side}{joint}_study"] = (
                    0.2 + length * math.sin(angle),
                    1.5 - length * math.cos(angle),
                    sign * 0.025,
                )
        for sign, prefix in ((1, "m"), (-1, "")):
            x = -0.1 + sign * 0.03
            points[f"L_{prefix}knee_study"] = (x, 0.55, 0.0)
            points[f"L_{prefix}ankle_study"] = (
                x,
                0.55 - 0.4 * math.cos(angle),
                0.4 * math.sin(angle),
            )
        frames.append(
            MarkerFrame(
                timestamp=i / 60,
                frame_index=i + 1,
                markers={
                    n: Marker(name=n, x=x, y=y, z=z) for n, (x, y, z) in points.items()
                },
            )
        )
    return MarkerTrajectory(id="swing", frames=frames)


@pytest.mark.parametrize("fmt", ["opencap_session", "auto"])
def test_pipeline_fits_moving_augmented_sites(tmp_path: Path, fmt: str) -> None:
    pytest.importorskip("mujoco")
    path = tmp_path / "augmented.trc"
    TRCSinkAdapter().write(_swing(), path)
    result = _pipeline(fmt).run(path)
    assert result.success and result.matched_trajectory is not None
    assert result.metadata["marker_fit"]["ik_marker_max_error"] < 0.01
    rig = result.matched_trajectory.skeleton
    assert rig.metadata["body_model_schema"] == "opencap-laiuhlrich2022"
    assert rig.metadata["unmodelled_markers"] == ["RShoulder"]
    assert "r_mwrist_study" in rig.joints and "L_ankle_study" in rig.joints


def test_augmented_sites_and_detector_names_stay_distinct(tmp_path: Path) -> None:
    names = OPENCAP_AUGMENTED_MARKERS + OPENCAP_DETECTOR_KEYPOINTS
    path = write_trc(tmp_path / "MarkerData" / "trial.trc", names)
    data = _pipeline("opencap_session")._run_adapter(path).data
    assert isinstance(data, MarkerTrajectory)
    assert set(data.frames[0].markers) == set(names)
    rig = build_default_skeleton(data)
    assert set(OPENCAP_AUGMENTED_MARKERS) <= rig.joints.keys()
    assert set(rig.metadata["unmodelled_markers"]) == set(OPENCAP_DETECTOR_KEYPOINTS)
    parents = {name: j.parent for name, j in rig.joints.items()}
    assert {name for name, parent in parents.items() if parent is None} == {
        rig.root_joint
    }
    for side, hip in (("L", "LHJC_study"), ("r", "RHJC_study")):
        assert parents[f"{side}_thigh1_study"] == hip
        knee = parents[f"{side}_sh1_study"]
        elbow = parents[f"{side}_lwrist_study"]
        ankle = parents[f"{side}_toe_study"]
        assert knee and parents[knee] == hip
        assert ankle and parents[ankle] == knee
        assert elbow and parents[elbow] == f"{side}_shoulder_study"


def test_pelvis_turn_carries_the_opencap_shoulders() -> None:
    rig = build_default_skeleton(_swing())
    turn = [
        math.pi / 2 if name == rig.root_joint and axis == "Y" else 0.0
        for name, joint in rig.joints.items()
        for axis in joint.axes
    ]
    positions = forward_kinematics(rig, turn)
    assert positions["RHJC_study"] == pytest.approx((0.0, 1.0, -0.1))
    assert positions["r_shoulder_study"] == pytest.approx((0.0, 1.5, -0.2))
    assert positions["L_shoulder_study"] == pytest.approx((0.0, 1.5, 0.2))


def test_inference_requires_a_pelvis_and_respects_explicit_schema() -> None:
    swing = _swing()
    swing.metadata["marker_set_name"] = "OpenCap-LaiUhlrich2022"
    assert build_default_skeleton(swing).root_joint == "_pelvis"
    swing.metadata["source_schema"] = "custom"
    assert build_default_skeleton(swing).root_joint == "root"
    del swing.metadata["source_schema"]
    for frame in swing.frames:
        frame.markers["RHJC_study"].occluded = True
    assert build_default_skeleton(swing).root_joint == "root"


def test_late_hip_observation_sets_reference_frame(tmp_path: Path) -> None:
    swing = _swing()
    swing.frames[0].markers["LHJC_study"].occluded = True
    path = tmp_path / "augmented.trc"
    TRCSinkAdapter().write(swing, path, allow_lossy=True)
    stage = _pipeline("opencap_session")._run_adapter(path)
    assert stage.success, stage.error
    rig = build_default_skeleton(stage.data)
    assert rig.metadata["reference_frame"] == 1
    assert "LHJC_study" in rig.joints


def test_explicit_opencap_upload_survives_temporary_filename(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    client = pytest.importorskip("fastapi.testclient")
    from src.shared.python.motion_pipeline.api import create_app

    path = tmp_path / "trial.trc"
    TRCSinkAdapter().write(_swing(), path)
    with client.TestClient(create_app()) as api:
        response = api.post(
            "/api/v1/motion-pipeline/run",
            files={"file": (path.name, path.read_bytes(), "application/octet-stream")},
            data={"source_format": "opencap_session"},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["success"]
    assert body["metadata"]["marker_fit"]["ik_marker_max_error"] < 0.01


@pytest.mark.parametrize("filename", ["trial.trc", "markers.trc", "MarkerData/run.trc"])
def test_explicit_format_does_not_relabel_unrelated_trc(
    tmp_path: Path, filename: str
) -> None:
    path = write_trc(tmp_path / filename, ("other1", "other2"))
    stage = _pipeline("opencap_session")._run_adapter(path)
    assert not stage.success and stage.error_kind == "invalid_input"


@pytest.mark.parametrize("fmt", ["opencap_session", "auto"])
def test_session_directory_retains_subject_metadata(tmp_path: Path, fmt: str) -> None:
    session = write_opencap_session(tmp_path)
    data = load_source(session, format_hint=fmt)
    assert isinstance(data, CanonicalObservations)
    assert data.subject is not None
    assert data.subject["mass_kg"] == pytest.approx(79.5)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("fmt", ["opencap_session", "auto"])
@pytest.mark.parametrize("label", ["RHJC_study", "RShoulder", ""])
def test_rejects_ambiguous_opencap_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str, native: bool, fmt: str
) -> None:
    names = ("LHJC_study", label, "RHJC_study", "RShoulder")
    path = write_trc(tmp_path / "trial.trc", names, n_frames=1)
    _mock_native_trc(monkeypatch, names if native else ())

    with pytest.raises(ValueError, match=label or "NumMarkers"):
        load_source(path, format_hint=fmt)


def _mock_native_trc(monkeypatch: pytest.MonkeyPatch, names: tuple[str, ...]) -> None:
    monkeypatch.setattr(trc_adapter, "_HAS_RUST", bool(names))
    reader = Mock()
    reader.parse_trc.return_value = {
        "labels": names,
        "positions": [list(range(3 * len(names)))],
        "n_frames": 1,
        "fps": 60.0,
        "units": "m",
    }
    monkeypatch.setattr(trc_adapter, "_rust_io", reader)


def test_auto_load_recovers_when_native_parser_repeats_a_hip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ("LHJC_study", "RHJC_study")
    path = write_trc(tmp_path / "trial.trc", names, n_frames=1)
    _mock_native_trc(monkeypatch, ("LHJC_study", "LHJC_study"))
    data = load_source(path, format_hint="auto")
    assert isinstance(data, MarkerTrajectory)
    assert data.frames[0].markers["LHJC_study"].x == 0.0
    assert data.frames[0].markers["RHJC_study"].x == 1.0


@pytest.mark.parametrize("fmt", ["opencap_session", "auto"])
@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("hip", [("", " ", ""), ("1", " ", "3")])
def test_blank_hip_does_not_absorb_detector_coordinates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fmt: str,
    native: bool,
    hip: tuple[str, ...],
) -> None:
    names = ("LHJC_study", "RHJC_study", "RShoulder")
    path = write_trc(tmp_path / "trial.trc", names, n_frames=1)
    rows = path.read_text().splitlines()
    cells = rows[-1].split("\t")
    cells[5:8] = hip
    path.write_text("\n".join([*rows[:-1], "\t".join(cells)]))
    _mock_native_trc(monkeypatch, names if native else ())
    data = load_source(path, format_hint=fmt)
    assert isinstance(data, MarkerTrajectory)
    assert "RHJC_study" not in data.frames[0].markers
    assert data.frames[0].markers["RShoulder"].x == 2.0
