"""Retarget ingest observations onto the MuJoCo Tiger Woods model."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.shared.python.shadow_tracker.tiger_markerless_retarget import (
    retarget_markerless_observations,
    write_residual_scorecard,
)
from src.shared.python.shadow_tracker.tiger_trajectory_fitter import (
    SlidingWindowFitterConfig,
)

pytestmark = pytest.mark.unit

_WIDTH = 1280.0
_HEIGHT = 720.0
_HONESTY = (
    "noise_floor_unavailable",
    "phase_annotations_unavailable",
    "pixel_reprojection_unavailable",
    "shaft_angle_unavailable",
)


def test_known_spine_offset_is_retargeted_and_scored() -> None:
    card = retarget_markerless_observations(_torso_rows(0.4), _receipt())
    assert card.model_id == "mujoco-tiger-woods-2000"
    assert card.qualification == "image_observations_only"
    assert card.timebase == "unverified" and card.physical_time_verified is False
    assert card.fitted_angles is not None
    assert card.fitted_angles[0][0] == pytest.approx(0.4, abs=1e-6)
    assert card.mean_observed_joint_residual_rad == pytest.approx(0.0, abs=1e-6)
    assert "spine_flexion" in card.observed_columns
    assert card.unobserved_columns == (
        "lateral_lean",
        "axial_rotation",
        "lead_shoulder_elevation",
        "lead_elbow",
        "trail_shoulder_elevation",
        "trail_elbow",
        "lead_foot_x",
        "lead_foot_y",
        "trail_foot_x",
        "trail_foot_y",
        "trail_heel_lift",
    )
    assert card.status == "below_gate"
    assert set(_HONESTY).issubset(card.failure_reasons)
    assert "joint_residual_above_gate" not in card.failure_reasons


def test_offset_beyond_the_model_limit_keeps_its_residual() -> None:
    gate = SlidingWindowFitterConfig().reprojection_gate
    assert gate == 0.08
    card = retarget_markerless_observations(_torso_rows(1.5), _receipt())
    assert card.fitted_angles is not None
    assert card.fitted_angles[0][0] == pytest.approx(1.2, abs=1e-6)
    assert card.mean_observed_joint_residual_rad == pytest.approx(0.3, abs=1e-6)
    assert "joint_residual_above_gate" in card.failure_reasons
    assert card.status == "below_gate"


def test_full_observable_pose_closes_the_model_grip_without_a_pass() -> None:
    card = retarget_markerless_observations(_body_rows(0.4), _receipt())
    assert card.frame_count == 2
    assert card.fitted_angles is not None
    assert card.fitted_angles[0][0] == pytest.approx(0.4, abs=1e-5)
    assert card.fitted_angles[1][0] == pytest.approx(0.4, abs=1e-5)
    assert card.mean_observed_joint_residual_rad == pytest.approx(0.0, abs=1e-5)
    assert card.unobserved_columns == ("lateral_lean", "axial_rotation")
    assert card.grip_evaluable is True
    assert card.max_grip_separation_m == pytest.approx(0.0, abs=1e-6)
    assert card.grip_gate_passed is True
    assert card.failure_reasons == (
        "noise_floor_unavailable",
        "phase_annotations_unavailable",
        "shaft_angle_unavailable",
    )
    assert card.shaft_angle == "unavailable" and card.noise_floor == "unavailable"
    assert card.phase_annotations == "unavailable"
    assert card.pixel_reprojection == "measured"
    assert card.pixel_reprojection_rmse_px == pytest.approx(0.0, abs=1e-6)
    assert card.status == "below_gate"


def test_missing_body_coverage_is_not_filled_in(tmp_path: Path) -> None:
    rows = [
        _row("frame-0", {"left_wrist": _pt(0.4, 0.5), "right_wrist": _pt(0.4, 0.5)})
    ]
    card = retarget_markerless_observations(rows, _receipt())
    assert card.observed_columns == ()
    assert card.fitted_angles is None
    assert card.mean_observed_joint_residual_rad is None
    assert card.grip_evaluable is False and card.max_grip_separation_m is None
    assert card.frames_without_joints == 1
    assert "observed_joints_missing" in card.failure_reasons
    payload = json.loads(card.to_json())
    assert payload["shaft_angle"] == "unavailable"
    assert "angle_rad" not in card.to_json()
    assert "shaft_angle_deg" not in payload
    destination = tmp_path / "residual-scorecard.json"
    write_residual_scorecard(card, destination)
    written = json.loads(destination.read_text(encoding="utf-8"))
    assert written["content_sha256"] == card.content_sha256
    assert written["club_inlier_count"] == 1


def test_refuses_invented_phase_shaft_noise_or_physical_time() -> None:
    rows = _torso_rows(0.4)
    receipt = _receipt()
    phased = json.loads(json.dumps(rows))
    phased[0]["phase"] = "address"
    with pytest.raises(ValueError, match="phase"):
        retarget_markerless_observations(phased, receipt)
    timed = json.loads(json.dumps(rows))
    timed[0]["frame"]["physical_time_s"] = 1.0
    with pytest.raises(ValueError, match="physical time"):
        retarget_markerless_observations(timed, receipt)
    tripled = json.loads(json.dumps(rows))
    tripled[0]["observation"]["pose_3d"] = {"status": "available"}
    with pytest.raises(ValueError, match="pose_3d"):
        retarget_markerless_observations(tripled, receipt)
    noisy = dict(receipt, noise_floor={"keypoint_rmse_px": 8.0})
    with pytest.raises(ValueError, match="noise floor"):
        retarget_markerless_observations(rows, noisy)
    shafted = dict(receipt, shaft_angle_deg=12.0)
    with pytest.raises(ValueError, match="shaft"):
        retarget_markerless_observations(rows, shafted)
    verified = dict(receipt, physical_time_verified=True)
    with pytest.raises(ValueError, match="timebase|physical"):
        retarget_markerless_observations(rows, verified)


def _receipt() -> dict:
    return {
        "schema_version": "historical-capture/1.0.0",
        "qualification": "image_observations_only",
        "timebase": "unverified",
        "physical_time_verified": False,
        "phase_annotations": "unavailable",
        "pose_3d": {"status": "unavailable"},
    }


def _pt(x: float, y: float) -> dict[str, float]:
    return {"x": x, "y": y, "visibility": 0.9}


def _club() -> dict:
    return {
        "status": "inlier",
        "butt": {"x": 0.2, "y": 0.4},
        "clubhead": {"x": 0.5, "y": 0.4},
        "angle_rad": 1.23,
        "length_norm": 0.3,
    }


def _row(frame_id: str, landmarks: dict) -> dict:
    return {
        "frame": {"frame_id": frame_id, "physical_time_s": None},
        "observation": {
            "status": "detected",
            "coordinate_system": "normalized_image_xy",
            "landmarks": landmarks,
            "pose_3d": {"status": "unavailable"},
            "club": _club(),
        },
    }


def _torso(lean_rad: float) -> dict:
    hip_x, hip_y, shoulder_y = 0.40, 0.70, 0.40
    spine_y = (shoulder_y - hip_y) * _HEIGHT
    shoulder_x = hip_x + math.tan(lean_rad) * (-spine_y) / _WIDTH
    marks = {
        "nose": _pt(hip_x + 0.15, 0.20),
        "left_hip": _pt(hip_x, hip_y),
        "right_hip": _pt(hip_x, hip_y),
        "left_shoulder": _pt(shoulder_x, shoulder_y),
        "right_shoulder": _pt(shoulder_x, shoulder_y),
    }
    return marks


def _torso_rows(lean_rad: float) -> list[dict]:
    return [_row("frame-0", _torso(lean_rad))]


def _body_rows(lean_rad: float) -> list[dict]:
    base = _torso(lean_rad)
    shoulder_x = base["left_shoulder"]["x"]
    for side in ("left", "right"):
        base[f"{side}_elbow"] = _pt(shoulder_x, 0.55)
        base[f"{side}_wrist"] = _pt(shoulder_x + 0.12, 0.55)
        base[f"{side}_ankle"] = _pt(0.40, 0.90)
    return [_row(f"frame-{index}", json.loads(json.dumps(base))) for index in range(2)]
