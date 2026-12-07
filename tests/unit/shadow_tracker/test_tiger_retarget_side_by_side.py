"""Side-by-side pixel reprojection of the retargeted Tiger Woods model."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from src.shared.python.shadow_tracker.tiger_markerless_retarget import (
    compare_retarget_side_by_side,
    write_side_by_side_comparison,
)

pytestmark = pytest.mark.unit

_WIDTH = 1280.0
_HEIGHT = 720.0
_SPINE_PX = abs((0.40 - 0.70) * _HEIGHT)
_SCALE = 0.55 / _SPINE_PX
_ANCHOR_X = 0.40 * _WIDTH
_OBSERVED_X = 0.65 * _WIDTH
_CLIP_M = 0.5
_MODEL_X = _ANCHOR_X + _CLIP_M / _SCALE
_CLIP_ERROR_PX = abs(_OBSERVED_X - _MODEL_X)
_NOT_AN_IMAGE_POINT = "model coordinate does not determine an image point"


def test_clipped_ankle_records_its_pixel_distance_and_stays_below_gate() -> None:
    comparison = compare_retarget_side_by_side(_shifted_rows(0.65), _receipt())
    point = _point(comparison.points, "frame-1", "left_ankle")
    shoulder = _point(comparison.points, "frame-1", "left_shoulder")
    measured = [item for item in comparison.points if item.status == "measured"]
    rmse = math.sqrt(_CLIP_ERROR_PX**2 / len(measured))

    assert comparison.model_id == "mujoco-tiger-woods-2000"
    assert comparison.qualification == "image_observations_only"
    assert comparison.status == "below_gate"
    assert comparison.scorecard.status == "below_gate"
    assert comparison.phase_annotations == "unavailable"
    assert comparison.shaft_angle == "unavailable"
    assert comparison.noise_floor == "unavailable"
    assert comparison.rendered_frames == "not_produced"
    assert comparison.source_video_pixels == "unavailable"
    assert comparison.pixel_reprojection == "measured"
    assert comparison.pixel_reprojection_rmse_px == pytest.approx(rmse, abs=1e-6)
    assert comparison.scorecard.pixel_reprojection == "measured"
    assert comparison.scorecard.pixel_reprojection_rmse_px == pytest.approx(
        rmse, abs=1e-6
    )
    assert "pixel_reprojection_unavailable" not in comparison.scorecard.failure_reasons
    assert point.status == "measured"
    assert point.observed_px is not None and point.model_px is not None
    assert point.observed_px[0] == pytest.approx(_OBSERVED_X, abs=1e-6)
    assert point.model_px[0] == pytest.approx(_MODEL_X, abs=1e-6)
    assert point.error_px == pytest.approx(_CLIP_ERROR_PX, abs=1e-6)
    assert shoulder.status == "unavailable"
    assert shoulder.model_px is None and shoulder.error_px is None
    assert shoulder.reason == _NOT_AN_IMAGE_POINT
    assert "noise_floor_unavailable" in comparison.scorecard.failure_reasons
    assert "phase_annotations_unavailable" in comparison.scorecard.failure_reasons
    assert "shaft_angle_unavailable" in comparison.scorecard.failure_reasons


def test_zero_pixel_error_does_not_pass_the_gate() -> None:
    comparison = compare_retarget_side_by_side(_shifted_rows(0.40), _receipt())
    assert comparison.pixel_reprojection == "measured"
    assert comparison.pixel_reprojection_rmse_px == pytest.approx(0.0, abs=1e-6)
    assert comparison.status == "below_gate"
    with pytest.raises(ValueError, match="below_gate"):
        replace(comparison, status="pass")


def test_torso_without_ankles_says_pixel_reprojection_is_unavailable() -> None:
    comparison = compare_retarget_side_by_side([_row("frame-0", _torso())], _receipt())
    assert comparison.pixel_reprojection == "unavailable"
    assert comparison.pixel_reprojection_rmse_px is None
    assert comparison.pixel_reprojection_reason == "ankle origin is unavailable"
    assert comparison.status == "below_gate"
    assert comparison.rendered_frames == "not_produced"
    assert all(point.status == "unavailable" for point in comparison.points)
    assert all(point.model_px is None for point in comparison.points)
    assert "pixel_reprojection_unavailable" in comparison.scorecard.failure_reasons
    assert comparison.scorecard.pixel_reprojection == "unavailable"


def test_side_by_side_refuses_invented_phase_shaft_and_noise() -> None:
    rows = _shifted_rows(0.40)
    receipt = _receipt()
    phased = json.loads(json.dumps(rows))
    phased[0]["phase"] = "impact"
    with pytest.raises(ValueError, match="phase"):
        compare_retarget_side_by_side(phased, receipt)
    noisy = dict(receipt, noise_floor={"keypoint_rmse_px": 4.0})
    with pytest.raises(ValueError, match="noise floor"):
        compare_retarget_side_by_side(rows, noisy)
    shafted = dict(receipt, shaft_angle_deg=20.0)
    with pytest.raises(ValueError, match="shaft"):
        compare_retarget_side_by_side(rows, shafted)


def test_side_by_side_json_keeps_rendered_frames_out(tmp_path: Path) -> None:
    comparison = compare_retarget_side_by_side(_shifted_rows(0.65), _receipt())
    destination = tmp_path / "side-by-side.json"
    write_side_by_side_comparison(comparison, destination)
    payload = json.loads(destination.read_text(encoding="utf-8"))
    assert payload["rendered_frames"] == "not_produced"
    assert payload["source_video_pixels"] == "unavailable"
    assert payload["status"] == "below_gate"
    assert "frame_png" not in destination.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="rendered frames"):
        write_side_by_side_comparison(comparison, tmp_path / "overlay.png")


def _point(points: tuple, frame_id: str, landmark: str):
    return next(
        item
        for item in points
        if item.frame_id == frame_id and item.landmark == landmark
    )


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


def _row(frame_id: str, landmarks: dict) -> dict:
    return {
        "frame": {"frame_id": frame_id, "physical_time_s": None},
        "observation": {
            "status": "detected",
            "coordinate_system": "normalized_image_xy",
            "landmarks": landmarks,
            "pose_3d": {"status": "unavailable"},
            "club": {"status": "inlier"},
        },
    }


def _torso() -> dict:
    return {
        "nose": _pt(0.55, 0.20),
        "left_hip": _pt(0.40, 0.70),
        "right_hip": _pt(0.40, 0.70),
        "left_shoulder": _pt(0.40, 0.40),
        "right_shoulder": _pt(0.40, 0.40),
    }


def _shifted_rows(left_ankle_x: float) -> list[dict]:
    address = _torso()
    address["left_ankle"] = _pt(0.40, 0.90)
    address["right_ankle"] = _pt(0.40, 0.90)
    moved = json.loads(json.dumps(address))
    moved["left_ankle"]["x"] = left_ankle_x
    return [_row("frame-0", address), _row("frame-1", moved)]
