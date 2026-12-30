"""Forward match gates and visual registration (#17957)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.flex_scorecard import (
    Track,
    render_comparison,
    score_match,
)

pytestmark = pytest.mark.unit


def track() -> Track:
    return Track(
        np.arange(5.0),
        np.zeros((5, 3)),
        np.tile([10.0, 0.0, 0.0], (5, 1)),
        np.zeros((5, 2, 3)),
        np.zeros((5, 2)),
    )


@pytest.fixture
def case() -> dict[str, Any]:
    return dict(
        reference=track(),
        actual=track(),
        impact=2,
        grip_gap_m=np.zeros(5),
        effort_nm=np.full((5, 2), 4.0),
        feedback_nm=np.ones((5, 2)),
        caps_nm=np.array([4.0, 5.0]),
        rom_rad=np.array([[-1.0, 1.0], [-1.0, 1.0]]),
        timings_s={"pd": (1.2, 0.8)},
    )


def test_inclusive_limits_and_feedback(case: dict[str, Any]) -> None:
    a = case["actual"]
    a.head_m[:, 0] = 0.01
    a.velocity_m_s[2, 0] = 10.2
    a.markers_m[1, 0, 0] = 0.015
    a.joints_rad[3, 1] = np.deg2rad(5.0)
    case["grip_gap_m"][4] = 0.003
    result = score_match(**case)
    assert result["verdict"] == "PASS"
    assert result["feedback_share"] == 0.25
    assert result["feedback_rms_nm"] == 1.0
    assert result["timings_s"]["pd"] == {"wall": 1.2, "cpu": 0.8}
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "gate",
    [
        "head_rms_mm",
        "impact_error_pct",
        "tangent_deg",
        "marker_mm",
        "joint_deg",
        "grip_mm",
        "torque_violations",
        "rom_violations",
    ],
)
def test_single_failure(case: dict[str, Any], gate: str) -> None:
    a = case["actual"]
    if gate == "head_rms_mm":
        a.head_m[0, :2] = 0.016
    elif gate == "impact_error_pct":
        a.velocity_m_s[2, 0] = 9.79
    elif gate == "tangent_deg":
        a.velocity_m_s[1] = 0
    elif gate == "marker_mm":
        a.markers_m[-1, 1, :2] = 0.011
    elif gate == "joint_deg":
        a.joints_rad[1, 1] = -0.09
    elif gate == "grip_mm":
        case["grip_gap_m"][1] = 0.0031
    elif gate == "torque_violations":
        case["effort_nm"][2, 0] = -4.01
    else:
        case["rom_rad"][1, 0] = 0.01
    assert score_match(**case)["failures"] == [gate]


def test_use_reference_speed_and_vector_direction(case: dict[str, Any]) -> None:
    case["reference"].velocity_m_s[0, 0] = 5
    case["actual"].velocity_m_s[0, 0] = -5
    assert score_match(**case)["verdict"] == "PASS"
    case["reference"].velocity_m_s[0, 0] += 0.01
    assert score_match(**case)["tangent_deg"] == 180


@pytest.mark.parametrize(
    "fault", ["time", "nonfinite", "gap", "shape", "impact", "timing", "speed"]
)
def test_invalid_evidence(case: dict[str, Any], fault: str) -> None:
    if fault == "time":
        case["actual"].time_s[1] += 0.1
    elif fault == "nonfinite":
        case["feedback_nm"][0, 1] = np.nan
    elif fault == "gap":
        case["grip_gap_m"][0] = -0.1
    elif fault == "shape":
        case["actual"].markers_m = np.zeros((5, 1, 3))
    elif fault == "impact":
        case["impact"] = -1
    elif fault == "timing":
        case["timings_s"]["pd"] = (1, -1)
    else:
        case["reference"].velocity_m_s[2] = 0
    with pytest.raises(ValueError):
        score_match(**case)


@pytest.mark.parametrize("frames", [(0, 1, 2, 3), (0, 1, 2, 2, 4), (-1, 0, 1, 2, 3)])
def test_refuse_incomplete_visual_evidence(frames: tuple[int, ...]) -> None:
    poses = np.ones((5, 1))
    with pytest.raises(ValueError, match="five"):
        render_comparison({}, poses, poses, frames)


@pytest.mark.slow
def test_driver_comparison() -> None:
    pytest.importorskip("mujoco")
    root = Path(__file__).resolve().parents[4]
    bundle = (
        root
        / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
    )
    with np.load(bundle) as data:
        image = render_comparison(
            json.loads(bytes(data["spec"])),
            data["target_q"],
            data["reference_q"],
            (0, 1103, 1214, 1325, 1650),
        )
    panels = np.split(np.asarray(image), 5, axis=1)
    assert all(p.std() > 10 for p in panels)
    assert all(not np.array_equal(panels[0], p) for p in panels[1:])
