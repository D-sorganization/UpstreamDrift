"""Verify the two shipped trace examples against public captures and independent geometry."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.export_arm_examples import export_example, marker_angles

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = ROOT / "ui/src/components/analysis/traceReview/examples"


def test_only_the_named_examples_are_available() -> None:
    for key in ("owner", "driver.c3d", "other", "../Iron"):
        with pytest.raises(ValueError, match="driver or iron"):
            export_example(key)


def test_nonfinite_and_collapsed_rays_are_missing() -> None:
    shoulder = np.tile([1.0, 0.0, 0.0], (4, 1))
    elbow = np.zeros_like(shoulder)
    wrist = np.array([[0.0, 1.0, 0.0], [-1, 0, 0], [np.nan, 0, 0], [0, 0, 0]])
    actual = marker_angles(shoulder, elbow, wrist)
    np.testing.assert_allclose(actual, [np.pi / 2, np.pi, np.nan, np.nan])
    with pytest.raises(ValueError, match="matching"):
        marker_angles(shoulder, elbow, wrist[:2])


@pytest.mark.parametrize(
    ("club", "rate", "count", "top", "impact", "baseline"),
    [("driver", 360, 654, 397, 475, 476), ("iron", 359, 657, 394, 478, 480)],
)
def test_examples_match_source_positions(
    club: str, rate: int, count: int, top: int, impact: int, baseline: int
) -> None:
    pytest.importorskip("ezc3d")
    from src.shared.python.motion_matching.tour_capture_contract import (
        load_tour_capture,
    )

    expected = export_example(club)
    stored = json.loads((EXAMPLES / f"{club}.json").read_text(encoding="utf-8"))
    np.testing.assert_array_equal(stored["times"], np.arange(count) / rate)
    assert stored["events"] == expected["events"]
    assert stored["events"]["top"] == top
    assert stored["events"]["impact"] == impact
    assert stored["events"]["tour_baseline_impact"] == baseline
    assert stored["provenance"] == expected["provenance"]
    assert "degree" in stored["provenance"]["convention"]
    assert set(stored["channels"]) == {"r_elbow", "l_elbow"}
    capture = load_tour_capture(ROOT / f"data/C3D_TA_{club.title()}.c3d")
    for side in ("R", "L"):
        key = side.lower() + "_elbow"
        channel = stored["channels"][key]
        assert channel["unit"] == "deg"
        for field in ("unit", "frame", "definition", "label"):
            assert channel[field] == expected["channels"][key][field]
        points = [
            capture.points_m[:, capture.index(side + joint)]
            for joint in ("ShoulderBack", "ElbowOut", "WristTop")
        ]
        u, v = points[0] - points[1], points[2] - points[1]
        angle = np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), (u * v).sum(axis=1))
        for data in (channel, expected["channels"][key]):
            np.testing.assert_allclose(
                data["values"], np.degrees(angle), rtol=0, atol=1e-8
            )
