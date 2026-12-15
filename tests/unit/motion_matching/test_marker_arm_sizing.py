"""Arm scale estimated from capture marker distances (#15258, #15296).

The shoulder, elbow and wrist markers sit on the skin outside the joints, so
the marker-to-marker distance is longer than the joint-to-joint length.
``arm_scale_from_markers`` removes the stated skin-to-joint offsets and
returns the scale against the de Leva arm lengths.

#15296 found two defects in the first version: one frame window (the
intersection of all six markers, which in the driver capture is the 128
frames where the trail acromion marker survives) and one arm scale shared by
the upper arm and the forearm. Each side is now sized over its own valid
window, and the upper arm and forearm scales are reported apart.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_matching.anthropometry import segment_parameters
from src.shared.python.motion_matching.marker_arm_sizing import (
    ArmMarkerSettings,
    arm_scale_from_markers,
)

pytestmark = pytest.mark.unit
STATURE_M, MASS_KG = 1.71, 78.0
LABELS = (
    "LShoulderTop",
    "LElbowOut",
    "LWristTop",
    "RShoulderTop",
    "RElbowOut",
    "RWristTop",
)


def _capture(
    scale: float = 1.0,
    frames: int = 40,
    settings: ArmMarkerSettings | None = None,
    *,
    upper_scale: float | dict[str, float] | None = None,
    fore_scale: float | dict[str, float] | None = None,
):
    """Markers on two straight arms of a known scale, swung through space.

    ``upper_scale`` and ``fore_scale`` (a number, or per side ``{"L":..,
    "R":..}``) override ``scale`` for one segment, standing for the segment
    scales #15296 asks the markers to resolve apart.
    """
    s = settings or ArmMarkerSettings()
    u = scale if upper_scale is None else upper_scale
    f = scale if fore_scale is None else fore_scale

    def _per(value: float | dict[str, float], side: str) -> float:
        """Read a segment scale, shared or per side."""
        return value[side] if isinstance(value, dict) else value

    rng = np.random.default_rng(3)
    points = np.zeros((frames, 6, 3))
    for k in range(frames):
        turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        for arm, letter in enumerate(("L", "R")):
            upper = segment_parameters(STATURE_M, MASS_KG, "upper_arm").length_m
            fore = segment_parameters(STATURE_M, MASS_KG, "forearm").length_m
            upper *= _per(u, letter)
            fore *= _per(f, letter)
            side = 1.0 if letter == "L" else -1.0
            shoulder = np.array([0.0, 0.2 * side, 1.4])
            local = [
                np.array([0.0, 0.0, s.shoulder_marker_above_joint_m]),
                np.array([0.0, s.elbow_marker_from_joint_m * side, -upper]),
                np.array([s.wrist_marker_from_joint_m, 0.0, -upper - fore]),
            ]
            for n, offset in enumerate(local):
                points[k, 3 * arm + n] = shoulder + turn @ offset
    return points, np.ones((frames, 6), dtype=bool)


@pytest.mark.parametrize("scale", [0.95, 1.0, 1.08])
def test_a_known_arm_scale_is_recovered(scale: float) -> None:
    points, valid = _capture(scale)
    sizing = arm_scale_from_markers(points, valid, LABELS, STATURE_M, MASS_KG)
    assert sizing.arm_scale == pytest.approx(scale, abs=2e-3)
    for side in ("L", "R"):
        assert sizing.upper_arm_m[side] > sizing.forearm_m[side] > 0.2


def test_marker_distance_alone_overstates_the_arm() -> None:
    points, valid = _capture(1.0)
    none = ArmMarkerSettings(
        shoulder_marker_above_joint_m=0.0,
        elbow_marker_from_joint_m=0.0,
        wrist_marker_from_joint_m=0.0,
    )
    naive = arm_scale_from_markers(points, valid, LABELS, STATURE_M, MASS_KG, none)
    assert naive.arm_scale > 1.05


def test_the_reported_range_brackets_the_estimate() -> None:
    points, valid = _capture(1.02)
    sizing = arm_scale_from_markers(points, valid, LABELS, STATURE_M, MASS_KG)
    low, high = sizing.arm_scale_range
    assert low < sizing.arm_scale < high
    assert high - low > 0.02  # centimetre doubts in the offsets matter


def test_invalid_frames_are_left_out() -> None:
    points, valid = _capture(1.0)
    points[:10] = np.nan
    valid[:10] = False
    sizing = arm_scale_from_markers(points, valid, LABELS, STATURE_M, MASS_KG)
    assert sizing.arm_scale == pytest.approx(1.0, abs=2e-3)
    assert sizing.frames_used == {"L": 30, "R": 30}


def test_each_side_keeps_its_own_marker_window() -> None:
    """The rare trail acromion must not throttle the lead arm estimate."""
    points, valid = _capture(1.0)
    valid[:30, 3] = False  # RShoulderTop survives only in the last 10 frames
    sizing = arm_scale_from_markers(points, valid, LABELS, STATURE_M, MASS_KG)
    assert sizing.frames_used == {"L": 40, "R": 10}
    ref_upper = segment_parameters(STATURE_M, MASS_KG, "upper_arm").length_m
    assert sizing.upper_arm_m["L"] == pytest.approx(ref_upper, abs=2e-3)


def test_upper_arm_and_forearm_scale_separately() -> None:
    """#15296: the markers ask for a separate forearm scale."""
    points, valid = _capture(upper_scale=1.08, fore_scale=0.92)
    sizing = arm_scale_from_markers(points, valid, LABELS, STATURE_M, MASS_KG)
    for side in ("L", "R"):
        assert sizing.upper_arm_scale[side] == pytest.approx(1.08, abs=2e-3)
        assert sizing.forearm_scale[side] == pytest.approx(0.92, abs=2e-3)
    assert sizing.forearm_scale["L"] < sizing.arm_scale < sizing.upper_arm_scale["L"]


def test_the_two_sides_are_not_forced_to_one_length() -> None:
    points, valid = _capture(upper_scale={"L": 1.05, "R": 0.90})
    sizing = arm_scale_from_markers(points, valid, LABELS, STATURE_M, MASS_KG)
    assert sizing.upper_arm_scale["L"] == pytest.approx(1.05, abs=2e-3)
    assert sizing.upper_arm_scale["R"] == pytest.approx(0.90, abs=2e-3)
    assert sizing.upper_arm_scale["L"] - sizing.upper_arm_scale["R"] > 0.14


def test_bad_input_is_refused() -> None:
    points, valid = _capture(1.0)
    with pytest.raises(ValueError, match="RWristTop"):
        arm_scale_from_markers(points[:, :5], valid[:, :5], LABELS[:5], 1.71, 78.0)
    with pytest.raises(ValueError, match="shape"):
        arm_scale_from_markers(points, valid[:, :5], LABELS, 1.71, 78.0)
    with pytest.raises(ValueError, match="frame"):
        arm_scale_from_markers(points, np.zeros_like(valid), LABELS, 1.71, 78.0)
    with pytest.raises(ValueError, match="R"):
        no_trail = valid.copy()
        no_trail[:, 3:6] = False
        arm_scale_from_markers(points, no_trail, LABELS, STATURE_M, MASS_KG)
    with pytest.raises(ValueError, match="offset"):
        ArmMarkerSettings(elbow_marker_from_joint_m=-0.01)
