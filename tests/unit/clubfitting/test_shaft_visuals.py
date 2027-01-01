"""A live grip frame, a straight twin and one source clock for both views."""

import math
from dataclasses import replace

import pytest

from src.shared.python.clubfitting.shaft_visuals import (
    GripPose,
    ShaftFrame,
    freeze_timeline,
    shaft_geometry,
)

pytestmark = pytest.mark.unit
POSE = GripPose((2, 3, 4), (0, 0, -1), (1, 0, 0), (0, 1, 0))
FRAME = ShaftFrame(((0, 0, 0), (0.4, -0.06, 0.02), (1.0, 0.03, 0.05)), 90)


def test_rigid_reference_follows_pose_and_preserves_measured_length() -> None:
    geom = shaft_geometry(FRAME, POSE)
    assert geom.rigid_m[0] == geom.live_m[0] == POSE.grip_m
    assert geom.live_m[-1] == pytest.approx((2.03, 3.05, 3))
    length = math.hypot(0.4, 0.06, 0.02) + math.hypot(0.6, 0.09, 0.03)
    assert geom.rigid_m[-1] == pytest.approx((2, 3, 4 - length))
    assert geom.tick_m[0] == geom.live_m[-1]
    assert geom.tick_m[1][0] == pytest.approx(2.03)
    assert geom.tick_m[1][1] < geom.tick_m[0][1]
    turned = GripPose((0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, -1))
    tilted = shaft_geometry(FRAME, turned)
    assert tilted.rigid_m[-1] == pytest.approx((0, length, 0))
    assert tilted.live_m[-1] == pytest.approx((0.03, 1, -0.05))


def test_split_at_signed_zero_with_channel_specific_tone_and_opacity() -> None:
    ribbons = shaft_geometry(FRAME, POSE).ribbons
    fo = [p for p in ribbons if p.view == "FO"]
    dtl = [p for p in ribbons if p.view == "DTL"]
    assert [p.tone for p in fo] == ["amber", "amber", "teal"]
    assert [p.tone for p in dtl] == ["amber", "amber"]
    assert fo[1].corners_m[2][0] == pytest.approx(2.0)
    assert fo[1].corners_m[2] == fo[2].corners_m[3]
    for patches in (fo, dtl):
        levels = [p.alpha for p in patches]
        assert 0 < levels[0] < levels[-1] < 1
        assert levels == sorted(levels)
    kick = ShaftFrame(((0, 0, 0), (1, 0, -0.05)), -5)
    assert [(p.view, p.tone) for p in shaft_geometry(kick, POSE).ribbons] == [
        ("DTL", "teal")
    ]


def test_straight_shaft_has_no_ribbon() -> None:
    geom = shaft_geometry(ShaftFrame(((0, 0, 0), (1, 0, 0)), 0), POSE)
    assert geom.rigid_m == geom.live_m and not geom.ribbons


@pytest.mark.parametrize(
    "bad",
    [
        ((0, 0, 0),),
        ((0, 0, 1), (1, 0, 0)),
        ((0, 0, 0), (0, 0, 0)),
        ((0, 0, 0), (1, math.nan, 0)),
        ((0, 0, 0), (1, False, 0)),
        ((0, 0, 0), (1, 0)),
    ],
)
def test_reject_unusable_centerline(bad: tuple[tuple[float, ...], ...]) -> None:
    with pytest.raises(ValueError):
        ShaftFrame(bad, 0)


def test_invalid_basis_angles_and_events() -> None:
    for bad in ((0, 1, 0), (0, 0, 0), (2, 0, 0), (math.inf, 0, 0)):
        with pytest.raises(ValueError):
            replace(POSE, lead_axis=bad)
    for angle in (math.nan, math.inf, True, 181):
        with pytest.raises(ValueError):
            replace(FRAME, closure_deg=angle)
    with pytest.raises(ValueError):
        replace(FRAME, event="other")


def test_shared_timeline_repeats_only_the_three_event_frames() -> None:
    frames = tuple(
        replace(FRAME, event=tag)
        for tag in (None, "peak_load", "reversal", "first_contact", None)
    )
    assert freeze_timeline(frames, hold_frames=2) == (0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4)
    assert freeze_timeline(frames, hold_frames=0) == tuple(range(5))
    for bad in (frames[:3], frames[::-1], frames + frames):
        with pytest.raises(ValueError):
            freeze_timeline(bad, hold_frames=2)
    for count in (-1, True):
        with pytest.raises(ValueError):
            freeze_timeline(frames, hold_frames=count)
