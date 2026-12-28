"""Analytic and timing checks for direction-aware angular speed comparison."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.golf_trajectory import (
    GolfTrajectory,
    SegmentTrajectory,
)
from src.shared.python.biomechanics.rotation_directions import direction_samples

pytestmark = pytest.mark.unit


def trial(axis="x", speed=300, *, time=None, gap=None, mounting=False):
    clock = np.arange(7) / 100 if time is None else np.asarray(time)
    segments = {}
    for name, direction, rate in (("waist", "z", 300), ("trunk", axis, speed)):
        poses = Rotation.from_euler(direction, clock * rate, degrees=True).as_matrix()
        if mounting:
            lab = Rotation.from_euler("x", 0.78).as_matrix()
            local = Rotation.from_euler(
                "y", 0.5 if name == "waist" else 1.2
            ).as_matrix()
            poses = lab @ poses @ local
        if name == "trunk" and gap is not None:
            poses[gap] = np.nan
        segments[name] = SegmentTrajectory(name, np.zeros((len(clock), 3)), poses)
    return GolfTrajectory(clock, segments, "Test", "Laboratory")


def samples(swing, *, anchor=3, **kwargs):
    return direction_samples(
        swing, ("waist", "trunk"), anchor, max_step_ms=12, **kwargs
    )


@pytest.mark.parametrize(
    "axis,rate,angle,relative",
    [
        ("z", 300, 0, 0),
        ("z", 600, 0, 300),
        ("x", 300, 90, 300 * np.sqrt(2)),
        ("z", -300, 180, 600),
    ],
)
def test_vector_difference_is_not_a_speed_gap(axis, rate, angle, relative):
    row = samples(trial(axis, rate))[3]
    assert row.first_dps == pytest.approx(300)
    assert row.second_dps == pytest.approx(abs(rate))
    assert row.angle_deg == pytest.approx(angle)
    assert row.relative_dps == pytest.approx(relative)
    assert row.speed_gap_dps == pytest.approx(abs(abs(rate) - 300))


def test_stationary_axis_and_low_speed_floor_leave_speed_observable():
    row = samples(trial(speed=0))[3]
    assert row.relative_dps == pytest.approx(300)
    assert row.angle_deg is None
    slow = samples(trial(speed=10), floor_dps=15)[3]
    assert slow.angle_deg is None
    assert slow.second_dps == pytest.approx(10)


def test_missing_neighbors_and_unresolved_half_turns_break_common_support():
    rows = samples(trial(gap=3))
    assert [r.index for r in rows if r.angle_deg is not None] == [1, 5]
    assert rows[2].relative_dps is None
    assert rows[4].second_dps is None
    assert all(r.angle_deg is None for r in samples(trial(speed=18000)))


def test_preserves_native_clock_and_skips_large_time_steps():
    swing = trial(time=[2, 2.01, 2.019, 2.027, 2.08, 2.09, 2.1])
    rows = samples(swing)
    assert [r.time_ms for r in rows] == pytest.approx([-27, -17, -8, 0, 53, 63, 73])
    assert [r.index for r in rows if r.relative_dps is not None] == [1, 2, 5]
    assert rows[2].relative_dps == pytest.approx(300 * np.sqrt(2))


def test_independent_constant_local_frames_and_common_lab_change_cancel():
    a = samples(trial())[2]
    b = samples(trial(mounting=True))[2]
    assert b.relative_dps == pytest.approx(a.relative_dps)
    assert b.angle_deg == pytest.approx(a.angle_deg)


@pytest.mark.parametrize(
    "key,value",
    [
        ("anchor", True),
        ("anchor", -1),
        ("anchor", 9),
        ("anchor", 1.2),
        ("max_step_ms", 0),
        ("max_step_ms", True),
        ("floor_dps", False),
        ("max_step_ms", np.inf),
        ("floor_dps", np.nan),
        ("floor_dps", -1),
        ("pair", ("waist", "waist")),
        ("pair", ("missing", "trunk")),
        ("pair", ("waist",)),
    ],
)
def test_refuses_invalid_pair_or_clock(key, value):
    options = {"pair": ("waist", "trunk"), "anchor": 0, "max_step_ms": 15}
    options[key] = value
    with pytest.raises(ValueError):
        direction_samples(trial(), **options)
