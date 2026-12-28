"""Contracts for observation-grid sensitivity, independent of a fitted swing."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.golf_trajectory import (
    GolfTrajectory,
    SegmentTrajectory,
)
from src.shared.python.biomechanics.rotation_sampling import compare, study_clock

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _capture(
    hz: int = 240, *, gap: int | None = None, ramp: bool = False
) -> GolfTrajectory:
    t = np.arange(-hz // 4, hz // 4 + 1) / hz
    angle = 4 * (t + 0.25) ** 2 if ramp else 20 * t - 30 * t**3
    r = Rotation.from_euler("Z", angle.reshape(-1, 1)).as_matrix()
    if gap is not None:
        r[gap] = np.nan
    club = SegmentTrajectory("Stick", np.zeros((len(t), 3)), r)
    return GolfTrajectory(t + 7, {"Stick": club}, "Private path", "lab", club="Stick")


def test_exact_half_travel_for_ramp_between_samples() -> None:
    # Analytic integral of 8(t+0.25), from -73 ms to the chosen anchor.
    expected = np.sqrt((250**2 + 177**2) / 2) - 250
    result = study_clock(_capture(ramp=True), 60, 120, 73)
    assert result.native_ms == pytest.approx(expected)
    assert [p.fixed_ms for p in result.phases] == pytest.approx([expected, expected])
    assert result.native_hz == 240


def test_reference_subtracted_once_per_pair_and_grid() -> None:
    a = study_clock(_capture(360), 90, 120, 75)
    b = study_clock(_capture(240, ramp=True), 60, 120, 75)
    fixed = compare(a, b, redetect=False)
    assert fixed.valid == fixed.total == 6
    values = [
        y.fixed_ms - x.fixed_ms
        for x in a.phases
        for y in b.phases
        if y.fixed_ms is not None and x.fixed_ms is not None
    ]
    assert fixed.low == min(values)
    assert fixed.high == max(values)
    assert fixed.low is not None and fixed.low > 0
    assert compare(b, a, redetect=False).high == -min(values)


def test_grid_can_move_peak_without_moving_original_anchor() -> None:
    result = study_clock(_capture(), 60, 120, 75)
    first, second = result.phases
    assert first.shift_ms == 0 and first.fixed_ms == first.redetected_ms
    assert second.shift_ms == pytest.approx(-1000 / 240)
    assert second.fixed_ms != pytest.approx(second.redetected_ms)
    assert compare(result, result, redetect=True).valid == 4


def test_skipped_missing_pose_cannot_be_bridged() -> None:
    result = study_clock(_capture(gap=49), 60, 60, 75)
    assert result.native_ms is None
    assert all(p.fixed_ms is None and p.redetected_ms is None for p in result.phases)
    comparison = compare(result, result, redetect=False)
    assert comparison.valid == 0 and comparison.total == 16
    assert comparison.low is comparison.high is None


def test_count_only_complete_pairs() -> None:
    # At 240 Hz the first intact frame is 18 samples before the anchor.
    result = study_clock(_capture(gap=41), 60, 120, 75)
    assert result.native_ms is not None
    assert result.phases[0].fixed_ms is not None
    assert result.phases[1].fixed_ms is None
    assert compare(result, result, redetect=False).valid == 1


@pytest.mark.parametrize(
    "peak,rate,lead",
    [
        (-1, 120, 50),
        (121, 120, 50),
        (0, 60, 75),
        (True, 120, 50),
        (60, 0, 75),
        (60, True, 75),
        (60, 100, 75),
        (60, 480, 75),
        (60, 120, 0),
        (60, 120, -1),
        (60, 120, True),
        (60, 120, np.nan),
        (60, 120, np.inf),
        (60, 120, "75"),
    ],
)
def test_invalid_request_rejected(peak: object, rate: object, lead: object) -> None:
    capture = _capture()
    with pytest.raises(ValueError):
        study_clock(capture, peak, rate, lead)  # type: ignore[arg-type]


def test_bool_keep_every_rejected() -> None:
    capture = _capture()
    with pytest.raises(ValueError):
        study_clock(capture, 60, None, 75, keep_every=True)


def test_clock_and_orientation_requirements() -> None:
    good = _capture()
    bad = good.times.copy()
    bad[3] += 1.0e-4
    for t in (replace(good, club="absent"), replace(good, times=bad), _capture(gap=60)):
        with pytest.raises(ValueError):
            study_clock(t, 60, 120, 75)
    flat = replace(
        good.segments["Stick"], rotations=np.repeat(np.eye(3)[None], 121, axis=0)
    )
    result = study_clock(replace(good, segments={"Stick": flat}), 60, 120, 75)
    assert result.native_ms is None
    assert compare(result, result, redetect=True).valid == 0


def test_cannot_compare_different_protocols() -> None:
    a = study_clock(_capture(), 60, 120, 75)
    for rate, lead in ((60, 75), (120, 50)):
        with pytest.raises(ValueError):
            compare(a, study_clock(_capture(), 60, rate, lead), redetect=False)
