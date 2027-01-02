"""Analytic checks of the Cheetham (2014) rate-of-closure measures (#18584)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.conventions import (
    FunctionalSwingPlane,
    SegmentRotation,
)
from src.shared.python.biomechanics.rate_of_closure import (
    rate_of_closure,
    release_time,
)

pytestmark = pytest.mark.unit

LIE = np.radians(56.0)
HTV, SPV = 20.0, 30.0  # rad/s


def _swing(handedness: str, htv: float = HTV, spv: float = SPV):
    """Constant world angular velocity; target +x, z up, impact at t = 0."""
    mirror = 1.0 if handedness == "right" else -1.0
    butt = np.array([0.0, mirror * np.cos(LIE), np.sin(LIE)])  # head to butt
    normal = np.array([0.0, -mirror * np.sin(LIE), np.cos(LIE)])
    omega = mirror * (htv * butt + spv * normal)
    times = np.linspace(-0.02, 0.02, 41)
    rotations = Rotation.from_rotvec(times[:, None] * omega).as_matrix()
    club = SegmentRotation(rotations, -butt)
    plane = FunctionalSwingPlane(mirror * normal, (-0.02, 0.02), 0.0)
    return times, club, plane


@pytest.mark.parametrize("handedness", ["right", "left"])
def test_measures_match_the_figure_8_relation(handedness: str) -> None:
    times, club, plane = _swing(handedness)
    result = rate_of_closure(
        times, club, plane, handedness=handedness, impact_time_s=0.0
    )
    expected_ccv = HTV * np.sin(LIE) + SPV * np.cos(LIE)
    np.testing.assert_allclose(result.handle_twist_rad_s, HTV)
    np.testing.assert_allclose(result.swing_plane_rad_s, SPV)
    np.testing.assert_allclose(result.closing_rad_s, expected_ccv)
    at = result.at_impact
    assert at.closing_rad_s == pytest.approx(expected_ccv)
    assert at.figure_8_closing_rad_s == pytest.approx(expected_ccv)
    assert at.shaft_elevation_rad == pytest.approx(LIE)
    assert at.twist_to_closing_ratio == pytest.approx(HTV / expected_ccv)


def test_twist_release_is_the_last_opening_to_closing_crossing() -> None:
    times = np.linspace(-0.1, 0.02, 121)
    axis = np.array([0.0, 0.0, 1.0])
    # Twist rate 2000 (t + 0.04): negative before -0.04 s, positive after.
    angle = -1000.0 * (times + 0.04) ** 2  # shaft axis points down
    rotations = Rotation.from_rotvec(angle[:, None] * -axis).as_matrix()
    club = SegmentRotation(rotations, -axis)
    plane = FunctionalSwingPlane(np.array([0.0, 1.0, 0.0]), (-0.1, 0.02), 0.0)
    result = rate_of_closure(times, club, plane, handedness="right", impact_time_s=0.0)
    assert result.twist_release_time_s == pytest.approx(-0.04, abs=1e-3)


def test_no_release_and_undefined_ratio_stay_empty() -> None:
    times, club, plane = _swing("right", htv=0.0, spv=0.0)
    result = rate_of_closure(times, club, plane, handedness="right", impact_time_s=0.0)
    assert result.twist_release_time_s is None
    assert result.at_impact.twist_to_closing_ratio is None


def test_release_is_unknown_when_a_gap_hides_the_last_crossing() -> None:
    times = np.arange(7.0)
    twist = np.array([-1.0, 1.0, 1.0, -1.0, np.nan, 1.0, 1.0])

    assert release_time(times, twist, 6.0) is None
    assert release_time(times, np.nan_to_num(twist, nan=-1.0), 6.0) == pytest.approx(
        4.5
    )


@pytest.mark.parametrize(
    ("change", "match"),
    [({"handedness": "both"}, "handedness"), ({"impact_time_s": 1.0}, "impact")],
)
def test_preconditions(change: dict, match: str) -> None:
    times, club, plane = _swing("right")
    options = {"handedness": "right", "impact_time_s": 0.0, **change}
    with pytest.raises(ValueError, match=match):
        rate_of_closure(times, club, plane, **options)
