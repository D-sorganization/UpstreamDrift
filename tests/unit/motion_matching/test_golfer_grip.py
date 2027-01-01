"""Synthetic point and video reconstructions in the same golfer frames."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles.wrist_release import wrist_release
from src.shared.python.motion_matching.golfer_grip import Swing, fit_golfer_grip
from src.shared.python.motion_matching.grip_fit import wrist_rotation

pytestmark = pytest.mark.unit
BASE = Rotation.from_euler("x", -90, degrees=True).as_matrix()
LIMITS = np.array([[-90, 90], [-40, 25], [-70, 70]])
OFFSET = np.array([0.02, -0.04, 0.01])


def swing(source, bias=85.0):
    t = np.linspace(0, 1, 11, dtype=np.float64)
    club = Rotation.from_euler("z", t[:, None]).as_matrix()
    origin = np.column_stack((t, t**2, -t))
    angles = np.column_stack((30 * t, 10 * t, bias + 20 * t))
    relative = wrist_rotation(np.deg2rad(angles), BASE)
    return Swing(
        source,
        t,
        ("address",) * 3 + ("down",) * 8,
        club,
        origin,
        club @ relative.transpose(0, 2, 1),
        origin + club @ OFFSET,
    )


@pytest.mark.parametrize("side", ["L", "R"])
def test_flat_isb_neutral(side):
    s = swing("point")
    r = s.club
    out = wrist_release(s.time_s, r, r, r, side, receipt_path="synthetic")
    np.testing.assert_allclose(
        [out.flexion_rad, out.ulnar_deviation_rad], 0, atol=1e-12
    )


def fit(*swings):
    return fit_golfer_grip(swings, BASE, LIMITS, point_budget_m=0.004)


def test_shared_transform_and_lead_parent_round_trip():
    swings = (swing("point"), swing("video", 80))
    result = fit(*swings)
    np.testing.assert_allclose(result.offset_m, OFFSET, atol=1e-10)
    for s, report in zip(swings, result.reports, strict=True):
        assert np.max(report.raw_deg[:, 2]) > 90
        assert np.all(report.envelope <= 1)
        assert report.phase_distance_m["down"][0] == pytest.approx(
            np.linalg.norm(OFFSET)
        )
        assert report.shaft_deg.shape == s.time_s.shape
        assert "measured" not in report.labels
        hand = s.forearm @ wrist_rotation(np.deg2rad(report.angles_deg), BASE)
        club, origin = result.club_from_lead(hand, s.wrist_m)
        np.testing.assert_allclose(origin, s.origin_m, atol=1e-9)
        np.testing.assert_allclose(club, s.club, atol=1e-9)


def test_rejects_bad_geometry_and_time_before_fitting():
    s = swing("video")
    s.wrist_m[4, 0] += 0.02
    with pytest.raises(ValueError, match="budget"):
        fit(swing("point"), s)
    s.time_s[1] = 0
    with pytest.raises(ValueError, match="time"):
        fit(swing("point"), s)


def test_no_clipping_or_per_swing_recalibration():
    with pytest.raises(ValueError, match="feasible"):
        fit(swing("point", 0), swing("video", 180))


def test_pivot_requires_independent_improvement_and_hard_bound():
    from src.shared.python.motion_matching.golfer_grip import select_trail_pivot

    grip = fit_golfer_grip(
        (swing("point"), swing("video", 80)),
        BASE,
        LIMITS,
        point_budget_m=0.004,
        hand="trail",
    )
    hold = swing("video", 82)
    pivot = 3 * hold.time_s
    rigid = hold.club @ grip.hand_in_club
    marked = (
        hold.club
        @ Rotation.from_euler("y", pivot[:, None], degrees=True).as_matrix()
        @ grip.hand_in_club
    )

    def select(reference, candidate):
        return select_trail_pivot(grip, [(hold, reference, candidate)], bound_deg=4)

    assert select(marked, pivot)
    assert not select(rigid, pivot)
    assert not select(marked, pivot * 2)

    # A shaft pivot moves an off-axis wrist even when orientation improves.
    hold.wrist_m[:] += hold.club @ np.array([0.0, 0.0, 0.0035])
    assert not select(marked, pivot)
    assert not select_trail_pivot(grip, [], bound_deg=4)


def test_weak_face_prior_can_yield_to_wrist_points():
    s = swing("video")
    reference = s.club.copy()
    s.club[:] = s.club @ Rotation.from_euler("y", 24, degrees=True).as_matrix()
    result = fit(swing("point"), s)
    first, second = result.reports
    assert first.face_correction_deg - second.face_correction_deg == pytest.approx(
        24, abs=1
    )
    assert second.max_error_m < 0.001
    np.testing.assert_allclose(s.club[:, :, 1], reference[:, :, 1])
