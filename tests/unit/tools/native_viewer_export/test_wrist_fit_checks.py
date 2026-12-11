"""Each wrist check fails on a deliberately broken wrist (panel th_c1d77e90703a)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.tools.native_viewer_export import wrist_fit

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

LIMITS = wrist_fit.WristFitLimits(2e-3, 10.0, 0.02, 2e-3)
ELBOW, WRIST = np.zeros(3), np.array([0.0, 0.0, 0.29])


def _ring(z: float, radius: float = 0.025) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    return np.stack([radius * np.cos(t), radius * np.sin(t), np.full(24, z)], axis=1)


def _fit(
    shift=(0.0, 0.0, 0.0), tilt=0.0, stretch=1.0, wrist=WRIST
) -> wrist_fit.WristFit:
    """A loft forearm along +z (end ring 1.5 mm below its apex) and a hand whose
    cuff rim sits on that ring at rest, broken as asked."""
    end = WRIST[2] * stretch
    forearm = np.concatenate([_ring(0.0), _ring(end - 1.5e-3), [[0.0, 0.0, end]]])
    rim = _ring(WRIST[2] - 1.5e-3, radius=0.024)
    rest = np.concatenate([rim, [[0.01, 0.0, 0.40], [0.0, 0.02, 0.38]]])
    hand = wrist_fit.HandRest(rest, WRIST, np.array([0.0, 0.0, -1.0]), rim)
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    turn = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    pivot = rim.mean(axis=0)
    drawn = (rest - pivot) @ turn.T + pivot + np.asarray(shift)
    return wrist_fit.fit_wrist(hand, drawn, forearm, ELBOW, np.asarray(wrist))


def test_a_connected_wrist_passes_every_check() -> None:
    assert _fit().failures(LIMITS) == []


@pytest.mark.parametrize(
    ("broken", "check"),
    [
        ({"shift": (0.03, 0.0, 0.0)}, "end_to_cuff"),
        ({"tilt": 30.0}, "tilt"),
        ({"stretch": 1.05}, "forearm_length"),
        ({"wrist": WRIST + (0.0, 0.0477, 0.0)}, "joint_gap"),
    ],
)
def test_each_check_fails_on_its_broken_wrist(broken: dict, check: str) -> None:
    assert check in _fit(**broken).failures(LIMITS)


def test_a_non_finite_measurement_fails_every_check() -> None:
    fit = wrist_fit.WristFit(math.nan, 0.0, 1.0, 0.0)
    names = ["end_to_cuff", "tilt", "forearm_length", "joint_gap"]
    assert fit.failures(LIMITS) == names


def test_cases_fail_closed_when_short_or_unmeasured() -> None:
    cases = {("hands", "impact", "lead"): _fit(), ("hands", "impact", "trail"): None}
    failures = wrist_fit.failed_cases(cases, 40, LIMITS)
    assert "expected 40 cases, measured 2" in failures
    assert "hands/impact/trail: not measured" in failures


def test_limits_must_be_positive_and_finite() -> None:
    with pytest.raises(ValueError, match="joint_gap_m"):
        wrist_fit.WristFitLimits(1e-3, 1.0, 0.02, math.inf)


#: The skinned body's forearm ends on a ring rigid with the hand, 10 mm up the
#: arm from the wrist joint: the seam where the sleeved hand passes under it.
SEAM_Z = WRIST[2] - 0.01


def _skinned_fit(shift=(0.0, 0.0, 0.0), tilt=0.0) -> wrist_fit.WristFit:
    """A sleeved hand whose seam section and the skin's end ring coincide at
    rest, the ring then broken as asked; the hand is turned 40 degrees."""
    seam = _ring(SEAM_Z, radius=0.024)
    rest = np.concatenate([seam, [[0.01, 0.0, 0.40], [0.0, 0.02, 0.38]]])
    hand = wrist_fit.HandRest(rest, WRIST, np.array([0.0, 0.0, -1.0]), seam)
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    ring = (
        (seam - seam.mean(axis=0))
        @ np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]).T
        + seam.mean(axis=0)
        + np.asarray(shift)
    )
    c, s = math.cos(math.radians(40.0)), math.sin(math.radians(40.0))
    bend = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    pose = lambda p: (p - WRIST) @ bend.T + WRIST  # noqa: E731
    return wrist_fit.fit_skinned_wrist(hand, pose(rest), pose(ring), ELBOW, WRIST)


def test_a_skinned_wrist_meets_its_hand_flush_at_a_bend() -> None:
    fit = _skinned_fit()
    assert fit.failures(LIMITS) == []
    assert fit.end_to_cuff_m < 1e-9 and fit.tilt_deg < 1e-6
    assert fit.forearm_length_ratio == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("broken", "check"),
    [({"shift": (0.003, 0.0, 0.0)}, "end_to_cuff"), ({"tilt": 12.0}, "tilt")],
)
def test_each_skinned_check_fails_on_its_broken_wrist(broken: dict, check: str) -> None:
    assert check in _skinned_fit(**broken).failures(LIMITS)


def test_a_section_centre_ignores_how_densely_its_rim_is_sampled() -> None:
    """The cuff's centre is its area centroid: crowding vertices on one arc
    pulls their mean 3 mm off, not the centre."""
    arc = np.linspace(-0.6, 0.6, 120)
    crowd = np.stack([0.025 * np.cos(arc), 0.025 * np.sin(arc), np.zeros(120)], 1)
    points = np.concatenate([_ring(0.0), crowd])
    assert np.linalg.norm(points.mean(axis=0)) > 3e-3
    centre = wrist_fit.section_centre(points, np.array([0.0, 0.0, 1.0]))
    assert np.linalg.norm(centre) < 2e-4
    with pytest.raises(ValueError, match="three"):
        wrist_fit.section_centre(points[:2], np.array([0.0, 0.0, 1.0]))
