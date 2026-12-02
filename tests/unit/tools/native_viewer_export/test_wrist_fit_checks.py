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
    hand = wrist_fit.HandRest(rest, WRIST, np.array([0.0, 0.0, -1.0]), np.arange(24))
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
