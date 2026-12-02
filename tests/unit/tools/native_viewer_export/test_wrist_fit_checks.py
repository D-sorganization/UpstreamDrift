"""Each wrist check fails on a deliberately broken wrist (panel th_c1d77e90703a)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.tools.native_viewer_export import wrist_fit

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

LIMITS = wrist_fit.WristFitLimits(
    end_to_cuff_m=2e-3, tilt_deg=10.0, length_tolerance=0.02, joint_gap_m=2e-3
)
ELBOW, WRIST = np.zeros(3), np.array([0.0, 0.0, 0.29])


def _ring(z: float, n: int = 24, radius: float = 0.025) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([radius * np.cos(t), radius * np.sin(t), np.full(n, z)], axis=1)


def _forearm(stretch: float = 1.0) -> np.ndarray:
    """A loft forearm along +z: elbow ring, end ring 1.5 mm below its cap apex."""
    end = WRIST[2] * stretch
    apex = np.array([[0.0, 0.0, end]])
    return np.concatenate([_ring(0.0), _ring(end - 1.5e-3), apex])


def _hand() -> wrist_fit.HandRest:
    """A hand whose cuff rim sits on the forearm's end ring at rest."""
    rim = _ring(WRIST[2] - 1.5e-3, radius=0.024)
    fingers = np.array([[0.01, 0.0, 0.40], [0.0, 0.02, 0.38], [-0.01, 0.0, 0.42]])
    vertices = np.concatenate([rim, fingers])
    return wrist_fit.HandRest(
        vertices,
        wrist_m=WRIST.copy(),
        along=np.array([0.0, 0.0, -1.0]),
        rim=np.arange(len(rim)),
    )


def _turn(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(a), -math.sin(a)],
            [0.0, math.sin(a), math.cos(a)],
        ]
    )


def _fit(
    shift: np.ndarray | None = None,
    tilt: float = 0.0,
    stretch: float = 1.0,
    wrist: np.ndarray | None = None,
) -> wrist_fit.WristFit:
    rest = _hand()
    pivot = rest.vertices[rest.rim].mean(axis=0)
    drawn = (rest.vertices - pivot) @ _turn(tilt).T + pivot
    drawn = drawn + (np.zeros(3) if shift is None else shift)
    return wrist_fit.fit_wrist(
        rest, drawn, _forearm(stretch), ELBOW, WRIST if wrist is None else wrist
    )


def test_a_connected_wrist_passes_every_check() -> None:
    assert _fit().failures(LIMITS) == []


@pytest.mark.parametrize(
    ("broken", "check"),
    [
        ({"shift": np.array([0.03, 0.0, 0.0])}, "end_to_cuff"),
        ({"tilt": 30.0}, "tilt"),
        ({"stretch": 1.05}, "forearm_length"),
        ({"wrist": WRIST + np.array([0.0, 0.0477, 0.0])}, "joint_gap"),
    ],
)
def test_each_check_fails_on_its_broken_wrist(broken: dict, check: str) -> None:
    assert check in _fit(**broken).failures(LIMITS)


def test_a_non_finite_measurement_fails_every_check() -> None:
    fit = wrist_fit.WristFit(math.nan, 0.0, 1.0, 0.0)
    assert fit.failures(LIMITS) == [
        "end_to_cuff",
        "tilt",
        "forearm_length",
        "joint_gap",
    ]


def test_cases_fail_closed_when_short_or_unmeasured() -> None:
    good = _fit()
    cases = {("hands", "impact", "lead"): good, ("hands", "impact", "trail"): None}
    failures = wrist_fit.failed_cases(cases, 40, LIMITS)
    assert "expected 40 cases, measured 2" in failures
    assert "hands/impact/trail: not measured" in failures


def test_limits_must_be_positive_and_finite() -> None:
    with pytest.raises(ValueError, match="joint_gap_m"):
        wrist_fit.WristFitLimits(1e-3, 1.0, 0.02, math.inf)
