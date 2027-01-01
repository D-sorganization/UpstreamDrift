"""C2 forearm rotation around the delivered orientation (#17882)."""

import numpy as np
import pytest
from hypothesis import given, strategies as st

from src.shared.python.swing_comparison.face_rotation import apply_face_rotation
from src.shared.python.swing_comparison.operator_phase import SwingPhases

pytestmark = pytest.mark.unit


def grid() -> SwingPhases:
    return SwingPhases(
        np.array([0.0, 0.1, 0.2, 0.42, 0.61, 0.72, 0.8, 0.82, 0.85, 0.95, 1.0]), 2, 6
    )


@given(st.floats(0.1, 3), st.floats(-5, 5), st.floats(-10, 10))
def test_rate_through_impact_and_invariance(
    scale: float, slope: float, offset: float
) -> None:
    g = grid()
    t = g.phase
    baseline = offset + slope * t + t**2
    original = baseline.copy()
    actual = apply_face_rotation(
        g, baseline, face_rotation_scale=scale, hitting_zone=(0.60, 0.90)
    )
    np.testing.assert_array_equal(baseline, original)
    assert not np.shares_memory(actual, baseline)
    anchors = [0, 1, g.top, g.impact, -1]
    np.testing.assert_array_equal(actual[anchors], baseline[anchors])
    # Every interval contained in the zone, including both sides of impact.
    np.testing.assert_allclose(
        np.diff(actual[4:9]), scale * np.diff(baseline[4:9]), atol=1.5e-14, rtol=0
    )
    shifted = apply_face_rotation(
        g, baseline + 8 * np.pi, face_rotation_scale=scale, hitting_zone=(0.60, 0.90)
    )
    np.testing.assert_allclose(shifted - 8 * np.pi, actual, atol=4e-14, rtol=0)


@pytest.mark.parametrize(
    "join,side,plateau",
    [(0.2, 1, False), (0.6, -1, True), (0.85, 1, True), (1.0, -1, False)],
)
def test_join_matches_both_derivatives(join: float, side: int, plateau: bool) -> None:
    near = join + side * np.array([1e-4, 2e-4])
    t = np.sort(np.r_[0.0, 0.2, 0.6, 0.8, 0.85, 1.0, near])
    g = SwingPhases(t, 1, int(np.searchsorted(t, 0.8)))
    result = apply_face_rotation(
        g, t, face_rotation_scale=1.25, hitting_zone=(0.6, 0.85)
    )
    expected = t + 0.25 * (t - 0.8) if plateau else t
    errors = np.abs(result - expected)
    assert errors[np.searchsorted(t, join)] < 1e-15
    small, large = errors[np.searchsorted(t, near)]
    assert large / small == pytest.approx(8, rel=0.006)


def test_default_zone_and_terminal_impact() -> None:
    g = SwingPhases(np.array([0.0, 0.3, 0.6, 0.9, 1.0]), 1, 4)
    angle = 5 * g.phase
    out = apply_face_rotation(g, angle, face_rotation_scale=0.75)
    assert out[-1] == angle[-1]
    assert out[-1] - out[-2] == pytest.approx(0.75 * (angle[-1] - angle[-2]))
    assert angle[2] < out[2] < angle[-1]
    np.testing.assert_array_equal(
        apply_face_rotation(g, angle, face_rotation_scale=1), angle
    )
    flat = np.full_like(angle, 4)
    np.testing.assert_array_equal(
        apply_face_rotation(g, flat, face_rotation_scale=1.25), flat
    )


@pytest.mark.parametrize("scale", [0, -1, True, float("inf"), float("nan")])
def test_invalid_scale(scale: float) -> None:
    g = grid()
    with pytest.raises(ValueError):
        apply_face_rotation(g, g.phase, face_rotation_scale=scale)


@pytest.mark.parametrize(
    "zone", [(0.1, 0.9), (0.5, 0.79), (0.7, 1.0), (0.8, 0.85), (0.6, 0.6)]
)
def test_zone_must_straddle_impact_with_room_for_blending(
    zone: tuple[float, float],
) -> None:
    g = grid()
    with pytest.raises(ValueError):
        apply_face_rotation(g, g.phase, face_rotation_scale=0.75, hitting_zone=zone)


def test_bad_channels_fail_even_for_identity() -> None:
    g = grid()
    for invalid in (g.phase[:-1], g.phase[:, None], g.phase + np.nan):
        with pytest.raises(ValueError):
            apply_face_rotation(g, invalid, face_rotation_scale=1)
