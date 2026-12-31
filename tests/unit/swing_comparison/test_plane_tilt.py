"""WP-12 synthetic SO(3), C2 and anchor invariants."""

import numpy as np
import pytest
from hypothesis import given, strategies as st
from scipy.spatial.transform import Rotation

from src.shared.python.swing_comparison.plane_tilt import apply_plane_tilt
from src.shared.python.swing_comparison.operator_phase import SwingPhases

pytestmark = pytest.mark.unit


def grid() -> SwingPhases:
    return SwingPhases(np.array([0, 0.12, 0.38, 0.5, 0.81, 1]), top=2, impact=4)


def test_right_hand_rule_through_impact_and_exact_identity() -> None:
    phases = grid()
    p = np.tile([4.0, 3.0, 2.0], (6, 1))
    p[4, 0] -= 1
    r = np.tile(np.eye(3), (6, 1, 1))
    tilted, frames = apply_plane_tilt(phases, p, r, plane_tilt_deg=90)
    np.testing.assert_allclose(tilted[2], [3, 3, 3], atol=1e-14)
    np.testing.assert_allclose(frames[2] @ [1, 0, 0], [0, 0, 1], atol=1e-14)
    for actual, base in zip(
        apply_plane_tilt(phases, p, r, plane_tilt_deg=0), (p, r), strict=True
    ):
        np.testing.assert_array_equal(actual, base)
        assert not np.shares_memory(actual, base)


@given(st.floats(-15, 15), st.floats(-4, 4), st.floats(-4, 4))
def test_arbitrary_axis_isometry_and_inverse(angle: float, x: float, y: float) -> None:
    phases = grid()
    axis = np.array([x, y, 1.0])
    p = np.arange(18.0).reshape(6, 3) ** 2 / 50
    r = Rotation.from_euler("x", phases.phase[:, None]).as_matrix()
    q, s = apply_plane_tilt(phases, p, r, plane_tilt_deg=angle, target_line=axis)
    np.testing.assert_array_equal(q[[0, 4, 5]], p[[0, 4, 5]])
    np.testing.assert_array_equal(s[[0, 4, 5]], r[[0, 4, 5]])
    np.testing.assert_allclose(np.linalg.det(s), 1, atol=1e-14, rtol=0)
    np.testing.assert_allclose((q - p[4]) @ axis, (p - p[4]) @ axis, atol=2e-14, rtol=0)
    np.testing.assert_allclose(
        np.linalg.norm(q - p[4], axis=1),
        np.linalg.norm(p - p[4], axis=1),
        atol=1e-14,
        rtol=0,
    )
    np.testing.assert_allclose(
        s[2],
        Rotation.from_rotvec(
            np.deg2rad(angle) * axis / np.linalg.norm(axis)
        ).as_matrix()
        @ r[2],
        atol=1e-14,
    )
    back, frames = apply_plane_tilt(
        phases, q, s, plane_tilt_deg=-angle, target_line=axis
    )
    np.testing.assert_allclose(back, p, atol=1e-14, rtol=0)
    np.testing.assert_allclose(frames, r, atol=1e-14, rtol=0)


@pytest.mark.parametrize("anchor,side", [(0.0, 1), (0.4, -1), (0.4, 1), (0.9, -1)])
def test_correction_starts_at_cubic_order(anchor: float, side: int) -> None:
    near = anchor + side * np.array([0.001, 0.002])
    t = np.sort(np.r_[0.0, near, 0.4, 0.9, 1.0])
    phases = SwingPhases(t, int(np.searchsorted(t, 0.4)), 4)
    p = np.tile([1.0, 0, 0], (6, 1))
    p[4] = 0
    r = np.tile(np.eye(3), (6, 1, 1))
    q, s = apply_plane_tilt(phases, p, r, plane_tilt_deg=6)
    for a in (q - p, s - r):
        diff = a[np.searchsorted(t, near)] - a[np.searchsorted(t, anchor)]
        assert np.linalg.norm(diff[1]) / np.linalg.norm(diff[0]) == pytest.approx(
            8, rel=0.005
        )


@pytest.mark.parametrize(
    "bad",
    [
        [0, 0.5, 0.5, 1],
        [0, 0.1, float("nan"), 1],
        [0.1, 0.2, 0.3, 1],
        [0, 0.1, 0.4, 0.9],
    ],
)
def test_bad_phase(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        SwingPhases(np.array(bad), 1, 2)


def test_invalid_poses_and_axis_fail_even_at_neutral() -> None:
    phases = grid()
    p = np.zeros((6, 3))
    r = np.tile(np.eye(3), (6, 1, 1))
    for xyz, rot, axis in [
        (p, -r, np.ones(3)),
        (p, r, np.zeros(3)),
        (p[:-1], r, np.ones(3)),
        (p, r * 2, np.ones(3)),
        (p + np.inf, r, np.ones(3)),
    ]:
        with pytest.raises(ValueError):
            apply_plane_tilt(phases, xyz, rot, plane_tilt_deg=0, target_line=axis)
    with pytest.raises(ValueError):
        SwingPhases(phases.phase, 4, 2)


def test_close_early_knots_keep_their_distinct_phases() -> None:
    phases = SwingPhases(np.array([0.0, 1e-20, 1.5e-20, 2e-20, 1.0]), 1, 3)
    np.testing.assert_allclose(phases.window(), [0, 1, 0.5, 0, 0], atol=1e-14, rtol=0)
