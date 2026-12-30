"""Physical contracts for the grip and head rotation view."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.club_rotation import club_rotation

pytestmark = pytest.mark.unit


def _triad(clock, velocity, origin):
    """Three noncollinear markers with an exactly centered origin."""
    rest = np.array([[0.01, 0, 0], [0, 0.02, 0], [-0.01, -0.02, 0]])
    rot = Rotation.from_rotvec(clock[:, None] * velocity).as_matrix()
    return rest @ rot.transpose(0, 2, 1) + np.asarray(origin)


def _trial():
    """A translating club with independently rotating clusters."""
    t = np.array([2.0, 2.004, 2.009, 2.015, 2.019, 2.023, 2.028])
    shift = np.column_stack((t**2, 2 * t, t))[:, None]
    grip = _triad(t, [0, 0, -7], [0, 0, 0]) + shift
    head = _triad(t, [3, 4, 12], [0, 0, 1]) + shift
    return t, grip, head


def test_components_use_native_times_signed_parallel_and_perpendicular_magnitude():
    """The signed projection may be negative even at a positive total speed."""
    t, g, h = _trial()
    result = club_rotation(t, g, h)
    np.testing.assert_array_equal(result.times, t)
    assert result.reference == 0
    for side, expected in [(result.grip, [7, -7, 0]), (result.head, [13, 12, 5])]:
        assert np.isnan(side[[0, -1]]).all()
        np.testing.assert_allclose(side[1:-1], np.tile(expected, (5, 1)), atol=1e-9)
        assert not side.flags.writeable
    assert not result.times.flags.writeable
    t[3] = 0
    assert result.times[3] == 2.015


def test_reexpressing_in_a_fixed_lab_frame_cannot_change_the_answer():
    """A rigid world rotation and translation leave all projections unchanged."""
    t, g, h = _trial()
    fixed = Rotation.from_rotvec([1, -2, 0.2]).as_matrix()
    changed = club_rotation(t, g @ fixed + 1.2, h @ fixed + 1.2)
    original = club_rotation(t, g, h)
    np.testing.assert_allclose(original.head, changed.head, atol=1e-9)
    np.testing.assert_allclose(original.grip, changed.grip, atol=1e-9)


def test_uses_the_moving_line_even_when_a_segment_does_not_turn():
    """A rotating span can change the axial component without changing speed."""
    t, g, h = _trial()
    phase = np.linspace(0, np.pi, len(t))
    line = np.column_stack((np.sin(phase), np.zeros_like(t), np.cos(phase)))
    h = (
        h
        - h.mean(axis=1, keepdims=True)
        + g.mean(axis=1, keepdims=True)
        + line[:, None]
    )
    rates = club_rotation(t, g, h)
    np.testing.assert_allclose(rates.grip[1:-1, 1], -7 * np.cos(phase[1:-1]), atol=1e-9)
    np.testing.assert_allclose(rates.grip[1:-1, 2], 7 * np.sin(phase[1:-1]), atol=1e-9)


@pytest.mark.parametrize("bad", ["missing", "partial", "collapsed", "line"])
def test_no_one_sided_estimates_around_missing_or_degenerate_triangles(bad):
    """Keep the other triangle's estimate when the current axis still exists."""
    t, g, h = _trial()
    if bad == "missing":
        h[3] = np.nan
    elif bad == "partial":
        h[3, 2, 0] = np.nan
    elif bad == "collapsed":
        h[3] = 1
    else:
        h[3] = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
    measured = club_rotation(t, g, h)
    assert np.isnan(measured.head[2:5]).all()
    assert np.isnan(measured.grip[3]).all()
    assert np.isfinite(measured.grip[[2, 4]]).all()
    assert np.isfinite(measured.head[[1, 5]]).all()


def test_cannot_project_on_coincident_centroids():
    """No arbitrary world axis substitutes for a missing direction."""
    t, g, h = _trial()
    h[3] -= [0, 0, 1]
    result = club_rotation(t, g, h)
    assert np.isnan(result.head[3]).all()
    assert np.isnan(result.grip[3]).all()


def test_gaps_in_clock_mask_adjacent_samples():
    """Long elapsed intervals must not masquerade as a short, measured turn."""
    t, g, h = _trial()
    t[3:] += 2
    result = club_rotation(t, g, h)
    assert np.isnan(result.head[2:4]).all()
    assert np.isfinite(result.head[[1, 4]]).all()


def test_half_turn_is_ambiguous_and_masks_both_adjacent_rates():
    """An exact half rotation cannot establish signed angular velocity."""
    t, g, h = _trial()
    h = _triad(t, [0, 0, 0], [0, 0, 1])
    h[3:, :, :2] *= -1
    result = club_rotation(t, g, h)
    assert np.isnan(result.head[2:4]).all()
    np.testing.assert_allclose(result.head[[1, 4, 5]], 0, atol=1e-10)


def test_reference_is_the_first_complete_observation():
    """Opening gaps cannot shift the sample clock or force a fabricated pose."""
    t, g, h = _trial()
    g[0] = np.nan
    h[1] = np.nan
    result = club_rotation(t, g, h)
    assert result.reference == 2
    assert np.isfinite(result.head[3:6]).all()
    assert np.isnan(result.head[:3]).all()


@pytest.mark.parametrize(
    "bad",
    [
        "short",
        "flat",
        "reversed",
        "nan",
        "inf",
        "complex",
        "rows",
        "labels",
        "empty",
        "missing",
        "unpaired",
    ],
)
def test_invalid_input_is_rejected_before_display(bad):
    """All supported trials have at least one simultaneous rate comparison."""
    t, g, h = _trial()
    if bad == "short":
        t, g, h = t[:2], g[:2], h[:2]
    elif bad == "flat":
        t[2] = t[1]
    elif bad == "reversed":
        t = t[::-1]
    elif bad == "nan":
        t[3] = np.nan
    elif bad == "inf":
        g[0, 1, 0] = np.inf
    elif bad == "complex":
        g = g.astype(complex)
    elif bad == "rows":
        h = h[:-1]
    elif bad == "labels":
        h = h[:, :2]
    elif bad == "empty":
        g[:] = 0
    elif bad == "missing":
        h[:] = np.nan
    else:
        h[::2] = np.nan
    with pytest.raises(ValueError):
        club_rotation(t, g, h)
