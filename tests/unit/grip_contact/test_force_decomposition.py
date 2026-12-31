"""Net and internal parts of the two hand forces on the club (#11739)."""

from __future__ import annotations

import numpy as np
import pytest
from src.shared.python.grip_contact import decompose_hand_forces

pytestmark = pytest.mark.unit

LEFT = np.array([0.0, 0.0, 0.0])
RIGHT = np.array([0.0, 0.08, 0.0])  # inter-hand line along +y


def test_parts_reconstruct_the_hand_forces() -> None:
    f_l, f_r = np.array([10.0, 3.0, -2.0]), np.array([4.0, -5.0, 7.0])
    d = decompose_hand_forces(f_l, f_r, LEFT, RIGHT)
    np.testing.assert_allclose(d.net_n, f_l + f_r)
    np.testing.assert_allclose(d.net_n / 2 + d.internal_n, f_l)
    np.testing.assert_allclose(d.net_n / 2 - d.internal_n, f_r)


def test_pure_squeeze_has_no_net_force() -> None:
    f_l = np.array([0.0, 50.0, 0.0])  # pushes toward the right hand
    d = decompose_hand_forces(f_l, -f_l, LEFT, RIGHT)
    assert np.linalg.norm(d.net_n) == pytest.approx(0.0, abs=1e-12)
    assert d.internal_axial_n == pytest.approx(50.0)  # compression is positive
    assert np.linalg.norm(d.internal_transverse_n) == pytest.approx(0.0, abs=1e-12)


def test_equal_forces_have_no_internal_part() -> None:
    f = np.array([1.0, 2.0, 3.0])
    d = decompose_hand_forces(f, f, LEFT, RIGHT)
    assert np.linalg.norm(d.internal_n) == pytest.approx(0.0, abs=1e-12)


def test_force_couple_is_transverse_internal() -> None:
    # equal and opposite forces across the grip carry a couple (moment pair)
    f_l = np.array([30.0, 0.0, 0.0])
    d = decompose_hand_forces(f_l, -f_l, LEFT, RIGHT)
    assert d.internal_axial_n == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(d.internal_transverse_n) == pytest.approx(30.0)
    assert d.couple_moment_nm == pytest.approx(30.0 * 0.08)


def test_time_series_shapes_and_peaks() -> None:
    n = 5
    f_l = np.tile([0.0, 10.0, 0.0], (n, 1)) * np.arange(n)[:, None]
    d = decompose_hand_forces(f_l, -f_l, np.zeros((n, 3)), np.tile(RIGHT, (n, 1)))
    assert d.net_n.shape == (n, 3)
    assert isinstance(d.internal_axial_n, np.ndarray)
    assert d.internal_axial_n.shape == (n,)
    assert d.peak_internal_n() == pytest.approx(40.0)
    assert d.peak_net_n() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "bad", [np.zeros(2), np.array([np.nan, 0.0, 0.0]), np.zeros((3, 4))]
)
def test_rejects_malformed_forces(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        decompose_hand_forces(bad, bad, LEFT, RIGHT)


def test_rejects_coincident_hand_points() -> None:
    with pytest.raises(ValueError, match="distinct"):
        decompose_hand_forces(np.ones(3), np.ones(3), LEFT, LEFT)


@pytest.mark.parametrize("swap", [False, True], ids=["original", "exchanged"])
def test_mixed_loads_match_moment_about_the_midpoint(swap: bool) -> None:
    """Exchanging both labels reverses the internal vector but preserves squeeze."""
    p_l = np.array([[1.0, -1.0, 2.0], [-2.0, 2.0, 0.5]])
    p_r = p_l + [[3.0, 4.0, 0.0], [0.0, -2.0, 0.0]]
    common = np.array([[1.0, 2.0, 2.0], [0.0, 3.0, 4.0]])
    # First frame compresses along (3, 4, 0). Second pulls against (0, -2, 0).
    axial = np.array([[3.0, 4.0, 0.0], [0.0, 2.0, 0.0]])
    shear = np.array([[-4.0, 3.0, 2.0], [3.0, 0.0, -4.0]])
    pair = axial + shear
    f_l, f_r = common + pair, common - pair
    if swap:
        p_l, p_r = p_r, p_l
        f_l, f_r = f_r, f_l

    parts = decompose_hand_forces(f_l, f_r, p_l, p_r)
    np.testing.assert_array_equal(parts.net_n, 2 * common)
    np.testing.assert_array_equal(parts.internal_n, -pair if swap else pair)
    np.testing.assert_allclose(parts.internal_axial_n, [5.0, -2.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        parts.internal_transverse_n, -shear if swap else shear, rtol=0, atol=1e-12
    )
    # Net peaks in the second frame at (0, 6, 8), internal in the first at ±(-1, 7, 2).
    assert parts.peak_net_n() == pytest.approx(10.0)
    assert parts.peak_internal_n() == pytest.approx(np.sqrt(54.0))

    # Compute torque directly from both applied forces, independently of the split.
    midpoint = (p_l + p_r) / 2
    moment = np.cross(p_l - midpoint, f_l) + np.cross(p_r - midpoint, f_r)
    np.testing.assert_allclose(
        parts.couple_moment_nm, np.linalg.norm(moment, axis=1), rtol=0, atol=1e-12
    )


def test_rejects_broadcasting_one_point_across_a_series() -> None:
    """A lone (3,) point must not silently broadcast across two samples."""
    forces = np.ones((2, 3))
    with pytest.raises(ValueError, match="share one shape"):
        decompose_hand_forces(forces, -forces, np.zeros_like(forces), RIGHT)


def test_one_coincident_pair_invalidates_the_series() -> None:
    """Every sample needs its own defined inter-hand line."""
    forces = np.ones((2, 3))
    with pytest.raises(ValueError, match="distinct"):
        decompose_hand_forces(forces, -forces, np.zeros_like(forces), [RIGHT, LEFT])
