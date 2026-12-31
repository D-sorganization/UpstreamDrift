"""Tests for passive squaring torque + plane classification (Phase 2, epic #5422)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.biomechanics.shallowing.hand_path_plane import Plane3D
from src.shared.python.biomechanics.shallowing.passive_squaring import (
    ShallowingMetrics,
    classify_swing_plane,
    compute_club_com_offset,
    compute_passive_squaring_torque,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def horizontal_plane() -> Plane3D:
    return Plane3D(
        normal=np.array([0.0, 0.0, 1.0]),
        point_on_plane=np.array([0.0, 0.0, 0.0]),
        residuals=0.0,
    )


def test_zero_offset_on_plane(horizontal_plane: Plane3D) -> None:
    com = np.array([1.0, 1.0, 0.0])  # on plane
    assert compute_club_com_offset(com, horizontal_plane) == pytest.approx(0.0)


def test_positive_offset_above_plane(horizontal_plane: Plane3D) -> None:
    com = np.array([0.0, 0.0, 0.5])
    assert compute_club_com_offset(com, horizontal_plane) == pytest.approx(0.5)


def test_negative_offset_below_plane(horizontal_plane: Plane3D) -> None:
    com = np.array([0.0, 0.0, -0.3])
    assert compute_club_com_offset(com, horizontal_plane) == pytest.approx(-0.3)


@pytest.mark.parametrize("sign", [-1, 1])
def test_wrist_moment_matches_cross_product(
    sign: int, horizontal_plane: Plane3D
) -> None:
    # Wrist at the origin. The outward radial force is 0.3 * 30² * 0.6 = 162 N.
    position = np.array([0.6, 0.0, sign * 0.1])
    arm = compute_club_com_offset(position, horizontal_plane)
    moment = np.cross(position, [162.0, 0.0, 0.0])
    torque = compute_passive_squaring_torque(arm, -30.0, 0.3, in_plane_radius_m=0.6)
    assert torque == pytest.approx(sign * 16.2)
    assert torque == pytest.approx(moment[1])
    metrics = ShallowingMetrics(arm, torque, max(arm, 0.0), max(-arm, 0.0))
    assert classify_swing_plane(metrics) == ("steep" if sign > 0 else "shallow")


def test_scaling_both_lengths_quadruples_moment() -> None:
    original = compute_passive_squaring_torque(0.1, 30.0, 0.3, in_plane_radius_m=0.4)
    scaled = compute_passive_squaring_torque(0.2, 30.0, 0.3, in_plane_radius_m=0.8)
    assert scaled == pytest.approx(4 * original)


@pytest.mark.parametrize(
    "arm, speed, radius", [(0, 30, 0.6), (0.1, 0, 0.6), (0.1, 30, 0)]
)
def test_zero_moment(arm: float, speed: float, radius: float) -> None:
    assert (
        compute_passive_squaring_torque(arm, speed, 0.3, in_plane_radius_m=radius) == 0
    )


@pytest.mark.parametrize(
    "arm, speed, mass, radius",
    [
        (0.1, 30, 0, 0.6),
        (0.1, 30, -0.3, 0.6),
        (0.1, 30, 0.3, -0.6),
        (np.nan, 30, 0.3, 0.6),
        (0.1, np.inf, 0.3, 0.6),
        (0.1, 30, np.nan, 0.6),
        (0.1, 30, 0.3, np.inf),
        (0.1, 1e250, 0.3, 0.6),
    ],
)
def test_invalid_moment_raises(
    arm: float, speed: float, mass: float, radius: float
) -> None:
    with pytest.raises(ValueError):
        compute_passive_squaring_torque(arm, speed, mass, in_plane_radius_m=radius)


def test_classify_steep() -> None:
    m = ShallowingMetrics(
        com_offset=0.05,
        passive_torque=10.0,
        steepness_index=0.15,
        shallowing_index=0.02,
    )
    assert classify_swing_plane(m) == "steep"


def test_classify_shallow() -> None:
    m = ShallowingMetrics(
        com_offset=-0.05,
        passive_torque=-10.0,
        steepness_index=0.02,
        shallowing_index=0.15,
    )
    assert classify_swing_plane(m) == "shallow"


def test_classify_on_plane() -> None:
    m = ShallowingMetrics(
        com_offset=0.0,
        passive_torque=0.0,
        steepness_index=0.05,
        shallowing_index=0.05,
    )
    assert classify_swing_plane(m) == "on_plane"


def test_classify_near_threshold() -> None:
    # |0.05 - 0.04| = 0.01 < 0.02 -> on_plane
    m = ShallowingMetrics(
        com_offset=0.005,
        passive_torque=1.0,
        steepness_index=0.05,
        shallowing_index=0.04,
    )
    assert classify_swing_plane(m) == "on_plane"


def test_metrics_all_finite() -> None:
    m = ShallowingMetrics(
        com_offset=0.05,
        passive_torque=10.0,
        steepness_index=0.1,
        shallowing_index=0.02,
    )
    for field_name in [
        "com_offset",
        "passive_torque",
        "steepness_index",
        "shallowing_index",
    ]:
        assert np.isfinite(getattr(m, field_name))


def test_com_offset_dbc_wrong_shape(horizontal_plane: Plane3D) -> None:
    with pytest.raises((ValueError, TypeError)):
        compute_club_com_offset(np.array([0.0, 0.0]), horizontal_plane)


def test_com_offset_normal_assumed_unit_length(horizontal_plane: Plane3D) -> None:
    # Plane with non-unit normal: function should still compute correctly
    # OR raise -- pick one and stick with it (raising is cleaner)
    bad_plane = Plane3D(
        normal=np.array([0.0, 0.0, 2.0]),  # length 2, not 1
        point_on_plane=np.array([0.0, 0.0, 0.0]),
        residuals=0.0,
    )
    # Either: raises ValueError, OR normalizes internally and returns correct value
    com = np.array([0.0, 0.0, 0.5])
    try:
        result = compute_club_com_offset(com, bad_plane)
        # If it accepted: must return correct distance ignoring normal length
        assert result == pytest.approx(0.5)
    except ValueError:
        pass  # Also acceptable behavior
