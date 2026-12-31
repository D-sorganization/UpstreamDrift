"""Synthetic tests for the rigid club pose read from captured points (#18192)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.rigid_club_from_points import (
    rigid_club_from_points,
)

pytestmark = pytest.mark.unit

FRAMES = 120
LOCAL = np.array([[0, 0, 0], [1.1, 0, 0], [1.15, 0.08, 0.02], [1.15, 0.08, -0.02]])
WEIGHTS = (4.0, 1.0, 1.0, 1.0)


def _swing() -> np.ndarray:
    """A rigid club turning steadily about one axis and rolling about its shaft."""
    t = np.arange(FRAMES) / 240.0
    turn = Rotation.from_rotvec(np.outer(2.0 * t, [0.0, 1.0, 0.0]))
    roll = Rotation.from_rotvec(np.outer(3.0 * t, [1.0, 0.0, 0.0]))
    return np.stack([(turn * roll).apply(p) for p in LOCAL], axis=1)


def _with_wandering_toe() -> np.ndarray:
    points = _swing()
    shaft = points[:, 1] - points[:, 0]
    shaft /= np.linalg.norm(shaft, axis=1, keepdims=True)
    points[40:60, 2:] += 0.07 * shaft[40:60, None]
    return points


def _cost(points: np.ndarray, fit: np.ndarray) -> float:
    return float((np.asarray(WEIGHTS) * ((fit - points) ** 2).sum(axis=2)).sum())


def test_a_rigid_club_is_reproduced() -> None:
    points = _swing()
    club = rigid_club_from_points(points, WEIGHTS)
    np.testing.assert_allclose(club.points, points, atol=1e-9)
    assert club.residual_m.max() < 1e-9


def test_result_is_rigid_and_not_mirrored_when_the_toe_misbehaves() -> None:
    points = _with_wandering_toe()
    club = rigid_club_from_points(points, WEIGHTS)
    gaps = np.linalg.norm(club.points[:, :, None] - club.points[:, None], axis=-1)
    assert np.ptp(gaps, axis=0).max() < 1e-9
    edges = club.points[:, 1:] - club.points[:, :1]
    volume = np.linalg.det(edges)
    assert (np.sign(volume) == np.sign(volume[0])).all()
    assert club.residual_m[50].max() > 0.01


def test_no_nearby_rigid_club_fits_better() -> None:
    points = _with_wandering_toe()
    club = rigid_club_from_points(points, WEIGHTS)
    best = _cost(points, club.points)
    rng = np.random.default_rng(3)
    for _ in range(20):
        turn = Rotation.from_rotvec(rng.normal(scale=2e-3, size=(FRAMES, 3)))
        shift = rng.normal(scale=1e-3, size=(FRAMES, 3))
        moved = np.stack(
            [turn.apply(club.points[:, i]) + shift for i in range(4)], axis=1
        )
        assert _cost(points, moved) > best


def test_weight_pulls_the_club_toward_its_point() -> None:
    points = _with_wandering_toe()
    light = rigid_club_from_points(points, (1.0, 1.0, 1.0, 1.0)).residual_m[:, 0]
    heavy = rigid_club_from_points(points, (50.0, 1.0, 1.0, 1.0)).residual_m[:, 0]
    assert heavy.max() < light.max()


@pytest.mark.parametrize(
    ("points", "weights", "match"),
    [
        (np.zeros((5, 2, 3)), (1.0, 1.0), "three"),
        (np.zeros((5, 3, 3)), (1.0, 1.0), "weight"),
        (np.zeros((5, 3, 3)), (1.0, -1.0, 1.0), "weight"),
        (np.outer(np.arange(3.0), np.ones(3))[None], (1.0, 1.0, 1.0), "line"),
        (np.full((5, 3, 3), np.nan), (1.0, 1.0, 1.0), "finite"),
    ],
)
def test_bad_input_is_rejected(
    points: np.ndarray, weights: tuple[float, ...], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        rigid_club_from_points(points, weights)
