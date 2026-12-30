"""Synthetic dynamometer grids for directional active torque."""

import numpy as np
import pytest

from src.shared.python.motion_matching.strength_surface import (
    StrengthSurface,
    verify_active_torque,
)

pytestmark = pytest.mark.unit


def profile(**changes):
    data = {
        "source": "synthetic",
        "angle_rad": [-1, 1],
        "velocity_rad_s": [-2, 0, 2],
        "positive_nm": [[15, 10, 5], [12, 8, 4]],
        "negative_nm": [[2, 4, 6], [4, 8, 12]],
    }
    return StrengthSurface(**(data | changes))


@pytest.mark.parametrize(
    ("q", "v", "expected"),
    [
        (-1, -2, (-2, 15)),
        (1, 2, (-12, 4)),
        (0, 0, (-6, 9)),
        (0, 1, (-7.5, 6.75)),
        (0, -1, (-4.5, 11.25)),
    ],
)
def test_direction_posture_and_velocity(q, v, expected):
    assert profile().bounds(q, v) == pytest.approx(expected)


@pytest.mark.parametrize(
    "changes",
    [
        {"source": " "},
        {"angle_rad": [1, 1]},
        {"velocity_rad_s": [0, 1, 2]},
        {"negative_nm": [[2, 3]]},
        {"positive_nm": np.full((2, 3), np.nan)},
        {"negative_nm": [[-1, 4, 6], [4, 8, 12]]},
        {"positive_nm": np.ones((2, 3))},
    ],
)
def test_invalid_calibration(changes):
    with pytest.raises(ValueError):
        profile(**changes)


@pytest.mark.parametrize(
    ("q", "v"), [(1.001, 0), (0, -2.001), (np.nan, 0), (0, np.inf)]
)
def test_no_extrapolation(q, v):
    with pytest.raises(ValueError):
        profile().bounds(q, v)


def verify(**updates):
    data = {
        "names": ["elbow"],
        "profiles": {"elbow": profile()},
        "qpos": np.zeros((2, 1)),
        "qvel": np.zeros((2, 1)),
        "active_nm": [[9], [-6]],
        "passive_nm": [[5], [-5]],
        "grip_nm": [[2], [-2]],
    }
    return verify_active_torque(**(data | updates))


def test_passive_and_contact_neither_consume_nor_hide_active_capacity():
    verify()
    with pytest.raises(ValueError, match="elbow.*frame 1"):
        verify(active_nm=[[0], [-6.001]], passive_nm=[[0], [1]], grip_nm=[[0], [1]])


@pytest.mark.parametrize(
    "changes",
    [
        {"names": []},
        {"profiles": {}},
        {"active_nm": [[1]]},
        {"grip_nm": [[0], [np.nan]]},
        {"passive_nm": [[0], [np.inf]]},
    ],
)
def test_incomplete_or_misaligned_trace(changes):
    with pytest.raises(ValueError):
        verify(**changes)


@pytest.mark.parametrize(
    "channel", ["qpos", "qvel", "active_nm", "passive_nm", "grip_nm"]
)
@pytest.mark.parametrize(
    "invalid", [np.zeros((2, 1), dtype=bool), np.full((2, 1), 1j), [["0"], ["0"]]]
)
def test_reject_coercion(channel, invalid):
    with pytest.raises(ValueError):
        verify(**{channel: invalid})


def test_reject_coercion_in_calibration_and_query():
    with pytest.raises(ValueError):
        profile(angle_rad=["-1", "1"])
    with pytest.raises(ValueError):
        profile(positive_nm=np.array([[15, 10, 5], [12, 8, 4]]) + 1j)
    with pytest.raises(ValueError):
        profile().bounds(False, 0.0)
