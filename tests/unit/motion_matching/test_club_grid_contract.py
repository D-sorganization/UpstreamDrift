"""Clock, quaternion and frame-index contracts at the club alignment boundary."""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.align_to_simulation_grid import (
    align_to_simulation_grid,
)
from src.shared.python.motion_matching.club_target import AlignOptions

from ._fixtures import make_target

pytestmark = pytest.mark.unit


def _raw() -> dict[str, Any]:
    t = make_target(3)
    return {
        "raw_time": np.array([10.0, 10.5, 11.0]),
        "raw_butt": t.butt,
        "raw_clubhead": t.clubhead,
        "raw_quat": t.club_quat,
        "opts": AlignOptions(
            sample_rate_hz=4, simulation_time_s=1, time_alignment="address"
        ),
    }


@pytest.mark.parametrize(("raw", "aligned"), [(0, 1), (np.int64(1), 3), (2, 5)])
def test_raw_zero_based_impact_maps_to_one_based_grid(raw: Any, aligned: int) -> None:
    data = _raw()
    result = align_to_simulation_grid(**data, impact_idx_raw=raw)
    assert result.impact_idx == aligned
    np.testing.assert_array_equal(
        result.clubhead[aligned - 1], data["raw_clubhead"][raw]
    )
    assert replace(make_target(5), impact_idx=aligned).impact_idx == aligned


@pytest.mark.parametrize("idx", [True, 1.5, "1", math.inf, math.nan, 10**400])
def test_index_type_cannot_be_coerced(idx: Any) -> None:
    with pytest.raises(ValueError, match="impact_idx"):
        replace(make_target(3), impact_idx=idx)
    with pytest.raises(ValueError, match="impact_idx_raw"):
        align_to_simulation_grid(**_raw(), impact_idx_raw=idx)


@pytest.mark.parametrize("idx", [-1, 3])
def test_raw_impact_must_address_a_source_row(idx: int) -> None:
    with pytest.raises(ValueError, match="impact_idx_raw"):
        align_to_simulation_grid(**_raw(), impact_idx_raw=idx)


@pytest.mark.parametrize(
    ("key", "values"),
    [
        ("raw_time", np.array([[0, 1, 2]])),
        ("raw_time", np.array([0, 1, np.inf])),
        ("raw_butt", np.zeros((3, 4))),
        ("raw_clubhead", np.ones((2, 3))),
        ("raw_clubhead", np.full((3, 3), np.nan)),
        ("raw_quat", np.zeros((3, 4))),
        ("raw_quat", np.full((3, 4), np.nan)),
    ],
)
def test_invalid_raw_tracks_fail_before_interpolation(
    key: str, values: np.ndarray
) -> None:
    data = _raw()
    data[key] = values
    with pytest.raises(ValueError, match=key):
        align_to_simulation_grid(**data, impact_idx_raw=1)


@pytest.mark.parametrize(
    "time", [np.array([0, 1, np.inf]), np.array([0, 2, 1], dtype=np.uint8)]
)
def test_target_rejects_invalid_clock(time: np.ndarray) -> None:
    with pytest.raises(ValueError, match="time"):
        replace(make_target(3), time=time)


def test_target_rejects_nan_quaternions() -> None:
    with pytest.raises(ValueError, match="club_quat"):
        replace(make_target(3), club_quat=np.full((3, 4), np.nan))
