"""Missing trunk observations cannot establish a stationary address pose."""

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.tour_matching.static_address_registration import (
    quiet_segment_frames,
)
from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.tour_capture_contract import TourCapture

pytestmark = pytest.mark.unit


def _capture(rows: list[list[int]]) -> TourCapture:
    valid = np.asarray(rows, dtype=bool)
    points = np.zeros((*valid.shape, 3))
    points[~valid] = np.nan
    return TourCapture(
        np.arange(len(rows), dtype=np.float64) * 0.04,
        ("WaistLeft", "WaistRight")[: valid.shape[1]],
        points,
        valid,
    )


@pytest.mark.parametrize(
    "rows",
    [
        [[1], [0], [1]],
        [[0], [1], [1], [1]],
        [[1, 0], [0, 1], [1, 0]],
    ],
)
def test_quiet_hold_cannot_span_unmeasurable_speeds(rows: list[list[int]]) -> None:
    with pytest.raises(PreconditionError, match="duration"):
        quiet_segment_frames(_capture(rows))


def test_first_unobserved_interval_ends_an_established_hold() -> None:
    capture = _capture([[1], [1], [1], [0], [1], [1]])
    np.testing.assert_array_equal(quiet_segment_frames(capture), [0, 1, 2])


def test_overlap_can_switch_between_markers_on_consecutive_intervals() -> None:
    capture = _capture([[1, 0], [1, 1], [0, 1], [0, 1]])
    np.testing.assert_array_equal(quiet_segment_frames(capture), [0, 1, 2, 3])


@pytest.mark.parametrize("bad", [True, np.inf, np.nan, 10**400])
def test_hold_requires_finite_physical_thresholds(bad: float) -> None:
    capture = _capture([[1], [1], [1]])
    with pytest.raises(PreconditionError):
        quiet_segment_frames(capture, threshold_mps=bad)
    with pytest.raises(PreconditionError):
        quiet_segment_frames(capture, min_duration_s=bad)
