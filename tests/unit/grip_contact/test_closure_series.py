"""Grip-closure residual series: unavailable is never zero (OSV-2, #11728)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from src.shared.python.grip_contact import (
    GripClosureSeries,
    closure_series_from_residuals,
)

pytestmark = pytest.mark.unit


def test_series_reports_max_and_tolerance() -> None:
    series = GripClosureSeries("x", np.array([0.001, 0.004, 0.002]))
    assert series.max_m == pytest.approx(0.004)
    assert series.within(0.005) is True
    assert series.within(0.003) is False


def test_unavailable_series_is_none_not_zero() -> None:
    series = GripClosureSeries.unavailable("myosuite", "no plant")
    assert series.available is False
    assert series.max_m is None
    assert series.within(0.005) is None
    assert series.as_document()["max_m"] is None
    assert series.as_document()["reason"] == "no plant"


def test_unavailable_needs_a_reason_and_data_must_be_finite() -> None:
    with pytest.raises(ValueError):
        GripClosureSeries("x", None)
    with pytest.raises(ValueError):
        GripClosureSeries("x", np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        GripClosureSeries("x", np.array([]))


def test_tolerance_must_be_positive() -> None:
    with pytest.raises(ValueError):
        GripClosureSeries("x", np.array([0.0])).within(0.0)


def test_from_residuals_takes_translation_norm_per_frame() -> None:
    q = np.zeros((3, 2))

    def residuals(row: np.ndarray) -> np.ndarray:
        return np.array([0.003, 0.004, 0.0, 9.0, 9.0, 9.0])  # rotation ignored

    series = closure_series_from_residuals("e", residuals, q)
    assert series.residual_m is not None
    np.testing.assert_allclose(series.residual_m, [0.005] * 3)


def test_engine_without_closure_is_unavailable() -> None:
    def residuals(row: np.ndarray) -> np.ndarray:
        raise NotImplementedError(  # tracked: #11728
            "Native grip closure is not qualified"
        )

    series = closure_series_from_residuals("opensim", residuals, np.zeros((2, 1)))
    assert series.available is False
    assert "not qualified" in str(series.reason)


def test_non_finite_residual_is_unavailable() -> None:
    series = closure_series_from_residuals(
        "e", lambda row: np.array([np.nan, 0.0, 0.0]), np.zeros((2, 1))
    )
    assert series.available is False and series.max_m is None


def test_closure_uses_framewise_lengths_and_includes_the_tolerance_boundary() -> None:
    """Two tracked points yield lengths 3, 13 and 0 by the Pythagorean theorem."""
    frames = np.array(
        [
            [0, 2, 4, 1, 0, 2],
            [4, -4, 14, 1, 0, 2],
            [5, 3, -1, 5, 3, -1],
        ]
    )

    def residuals(row: np.ndarray) -> np.ndarray:
        return np.concatenate((row[:3] - row[3:], [20.0, -30.0, 40.0]))

    series = closure_series_from_residuals("pair", residuals, frames)
    assert series.residual_m is not None
    np.testing.assert_array_equal(series.residual_m, [3.0, 13.0, 0.0])
    assert series.within(13.0) is True
    assert series.within(math.nextafter(13.0, 0.0)) is False
    assert series.as_document() == {
        "engine": "pair",
        "available": True,
        "frames": 3,
        "max_m": 13.0,
        "mean_m": pytest.approx(16 / 3),
        "reason": None,
    }


@pytest.mark.parametrize("bad", [np.zeros(2), np.array([0.0, 0.0, np.inf])])
def test_bad_middle_residual_invalidates_the_entire_series(bad: np.ndarray) -> None:
    """Neither a partial prefix nor a zero-filled series can certify closure."""
    frames = np.arange(3.0)[:, None]

    def residuals(row: np.ndarray) -> np.ndarray:
        return bad if row[0] == 1 else np.ones(3)

    series = closure_series_from_residuals("pair", residuals, frames)
    assert series.residual_m is None
    assert series.within(5.0) is None
    assert series.reason is not None and "frame 1" in series.reason
    document = series.as_document()
    assert document["available"] is False
    assert all(document[key] is None for key in ("frames", "mean_m", "max_m"))


def test_unexpected_residual_error_propagates() -> None:
    """A callback failure must reach its caller."""

    def broken(row: np.ndarray) -> np.ndarray:
        raise RuntimeError("callback failure")

    with pytest.raises(RuntimeError, match="callback failure"):
        closure_series_from_residuals("pair", broken, np.zeros((1, 3)))


def test_negative_residual_norm_is_rejected() -> None:
    """A signed component cannot be used as a gap length."""
    with pytest.raises(ValueError, match="non-negative"):
        GripClosureSeries("pair", np.array([1.0, -1.0]))
