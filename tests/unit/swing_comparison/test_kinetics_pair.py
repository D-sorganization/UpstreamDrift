"""Synthetic-data tests for paired dynamics-file access and alignment."""

import numpy as np
import pytest

from src.shared.python.swing_comparison.kinetics_pair import (
    REQUIRED,
    Swing,
    align,
    sample,
)

pytestmark = pytest.mark.unit


def _arrays() -> dict[str, np.ndarray]:
    return {key: np.zeros(1) for key in REQUIRED} | {"total_mass": np.array(70.0)}


def test_swing_exposes_mass_and_validates_height() -> None:
    assert Swing(_arrays(), "A", 1.7).mass == 70.0
    assert Swing(_arrays() | {"total_mass": np.int64(70)}, "A", 1.7).mass == 70.0
    with pytest.raises(ValueError, match="height"):
        Swing(_arrays(), "A", -1.0)


@pytest.mark.parametrize(
    "mass",
    [
        0.0,
        -70.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "70",
        None,
        [70.0],
        np.array([70.0]),
        np.array([70.0, 80.0]),
        70.0 + 1j,
    ],
)
def test_swing_rejects_invalid_mass(mass: object) -> None:
    with pytest.raises(ValueError, match="mass"):
        Swing(_arrays() | {"total_mass": mass}, "A", 1.7)  # type: ignore[arg-type]


def test_sample_interpolates_between_frames() -> None:
    series = np.array([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0]])
    np.testing.assert_allclose(sample(series, np.array([0.5, 2.0])), [[1, 2], [4, 8]])


def test_sample_exact_frames_ignore_nonfinite_neighbours() -> None:
    """A zero interpolation weight must not read the neighbouring sample."""
    series = np.array([[1.0], [np.nan], [3.0], [np.inf], [5.0]])
    got = sample(series, np.array([0.0, 2.0, 4.0, 0.5, 2.5]))
    np.testing.assert_allclose(got[:3, 0], [1.0, 3.0, 5.0])
    assert not np.isfinite(got[3:]).any()


@pytest.mark.parametrize(
    "height, error",
    [
        (True, TypeError),
        ("1.8", TypeError),
        (None, TypeError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (0.0, ValueError),
        (0.4, ValueError),
        (2.6, ValueError),
    ],
)
def test_swing_rejects_invalid_height(height: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="height"):
        Swing(_arrays(), "A", height)  # type: ignore[arg-type]


def _timed(**changes: object) -> Swing:
    arrays = _arrays() | {
        "t": np.arange(20) / 100,
        "ev_names": np.array(["address", "top", "delivery", "impact"]),
        "ev_frames": np.array([2.0, 8.5, 12.0, 15.0]),
        "last_trusted": np.array(17.0),
        "fit_residual_F": np.zeros((20, 3)),
    }
    return Swing(arrays | changes, "A", 1.7)  # type: ignore[operator]


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"last_trusted": np.array(-1.0)}, "last_trusted"),
        ({"last_trusted": np.array(2.0)}, "last_trusted"),
        ({"last_trusted": np.array(20.0)}, "last_trusted"),
        ({"last_trusted": np.array(np.nan)}, "last_trusted"),
        ({"last_trusted": np.array(np.inf)}, "last_trusted"),
        ({"ev_frames": np.array([2.0, np.nan, 12.0, 15.0])}, "events"),
        ({"ev_frames": np.array([2.0, 12.0, 8.0, 15.0])}, "events"),
        ({"ev_frames": np.array([2.0, 8.0, 8.0, 15.0])}, "events"),
        ({"ev_frames": np.array([-1.0, 8.0, 12.0, 15.0])}, "events"),
        ({"ev_frames": np.array([2.0, 8.0, 12.0, 20.0])}, "events"),
        ({"t": np.full(20, np.nan)}, "time"),
        ({"t": np.arange(20)[::-1] / 100}, "time"),
        ({"fit_residual_F": np.full((20, 3), np.nan)}, "residual"),
        ({"fit_residual_F": np.full((20, 3), np.inf)}, "residual"),
        ({"fit_residual_F": np.zeros((19, 3))}, "residual"),
    ],
)
def test_align_rejects_untrustworthy_input(
    changes: dict[str, np.ndarray], match: str
) -> None:
    for pair in ((_timed(**changes), _timed()), (_timed(), _timed(**changes))):
        with pytest.raises(ValueError, match=match):
            align(*pair, samples=4)


def test_swing_rejects_missing_residual_evidence() -> None:
    arrays = _arrays()
    del arrays["fit_residual_F"]
    with pytest.raises(ValueError, match="fit_residual_F"):
        Swing(arrays, "A", 1.7)
