"""Synthetic-data tests for paired dynamics-file access and alignment."""

import numpy as np
import pytest

from src.shared.python.swing_comparison.kinetics_pair import REQUIRED, Swing, sample

pytestmark = pytest.mark.unit


def _arrays() -> dict[str, np.ndarray]:
    return {key: np.zeros(1) for key in REQUIRED} | {"total_mass": np.array(70.0)}


def test_swing_exposes_mass_and_validates_height() -> None:
    assert Swing(_arrays(), "A", 1.7).mass == 70.0
    with pytest.raises(ValueError, match="height"):
        Swing(_arrays(), "A", -1.0)


def test_sample_interpolates_between_frames() -> None:
    series = np.array([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0]])
    np.testing.assert_allclose(sample(series, np.array([0.5, 2.0])), [[1, 2], [4, 8]])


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
