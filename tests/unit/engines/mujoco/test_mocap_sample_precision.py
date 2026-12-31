"""Headless processing of synthetic integer and nonuniform marker samples."""

from collections.abc import Callable

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.motion_capture import (
    MotionCaptureProcessor,
)

pytestmark = pytest.mark.unit
Derivative = Callable[[np.ndarray, np.ndarray, str], np.ndarray]
DERIVATIVES = [
    MotionCaptureProcessor.compute_velocities,
    MotionCaptureProcessor.compute_accelerations,
]


@pytest.mark.parametrize("differentiate", DERIVATIVES)
@pytest.mark.parametrize("method", ["finite_difference", "spline"])
def test_signed_fractional_derivatives_of_unsigned_samples(
    differentiate: Derivative, method: str
) -> None:
    samples = np.array([[0, 3], [1, 2], [2, 1], [3, 0]], dtype=np.uint8)
    original = samples.copy()
    result = differentiate(np.array([0, 2, 4, 6]), samples, method)
    np.testing.assert_allclose(result, np.tile([0.5, -0.5], (4, 1)), atol=1e-14)
    np.testing.assert_array_equal(samples, original)


@pytest.mark.parametrize("differentiate", DERIVATIVES)
def test_nonuniform_central_difference_is_at_the_observation_time(
    differentiate: Derivative,
) -> None:
    t = np.array([0.0, 0.5, 2.0, 3.0])
    result = differentiate(t, t[:, None] ** 2, "finite_difference")
    np.testing.assert_allclose(result[:, 0], [0.5, 1, 4, 5])


def test_filter_keeps_fractional_samples_across_channels() -> None:
    t = np.arange(80) / 120
    signal = np.zeros((80, 2), dtype=np.uint8)
    signal[40:] = [1, 2]
    filtered = MotionCaptureProcessor.filter_trajectory(t, signal)
    assert 0 < filtered[39, 0] < 1
    np.testing.assert_allclose(filtered[:, 1], 2 * filtered[:, 0])


@pytest.mark.parametrize("differentiate", DERIVATIVES)
@pytest.mark.parametrize(
    "times",
    [
        np.array([0.0]),
        np.array([0, 1, 1]),
        np.array([0, 2, 1]),
        np.array([0, np.nan, 2]),
        np.array([0, 1, np.inf]),
        np.array([False, True]),
        np.array([0, 10**400], dtype=object),
    ],
)
def test_bad_clocks_are_rejected(differentiate: Derivative, times: np.ndarray) -> None:
    with pytest.raises(ValueError, match="times"):
        differentiate(times, np.zeros((times.size, 2)), "finite_difference")


@pytest.mark.parametrize("differentiate", DERIVATIVES)
def test_unknown_method_is_a_value_error(differentiate: Derivative) -> None:
    with pytest.raises(ValueError, match="method"):
        differentiate(np.arange(3), np.ones((3, 2)), "unknown")
