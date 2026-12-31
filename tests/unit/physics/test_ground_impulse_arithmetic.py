"""Impulse and centre-of-pressure results must be independent of storage dtype."""

import numpy as np
import pytest

from src.shared.python.physics.ground_reaction_forces import (
    compute_angular_impulse,
    compute_cop_trajectory_length,
    compute_linear_impulse,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.float16, np.float64])
def test_linear_trapezoids_promote_before_adding_samples(dtype: type) -> None:
    force = 200 if dtype == np.uint8 else 40000 if dtype == np.float16 else 20000
    samples: np.ndarray = np.array(
        [[0, 0, force], [0, 0, force], [0, 0, 0]], dtype=dtype
    )
    impulse = compute_linear_impulse(samples, np.array([0, 1, 3]))
    np.testing.assert_allclose(impulse, [0.0, 0.0, 2.0 * force])


@pytest.mark.parametrize("moving", [False, True])
def test_unsigned_cop_left_of_reference_gives_negative_moment(moving: bool) -> None:
    ref = np.array([1, 0, 0], dtype=np.uint8)
    if moving:
        ref = np.array([ref, 2 * ref])
    result = compute_angular_impulse(
        np.array([[0, 1, 0], [0, 1, 0]], dtype=np.uint8),
        np.zeros((2, 3), dtype=np.uint8),
        np.array([0.0, 1.0]),
        ref,
    )
    np.testing.assert_allclose(result, [0.0, 0.0, -1.5 if moving else -1.0])


def test_moment_cross_product_is_not_limited_by_sensor_precision() -> None:
    result = compute_angular_impulse(
        np.array([[0, 20000, 0]] * 2, dtype=np.int16),
        np.array([[2, 0, 0]] * 2, dtype=np.int16),
        np.array([0, 2]),
        np.zeros(3, dtype=np.int16),
    )
    np.testing.assert_allclose(result, [0.0, 0.0, 80000.0])


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.float64])
def test_cop_path_length_preserves_reversals(dtype: type) -> None:
    path: np.ndarray = np.array([[0, 0, 0], [30, 40, 0], [0, 0, 0]], dtype=dtype)
    assert compute_cop_trajectory_length(path) == pytest.approx(100.0)


@pytest.mark.parametrize("dtype", [bool, complex, str])
def test_nonreal_sensor_channels_rejected_before_float_conversion(dtype: type) -> None:
    invalid: np.ndarray = np.ones((2, 3), dtype=dtype)
    times = np.array([0.0, 1.0])
    with pytest.raises(ValueError, match="forces"):
        compute_linear_impulse(invalid, times)
    with pytest.raises(ValueError, match="reference_point"):
        compute_angular_impulse(np.ones((2, 3)), np.zeros((2, 3)), times, invalid)
    with pytest.raises(ValueError, match="cops"):
        compute_cop_trajectory_length(invalid)
