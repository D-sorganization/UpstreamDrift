"""Design-by-contract tests for the Pinocchio recovery harness (#16701).

The weekly heavy lane failed on nominal joint counts this module accepted
silently. These tests pin the boundary contracts: bool / non-int /
non-finite / out-of-range inputs fail at construction or sampling time,
never halfway through a sweep.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.pinocchio.python.motion_matching.recovery_harness import (
    RecoveryHarnessOptions,
    sample_random_theta,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "bad", [True, False, 2.0, float("nan"), float("inf"), "5", None]
)
def test_num_samples_rejects_bool_non_int_and_non_finite(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        RecoveryHarnessOptions(num_samples=bad)


@pytest.mark.parametrize("bad", [0, -1])
def test_num_samples_rejects_non_positive(bad: int) -> None:
    with pytest.raises(ValueError):
        RecoveryHarnessOptions(num_samples=bad)


@pytest.mark.parametrize(
    "bad", [True, False, float("nan"), float("inf"), -float("inf"), "0.1", None, 0, -1]
)
def test_tolerance_rejects_bool_non_finite_and_non_positive(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        RecoveryHarnessOptions(tolerance=bad)


@pytest.mark.parametrize(
    "bad", [True, False, float("nan"), float("inf"), "1", None, 0, -0.5]
)
def test_bounds_scale_rejects_bool_non_finite_and_non_positive(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        RecoveryHarnessOptions(bounds_scale=bad)


@pytest.mark.parametrize("bad_seed", [True, False, 1.5, float("nan"), "0", -1])
def test_seed_rejects_bool_non_int_and_negative(bad_seed: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        RecoveryHarnessOptions(seed=bad_seed)


def test_seed_none_and_non_negative_int_are_accepted() -> None:
    assert RecoveryHarnessOptions(seed=None).seed is None
    assert RecoveryHarnessOptions(seed=0).seed == 0


@pytest.mark.parametrize(
    "bad_bounds",
    [
        (1000.0,) * 6,
        (1000.0,) * 8,
        (True,) + (1000.0,) * 6,
        (float("nan"),) + (1000.0,) * 6,
        (float("inf"),) + (1000.0,) * 6,
        (-1.0,) + (1000.0,) * 6,
        ("1000",) + (1000.0,) * 6,
    ],
)
def test_bounds_reject_wrong_length_bool_non_finite_and_negative(
    bad_bounds: tuple[Any, ...],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        RecoveryHarnessOptions(bounds=bad_bounds)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad", [True, False, 25.0, float("nan"), float("inf"), "25", None, 0, -1]
)
def test_sample_random_theta_rejects_bad_n_joints(bad: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        sample_random_theta(bad, np.random.default_rng(0))


@pytest.mark.parametrize(
    "bad_scale", [True, False, float("nan"), float("inf"), "0.1", None, 0, -1]
)
def test_sample_random_theta_rejects_bad_scale(bad_scale: Any) -> None:
    with pytest.raises((TypeError, ValueError)):
        sample_random_theta(3, np.random.default_rng(0), scale=bad_scale)


def test_sample_random_theta_valid_input_shape() -> None:
    theta = sample_random_theta(3, np.random.default_rng(0), scale=0.1)
    assert theta.shape == (21,)
    assert np.all(np.isfinite(theta))


def test_default_options_are_valid() -> None:
    opts = RecoveryHarnessOptions()
    assert opts.num_samples == 5
    assert opts.n_joints is None
