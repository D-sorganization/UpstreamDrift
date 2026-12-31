"""Physical effort limits also apply between samples of a continuous profile."""

import math

import pytest

from src.engines.physics_engines.opensim.python.tour_matching import (
    Degree6PolynomialCoefficients,
    PolynomialTorqueProfile,
    check_effort_and_rate_bounds,
)

pytestmark = pytest.mark.unit


def _profile(poly: Degree6PolynomialCoefficients) -> PolynomialTorqueProfile:
    return PolynomialTorqueProfile(("joint",), {"joint": poly}, duration_s=1.0)


@pytest.mark.parametrize("samples", [2, 100])
def test_peak_effort_between_grid_samples_is_detected(samples: int) -> None:
    # tau(t) = 4t(1-t) reaches 1 N m at 0.5 s.
    profile = _profile(
        Degree6PolynomialCoefficients("joint", (0, 0, 0, 0, -4, 4, 0), duration_s=1)
    )
    ok, violations = check_effort_and_rate_bounds(
        profile, max_effort=0.99995, num_samples=samples
    )
    assert not ok
    assert violations["joint"]["peak_effort"] == pytest.approx(1)
    assert violations["joint"]["peak_rate"] == pytest.approx(4)
    assert check_effort_and_rate_bounds(profile, max_effort=1, max_rate=4) == (True, {})


def test_rate_peak_uses_coefficient_order_and_time_origin() -> None:
    # d/dt (u^3 - 2u) = 3u^2 - 2 where u = t - 0.35 seconds.
    profile = _profile(
        Degree6PolynomialCoefficients(
            "joint",
            (0, -2, 0, 1, 0, 0, 0),
            ordering="ascending",
            time_origin_s=0.35,
            duration_s=1,
        )
    )
    ok, violations = check_effort_and_rate_bounds(profile, max_rate=1.99, num_samples=2)
    assert not ok
    assert violations["joint"]["peak_rate"] == pytest.approx(2)


@pytest.mark.parametrize("invalid", [True, math.inf, math.nan, -1, 10**400])
def test_invalid_bounds_cannot_disable_the_check(invalid: float) -> None:
    profile = _profile(Degree6PolynomialCoefficients("joint", (0, 0, 0, 0, 0, 0, 5)))
    with pytest.raises(ValueError, match="max_effort"):
        check_effort_and_rate_bounds(profile, max_effort=invalid)
    with pytest.raises(ValueError, match="max_rate"):
        check_effort_and_rate_bounds(profile, max_rate=invalid)


def test_constant_and_ramp_retain_endpoint_limits() -> None:
    constant = _profile(Degree6PolynomialCoefficients("joint", (0, 0, 0, 0, 0, 0, -5)))
    assert check_effort_and_rate_bounds(constant, max_effort=5, max_rate=0) == (
        True,
        {},
    )
    ramp = _profile(Degree6PolynomialCoefficients("joint", (0, 0, 0, 0, 0, 8, 0)))
    assert not check_effort_and_rate_bounds(ramp, max_effort=7.5, num_samples=1)[0]
