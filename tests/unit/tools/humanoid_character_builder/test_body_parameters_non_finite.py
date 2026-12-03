"""NaN measurements and factors must fail closed in strict body validation.

Ordered comparisons are false for NaN, so range checks alone accept a
non-finite height, mass, or scale factor. Construction and validate_strict()
are the production entry points for that contract.
"""

from __future__ import annotations

import pytest
from humanoid_character_builder.core.body_parameters import (
    ALL_FACTOR_BOUNDS,
    BodyParameters,
)

from src.shared.python.contracts import PreconditionError

pytestmark = pytest.mark.unit

_NAN = float("nan")
_POS_INF = float("inf")
_NEG_INF = float("-inf")


def _without_init(**overrides: float) -> BodyParameters:
    """Build an instance that skips constructor checks."""
    params = BodyParameters.__new__(BodyParameters)
    object.__setattr__(params, "height_m", overrides.pop("height_m", 1.75))
    object.__setattr__(params, "mass_kg", overrides.pop("mass_kg", 75.0))
    for name in ALL_FACTOR_BOUNDS:
        object.__setattr__(params, name, overrides.get(name, 0.5))
    return params


class TestNonFiniteMeasurements:
    """Height and mass must be finite before any range comparison."""

    @pytest.mark.parametrize("value", [_NAN, _POS_INF, _NEG_INF])
    def test_constructor_rejects_non_finite_height(self, value: float) -> None:
        """BodyParameters refuses a non-finite height at construction."""
        with pytest.raises(PreconditionError, match="height_m must be finite"):
            BodyParameters(height_m=value)

    @pytest.mark.parametrize("value", [_NAN, _POS_INF, _NEG_INF])
    def test_constructor_rejects_non_finite_mass(self, value: float) -> None:
        """BodyParameters refuses a non-finite mass at construction."""
        with pytest.raises(PreconditionError, match="mass_kg must be finite"):
            BodyParameters(mass_kg=value)

    @pytest.mark.parametrize("value", [_NAN, _POS_INF, _NEG_INF])
    def test_validate_strict_rejects_non_finite_height(self, value: float) -> None:
        """validate_strict rejects a non-finite height that bypassed init."""
        params = _without_init(height_m=value)
        with pytest.raises(PreconditionError, match="height_m must be finite"):
            params.validate_strict()

    @pytest.mark.parametrize("value", [_NAN, _POS_INF, _NEG_INF])
    def test_validate_strict_rejects_non_finite_mass(self, value: float) -> None:
        """validate_strict rejects a non-finite mass that bypassed init."""
        params = _without_init(mass_kg=value)
        with pytest.raises(PreconditionError, match="mass_kg must be finite"):
            params.validate_strict()


class TestNonFiniteFactors:
    """Scale factors must be finite under strict validation."""

    @pytest.mark.parametrize("field_name", list(ALL_FACTOR_BOUNDS))
    def test_validate_strict_rejects_nan_factor(self, field_name: str) -> None:
        """A NaN factor is not inside its documented bounds."""
        params = BodyParameters()
        object.__setattr__(params, field_name, _NAN)
        with pytest.raises(PreconditionError, match=f"{field_name} must be finite"):
            params.validate_strict()

    def test_validate_reports_nan_measurements(self) -> None:
        """The soft validator reports NaN height and mass."""
        params = _without_init(height_m=_NAN, mass_kg=_NAN)
        errors = params.validate()
        assert "height_m must be finite" in errors
        assert "mass_kg must be finite" in errors

    def test_validate_reports_nan_factor(self) -> None:
        """The soft validator reports a NaN factor instead of returning success."""
        params = BodyParameters()
        object.__setattr__(params, "muscularity", _NAN)
        errors = params.validate()
        assert "muscularity must be finite" in errors

    def test_finite_bounds_still_pass(self) -> None:
        """Ordinary finite measurements and factors stay valid."""
        params = BodyParameters(height_m=1.75, mass_kg=75.0)
        assert params.validate() == []
        params.validate_strict()
