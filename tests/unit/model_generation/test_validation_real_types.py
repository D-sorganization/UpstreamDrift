"""Real-type regression tests for Validator and Inertia (pair of Tools#6551)."""

from __future__ import annotations

import numpy as np
import pytest
from src.shared.python.model_generation.core.types import Inertia
from src.shared.python.model_generation.core.validation import Validator

pytestmark = pytest.mark.unit


class TestValidateMassRealTypes:
    """Validator.validate_mass rejects non-finite and bool scalars."""

    def test_nan_mass_is_invalid(self) -> None:
        result = Validator.validate_mass(float("nan"), component="base")
        assert result.is_valid is False
        assert result.errors
        assert any(e.code == Validator.MASS_NON_FINITE for e in result.errors)

    @pytest.mark.parametrize("value", [float("inf"), float("-inf")])
    def test_inf_mass_is_invalid(self, value: float) -> None:
        result = Validator.validate_mass(value)
        assert result.is_valid is False
        assert result.errors

    @pytest.mark.parametrize("value", [True, False, np.bool_(True)])
    def test_bool_mass_raises_value_error(self, value: object) -> None:
        with pytest.raises(ValueError):
            Validator.validate_mass(value)  # type: ignore[arg-type]


class TestValidateInertiaRealTypes:
    """Validator.validate_inertia and Inertia handle non-finite tensors safely."""

    def test_infinite_inertia_returns_invalid_without_linalg_error(self) -> None:
        bad = Inertia(float("inf"), float("inf"), float("inf"))
        result = Validator.validate_inertia(bad)
        assert result.is_valid is False
        assert result.errors
        assert any(e.code == Validator.INERTIA_NON_FINITE for e in result.errors)

    @pytest.mark.parametrize(
        "inertia",
        [
            Inertia(float("nan"), 0.1, 0.1),
            Inertia(0.1, 0.1, 0.1, ixy=float("inf")),
            Inertia(0.1, 0.1, 0.1, iyz=float("nan")),
        ],
    )
    def test_nonfinite_inertia_components_return_invalid(
        self, inertia: Inertia
    ) -> None:
        result = Validator.validate_inertia(inertia)
        assert result.is_valid is False
        assert result.errors
        assert inertia.is_positive_definite() is False
        assert inertia.satisfies_triangle_inequality() is False
