"""Fail-closed guard for non-finite acid-gas dewpoint outputs (#16453, pair of Tools#6311).

Request validation already rejects NaN/Infinity inputs, but a finite input
can still overflow inside the engine (``pressure_bar=1e308``).  Pydantic
serializes the resulting ``inf`` as JSON ``null`` and the router used to
report success.  It must fail closed with HTTP 422 naming the non-finite
fields instead of reporting success without numbers.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.contracts.acid_gas_dewpoint import (
    AcidGasDewpointRequest,
)
from src.shared.python.calc_backend.routers.acid_gas_dewpoint import (
    _require_finite_outputs,
    calculate_acid_gas_dewpoint,
)

pytestmark = pytest.mark.unit


def _request(**overrides: float) -> AcidGasDewpointRequest:
    kwargs: dict[str, Any] = {
        "temperature_c": 25.0,
        "pressure_bar": 1.0,
        "h2o_fraction": 0.1,
        "h2s_fraction": 0.1,
    }
    kwargs.update(overrides)
    return AcidGasDewpointRequest(**kwargs)


class TestAcidGasDewpointNonFinite6206:
    """Router non-finite output behavior."""

    def test_pressure_overflow_fails_closed(self) -> None:
        with pytest.raises(HTTPException) as exc_info:
            calculate_acid_gas_dewpoint(_request(pressure_bar=1e308))
        assert exc_info.value.status_code == 422
        detail = str(exc_info.value.detail)
        assert "finite" in detail
        assert "pressure_pa" in detail

    def test_finite_request_still_succeeds_with_finite_outputs(self) -> None:
        response = calculate_acid_gas_dewpoint(_request())
        assert response.overall_dewpoint_c is not None
        for component in response.components.values():
            assert component.vapor_pressure_pa == component.vapor_pressure_pa
            assert component.vapor_pressure_pa not in (float("inf"), float("-inf"))
            assert component.partial_pressure_pa not in (
                float("inf"),
                float("-inf"),
            )

    def test_zero_fraction_component_keeps_null_dewpoint(self) -> None:
        response = calculate_acid_gas_dewpoint(_request(hf_fraction=0.0))
        assert response.components["HF"].dewpoint_c is None

    def test_component_only_non_finite_pressure_fails_closed(self) -> None:
        result = SimpleNamespace(
            pressure_pa=101325.0,
            h2o_vapor_pressure_pa=1.0,
            h2o_partial_pressure_pa=1.0,
            hf_vapor_pressure_pa=float("inf"),
            hf_partial_pressure_pa=1.0,
            hcl_vapor_pressure_pa=1.0,
            hcl_partial_pressure_pa=1.0,
            h2s_vapor_pressure_pa=1.0,
            h2s_partial_pressure_pa=1.0,
        )
        with pytest.raises(HTTPException) as exc_info:
            _require_finite_outputs(result)  # type: ignore[arg-type]
        assert exc_info.value.status_code == 422
        detail = str(exc_info.value.detail)
        assert "hf.vapor_pressure_pa" in detail
        assert "pressure_pa" not in detail.replace("hf.vapor_pressure_pa", "")
