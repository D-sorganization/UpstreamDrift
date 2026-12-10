"""Fail-closed guard for non-finite acid-gas dewpoint outputs (#16453).

Pairs D-sorganization/Tools#6311. Request validation rejects NaN/Infinity
inputs, but a finite input can still overflow inside the engine
(``pressure_bar=1e308``). The router must fail closed with HTTP 422 naming
the non-finite pressure fields instead of reporting success with nulls.
Component dewpoints may legitimately be ``None`` for a zero mole fraction.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.contracts.acid_gas_dewpoint import (
    AcidGasDewpointRequest,
)
from src.shared.python.calc_backend.routers.acid_gas_dewpoint import (
    calculate_acid_gas_dewpoint,
)

pytestmark = pytest.mark.unit


def _request(**overrides: float) -> AcidGasDewpointRequest:
    payload: dict[str, Any] = {
        "temperature_c": 25.0,
        "pressure_bar": 1.0,
        "h2o_fraction": 0.1,
        "h2s_fraction": 0.1,
    }
    payload.update(overrides)
    return AcidGasDewpointRequest(**payload)


def test_pressure_overflow_fails_closed_naming_non_finite_fields() -> None:
    with pytest.raises(HTTPException) as exc_info:
        calculate_acid_gas_dewpoint(_request(pressure_bar=1e308))
    assert exc_info.value.status_code == 422
    detail = str(exc_info.value.detail)
    assert "non-finite" in detail
    assert "pressure_pa" in detail


def test_finite_request_still_succeeds_with_finite_outputs() -> None:
    response = calculate_acid_gas_dewpoint(_request())
    assert response.overall_dewpoint_c is not None
    assert math.isfinite(response.overall_dewpoint_c)
    for component in response.components.values():
        assert math.isfinite(component.vapor_pressure_pa)
        assert math.isfinite(component.partial_pressure_pa)


def test_zero_fraction_component_keeps_null_dewpoint() -> None:
    response = calculate_acid_gas_dewpoint(_request())
    assert response.components["HF"].dewpoint_c is None


def test_require_finite_outputs_names_each_non_finite_pressure_field() -> None:
    from src.shared.python.calc_backend.routers.acid_gas_dewpoint import (
        _require_finite_outputs,
    )

    result = SimpleNamespace(
        pressure_pa=math.inf,
        h2o_vapor_pressure_pa=1.0,
        h2o_partial_pressure_pa=math.nan,
        hf_vapor_pressure_pa=1.0,
        hf_partial_pressure_pa=1.0,
        hcl_vapor_pressure_pa=1.0,
        hcl_partial_pressure_pa=1.0,
        h2s_vapor_pressure_pa=-math.inf,
        h2s_partial_pressure_pa=1.0,
    )
    with pytest.raises(HTTPException) as exc_info:
        _require_finite_outputs(result)  # type: ignore[arg-type]
    detail = str(exc_info.value.detail)
    assert exc_info.value.status_code == 422
    assert "pressure_pa" in detail
    assert "h2o.partial_pressure_pa" in detail
    assert "h2s.vapor_pressure_pa" in detail
