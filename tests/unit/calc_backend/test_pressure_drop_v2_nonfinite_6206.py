"""Pressure-drop-v2 router must fail closed on non-finite outputs.

Pair of D-sorganization/Tools#6322: the v2 router wraps the same
Darcy-Weisbach engine as v1 but never checked its outputs, so a finite
request that overflowed answered HTTP 200 success with JSON ``null``
numbers instead of a 422 CALCULATION_ERROR.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.contracts.pressure_drop_v2 import (
    PressureDropRequestV2,
)
from src.shared.python.calc_backend.routers import pressure_drop_v2 as router_module

pytestmark = pytest.mark.unit

_REQUEST_BASE: dict[str, float] = {
    "pipe_diameter_m": 0.1,
    "pipe_length_m": 100.0,
    "roughness_m": 4.5e-5,
    "flow_rate_kg_s": 5.0,
    "temperature_k": 300.0,
    "pressure_pa": 101325.0,
    "molecular_weight_kg_mol": 0.02897,
}


def _request(**overrides: float) -> PressureDropRequestV2:
    return PressureDropRequestV2(**{**_REQUEST_BASE, **overrides})


def _assert_nonfinite_422(exc: HTTPException, *expected_fields: str) -> None:
    assert exc.status_code == 422
    detail = exc.detail
    assert isinstance(detail, dict)
    assert detail["status"] == "error"
    assert detail["data"] is None
    error = detail["error"]
    assert str(error["code"]) == "CALCULATION_ERROR"
    fields = error["details"]["non_finite_fields"]
    assert fields == sorted(fields)
    assert set(expected_fields) <= set(fields)
    for field in expected_fields:
        assert field in error["message"]


def test_valid_request_still_succeeds() -> None:
    response = router_module.calculate_pressure_drop(_request())
    assert response.status == "success"
    assert response.data is not None
    assert response.data.pressure_drop_pa is not None


def test_pipe_length_overflow_reports_nonfinite_fields() -> None:
    with pytest.raises(HTTPException) as raised:
        router_module.calculate_pressure_drop(_request(pipe_length_m=1e308))
    _assert_nonfinite_422(raised.value, "pressure_drop_pa")


def test_flow_overflow_reports_error_422_not_success() -> None:
    with pytest.raises(HTTPException) as raised:
        router_module.calculate_pressure_drop(_request(flow_rate_kg_s=1e308))
    assert raised.value.status_code == 422
    detail = raised.value.detail
    assert isinstance(detail, dict)
    assert detail["status"] == "error"
    assert detail["data"] is None
