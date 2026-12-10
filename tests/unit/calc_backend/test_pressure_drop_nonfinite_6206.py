"""Fail-closed guard for non-finite pressure-drop outputs (Tools#6206 pair).

Request validation already rejects NaN/Infinity inputs, but a finite request
can still overflow inside Darcy-Weisbach: ``flow_rate_kg_s=1e308`` overflows
the velocity and ``pipe_length_m=1e308`` overflows the pressure drop.  JSON
renders ``inf`` as ``null``, so the router used to report ``status="success"``
without numbers.  It must raise HTTP 422 ``CALCULATION_ERROR`` instead.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.models.pressure_drop import PressureDropRequest
from src.shared.python.calc_backend.routers.pressure_drop import (
    calculate_pressure_drop,
)

pytestmark = pytest.mark.unit

_BASE: dict[str, Any] = {
    "pipe_diameter_m": 0.1,
    "pipe_length_m": 100.0,
    "roughness_m": 4.5e-5,
    "flow_rate_kg_s": 5.0,
    "temperature_k": 300.0,
    "pressure_pa": 101325.0,
    "molecular_weight_kg_mol": 0.02897,
}


def _rejection(**overrides: float) -> dict[str, Any]:
    """Return the StandardResponse error carried by the 422 detail."""
    request = PressureDropRequest(**{**_BASE, **overrides})
    with pytest.raises(HTTPException) as exc_info:
        calculate_pressure_drop(request)
    assert exc_info.value.status_code == 422
    detail = exc_info.value.detail
    assert isinstance(detail, dict)
    assert detail["status"] == "error"
    assert detail["data"] is None
    error = detail["error"]
    assert isinstance(error, dict)
    return error


def test_velocity_overflow_fails_closed() -> None:
    error = _rejection(flow_rate_kg_s=1e308)
    assert error["code"] == "CALCULATION_ERROR"
    assert "finite" in error["message"]
    assert "velocity_m_s" in error["message"]
    assert "pressure_drop_pa" in error["message"]


def test_pressure_drop_overflow_names_only_non_finite_fields() -> None:
    error = _rejection(pipe_length_m=1e308)
    assert "pressure_drop_pa" in error["message"]
    assert "velocity_m_s" not in error["message"]


def test_nominal_request_still_succeeds_with_finite_numbers() -> None:
    response = calculate_pressure_drop(PressureDropRequest(**_BASE))
    assert response["status"] == "success"
    data = response["data"]
    for name in (
        "pressure_drop_pa",
        "reynolds_number",
        "friction_factor",
        "velocity_m_s",
        "density_kg_m3",
        "viscosity_pa_s",
    ):
        assert isinstance(data[name], float)
        assert math.isfinite(data[name])
    assert data["pressure_drop_pa"] > 0.0
