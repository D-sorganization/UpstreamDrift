"""Fail-closed tests for non-finite pressure-drop outputs (Issue #16451, pair of Tools#6206)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.contracts.pressure_drop import PressureDropRequest
from src.shared.python.calc_backend.routers import pressure_drop as router_module
from src.shared.python.calc_backend.routers.pressure_drop import (
    calculate_pressure_drop,
)

pytestmark = pytest.mark.unit


def _request(**overrides: float) -> PressureDropRequest:
    fields: dict[str, Any] = {
        "pipe_diameter_m": 0.1,
        "pipe_length_m": 100.0,
        "flow_rate_kg_s": 5.0,
        "temperature_k": 300.0,
        "pressure_pa": 101325.0,
        "molecular_weight_kg_mol": 0.02897,
    }
    fields.update(overrides)
    return PressureDropRequest(**fields)


def _error_detail(exc_info: pytest.ExceptionInfo[HTTPException]) -> dict[str, Any]:
    assert exc_info.value.status_code == 422
    detail = exc_info.value.detail
    assert isinstance(detail, dict)
    assert detail["status"] == "error"
    error = detail["error"]
    assert error["code"] == "CALCULATION_ERROR"
    assert error["details"]["reason"] == "NON_FINITE_OUTPUT"
    return error


def test_finite_request_still_succeeds() -> None:
    response = calculate_pressure_drop(_request())
    assert response["status"] == "success"
    assert all(
        math.isfinite(value)
        for value in response["data"].values()
        if isinstance(value, float)
    )


@pytest.mark.parametrize(
    "overrides,expected_field",
    [
        ({"flow_rate_kg_s": 1e308}, "pressure_drop_pa"),
        ({"pipe_length_m": 1e308}, "pressure_drop_pa"),
    ],
)
def test_finite_overflow_fails_closed(
    overrides: dict[str, float], expected_field: str
) -> None:
    with pytest.raises(HTTPException) as exc_info:
        calculate_pressure_drop(_request(**overrides))
    error = _error_detail(exc_info)
    assert expected_field in error["details"]["non_finite_fields"]
    assert expected_field in error["message"]


@pytest.mark.parametrize(
    "attr,field",
    [
        ("pressure_drop_pa", "pressure_drop_pa"),
        ("reynolds_number", "reynolds_number"),
        ("friction_factor", "friction_factor"),
        ("velocity", "velocity_m_s"),
        ("density", "density_kg_m3"),
        ("viscosity", "viscosity_pa_s"),
    ],
)
@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_each_non_finite_output_is_named(
    monkeypatch: pytest.MonkeyPatch, attr: str, field: str, bad: float
) -> None:
    real = router_module._calculator.calculate_pressure_drop(
        pipe_diameter_m=0.1,
        pipe_length_m=100.0,
        roughness_m=0.000045,
        flow_rate_kg_s=5.0,
        temperature_k=300.0,
        pressure_pa=101325.0,
        molecular_weight_kg_mol=0.02897,
        viscosity_pa_s=None,
    )
    setattr(real, attr, bad)
    monkeypatch.setattr(
        router_module._calculator, "calculate_pressure_drop", lambda **_: real
    )
    with pytest.raises(HTTPException) as exc_info:
        calculate_pressure_drop(_request())
    error = _error_detail(exc_info)
    assert error["details"]["non_finite_fields"] == [field]
