"""Pressure-drop router must fail closed on non-finite outputs (#16451)."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.models.pressure_drop import PressureDropRequest
from src.shared.python.calc_backend.routers import pressure_drop as router_module

pytestmark = pytest.mark.unit


def _request(**overrides: float) -> PressureDropRequest:
    values: dict[str, float] = {
        "pipe_diameter_m": 0.1,
        "pipe_length_m": 100.0,
        "roughness_m": 0.000045,
        "flow_rate_kg_s": 5.0,
        "temperature_k": 300.0,
        "pressure_pa": 101325.0,
        "molecular_weight_kg_mol": 28.97,
    }
    values.update(overrides)
    return PressureDropRequest(**values)


def _assert_nonfinite_422(exc: HTTPException, *expected_fields: str) -> None:
    assert exc.status_code == 422
    detail = exc.detail
    assert isinstance(detail, dict)
    assert detail["status"] == "error"
    error = detail["error"]
    assert str(error["code"]) == "CALCULATION_ERROR"
    fields = error["details"]["non_finite_fields"]
    assert fields == sorted(fields)
    assert set(expected_fields) <= set(fields)
    for field in expected_fields:
        assert field in error["message"]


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


@pytest.mark.parametrize(
    "field,value",
    [
        ("pressure_drop_pa", float("inf")),
        ("reynolds_number", float("nan")),
        ("friction_factor", float("-inf")),
        ("velocity_m_s", float("inf")),
        ("density_kg_m3", float("nan")),
        ("viscosity_pa_s", float("-inf")),
    ],
)
def test_each_nonfinite_output_is_named(
    monkeypatch: pytest.MonkeyPatch, field: str, value: float
) -> None:
    valid = router_module.calculate_pressure_drop(_request())
    assert valid["status"] == "success"

    original = router_module._calculator.calculate_pressure_drop

    def poisoned(**kwargs: object) -> object:
        result = original(**kwargs)  # type: ignore[arg-type]
        return result.__class__(  # type: ignore[operator]
            **{
                **result.__dict__,
                {
                    "velocity_m_s": "velocity",
                    "density_kg_m3": "density",
                    "viscosity_pa_s": "viscosity",
                }.get(field, field): value,
            }
        )

    monkeypatch.setattr(router_module._calculator, "calculate_pressure_drop", poisoned)
    with pytest.raises(HTTPException) as raised:
        router_module.calculate_pressure_drop(_request())
    _assert_nonfinite_422(raised.value, field)


def test_finite_request_still_succeeds() -> None:
    response = router_module.calculate_pressure_drop(_request())
    assert response["status"] == "success"
    data = response["data"]
    assert data["pressure_drop_pa"] is not None
    assert data["velocity_m_s"] is not None
    assert data["reynolds_number"] is not None
