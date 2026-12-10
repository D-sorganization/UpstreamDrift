"""Baghouse REST fail-closed contract for non-finite outputs (#16478).

Pairs ``D-sorganization/Tools#6315`` (#6206): a finite request can overflow
inside the engine and Pydantic then serializes ``inf``/``nan`` as JSON
``null``, so the endpoint must answer HTTP 422 naming the offending scalar
or nested ``ash_stream_composition``/``removal_efficiency`` field instead
of HTTP 200 without numbers.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

pytestmark = pytest.mark.unit

PATH = "/api/calc/baghouse"
OVERFLOW_INPUTS: dict[str, Any] = {
    "gas_flow_kg_s": 1e308,
    "inlet_temp_k": 500.0,
    "pressure_pa": 101325.0,
    "composition": {"N2": 0.7, "CO2": 0.15, "H2O": 0.1, "CO": 0.05},
    "solid_carbon_in_kg_hr": 50.0,
    "ash_in_kg_hr": 20.0,
    "carbon_removal_efficiency": 0.99,
    "ash_removal_efficiency": 0.999,
    "heat_loss_w": 5000.0,
    "drum_volume_m3": 2.0,
    "solid_density_kg_m3": 500.0,
    "bag_area_ft2": 5000.0,
}


@pytest.fixture(scope="module")
def client() -> Any:
    from calc_backend.app import app

    return TestClient(app)


def _scalar_values(payload: dict[str, Any]) -> list[float]:
    values = [
        float(value)
        for value in payload.values()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    for key in ("ash_stream_composition", "removal_efficiency"):
        nested = payload.get(key) or {}
        values.extend(float(value) for value in nested.values())
    return values


def test_normal_request_returns_finite_outputs(client: Any) -> None:
    """A physical request still succeeds with finite scalar and nested values."""
    inputs = {**OVERFLOW_INPUTS, "gas_flow_kg_s": 5.0}
    response = client.post(PATH, json=inputs)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert _scalar_values(payload)
    assert all(math.isfinite(value) for value in _scalar_values(payload)), payload


def test_overflowing_flow_fails_closed(client: Any) -> None:
    """Finite inputs that overflow to inf are a 422 naming the field."""
    response = client.post(PATH, json=OVERFLOW_INPUTS)
    assert response.status_code == 422, response.text
    detail = str(response.json().get("detail", ""))
    assert "Non-finite baghouse outputs" in detail, detail


def _fake_result(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "carbon_removed_rate": 49.5,
        "ash_removed_rate": 19.98,
        "total_solids_removed_rate": 69.48,
        "drum_fill_time_hours": 10.0,
        "drum_fill_time_days": 0.4167,
        "carbon_only_fill_time_hours": 14.0,
        "ash_only_fill_time_hours": 35.0,
        "clean_gas_flow_rate": 18000.0,
        "flow_acfm": 2000.0,
        "flow_scfm": 1800.0,
        "air_to_cloth_ratio": 0.4,
        "outlet_temperature_c": 227.0,
        "ash_stream_composition": {"C": 0.71, "ash": 0.29},
        "removal_efficiency": {"carbon": 0.99, "ash": 0.999},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"flow_acfm": math.inf}, "flow_acfm"),
        ({"outlet_temperature_c": math.nan}, "outlet_temperature_c"),
        (
            {"ash_stream_composition": {"C": math.inf, "ash": 0.29}},
            "ash_stream_composition.C",
        ),
        (
            {"removal_efficiency": {"carbon": 0.99, "ash": -math.inf}},
            "removal_efficiency.ash",
        ),
    ],
)
def test_non_finite_output_fails_closed_naming_field(
    overrides: dict[str, Any], field: str
) -> None:
    """Precondition: engine returns a non-finite value.

    Postcondition: the handler raises HTTP 422 naming ``field``.
    """
    from calc_backend.contracts.baghouse import BaghouseRequest
    from calc_backend.routers.baghouse import calculate_baghouse

    request = BaghouseRequest(
        gas_flow_kg_s=1.0,
        inlet_temp_k=500.0,
        pressure_pa=101325.0,
        composition={"N2": 0.85, "CO2": 0.15},
        solid_carbon_in_kg_hr=50.0,
        ash_in_kg_hr=20.0,
    )
    mock_calc = MagicMock()
    mock_calc.calculate.return_value = _fake_result(**overrides)

    with patch(
        "shared.python.sidekick.process_calculators.BaghouseCalculator",
        return_value=mock_calc,
    ):
        with pytest.raises(HTTPException) as exc_info:
            calculate_baghouse(request)

    assert exc_info.value.status_code == 422
    assert field in str(exc_info.value.detail)
    assert "Non-finite baghouse outputs" in str(exc_info.value.detail)
