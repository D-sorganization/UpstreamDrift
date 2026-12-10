"""Fail-closed tests for non-finite baghouse outputs (Issue #16478, pair of Tools#6315)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from fastapi import HTTPException
from src.shared.python.calc_backend.contracts.baghouse import BaghouseRequest
from src.shared.python.calc_backend.routers.baghouse import calculate_baghouse

pytestmark = pytest.mark.unit

_OVERFLOW_INPUTS: dict[str, Any] = {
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


def test_baghouse_finite_request_succeeds() -> None:
    """A physical request still returns finite scalar and nested values."""
    request = BaghouseRequest(**{**_OVERFLOW_INPUTS, "gas_flow_kg_s": 5.0})
    response = calculate_baghouse(request)
    values = [
        value
        for key, value in response.model_dump().items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    for key in ("ash_stream_composition", "removal_efficiency"):
        values.extend(float(value) for value in getattr(response, key).values())
    assert values
    assert all(math.isfinite(value) for value in values)


def test_baghouse_overflowing_flow_fails_closed() -> None:
    """Finite inputs that overflow to inf are a 422, never a silent success."""
    with pytest.raises(HTTPException) as exc_info:
        calculate_baghouse(BaghouseRequest(**_OVERFLOW_INPUTS))
    assert exc_info.value.status_code == 422
    detail = exc_info.value.detail
    assert isinstance(detail, str)
    assert "Non-finite baghouse outputs" in detail
    assert "flow_acfm" in detail
    assert "flow_scfm" in detail
