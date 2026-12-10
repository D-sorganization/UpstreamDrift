"""Flare endpoint fails closed on non-finite solver outputs (#16455).

Pairs D-sorganization/Tools#6206 (PR 6313). Finite inputs that overflow
to ``inf`` inside the flare engine must return HTTP 422 naming the
non-finite fields, never HTTP 200 with JSON ``null`` values.
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.unit

PATH = "/api/calc/flare"
OVERFLOW_INPUTS = {
    "total_flow_kg_hr": 1e308,
    "gas_composition": {"CH4": 100.0},
    "temperature_k": 300.0,
    "pressure_bar": 1.0,
}


def test_normal_request_returns_finite_outputs() -> None:
    """A physical request still succeeds with finite design and zone values."""
    from calc_backend.app import app

    inputs = {**OVERFLOW_INPUTS, "total_flow_kg_hr": 1000.0}
    response = TestClient(app).post(PATH, json=inputs)
    assert response.status_code == 200, response.text
    payload = response.json()
    values = list(payload["design"].values())
    values += list(payload["radiation_zones"].values())
    values.append(payload["combustion_efficiency"])
    assert all(math.isfinite(value) for value in values), payload


def test_overflowing_flow_fails_closed() -> None:
    """Finite inputs that overflow to inf are a 422 naming the fields."""
    from calc_backend.app import app

    response = TestClient(app).post(PATH, json=OVERFLOW_INPUTS)
    assert response.status_code == 422, response.text
    detail = response.json().get("detail", "")
    assert "Non-finite flare outputs" in str(detail), response.text
