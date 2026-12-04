"""Syngas-water must fail closed on unknown preset or method names (#16200).

Pairs D-sorganization/Tools#6238. An unknown ``composition_key`` used to
compute silently with the ``typical_syngas`` composition (the response never
echoes the preset), and an unknown ``method`` silently auto-selected a
vapor-pressure correlation.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.shared.python.sidekick.process_calculators.syngas_water_calculator import (
    SYNGAS_PRESETS,
)

pytestmark = pytest.mark.unit

_BASE: dict[str, Any] = {
    "temperature_c": 60.0,
    "pressure_bar": 20.0,
    "composition_key": "typical_syngas",
    "method": "auto",
}
_KNOWN_METHODS = ("auto", "antoine", "buck", "iapws", "magnus")


@pytest.fixture(scope="module")
def client() -> Any:
    """Return a test client over the calc_backend app."""
    from calc_backend.app import app

    return TestClient(app, raise_server_exceptions=False)


def test_router_composition_keys_match_engine_presets() -> None:
    from calc_backend.routers import syngas_water

    assert set(syngas_water.COMPOSITION_KEYS) == set(SYNGAS_PRESETS)
    assert set(syngas_water.METHODS) == set(_KNOWN_METHODS)


@pytest.mark.parametrize(
    ("field", "value"),
    [("composition_key", "biomass_syngsa"), ("method", "magnsu")],
)
def test_rest_rejects_unknown_name(client: Any, field: str, value: str) -> None:
    response = client.post("/api/calc/syngas-water", json={**_BASE, field: value})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "UNKNOWN_OPTION"
    assert detail["field"] == field
    assert value in detail["message"]


@pytest.mark.parametrize("key", sorted(SYNGAS_PRESETS))
def test_every_known_preset_still_succeeds(client: Any, key: str) -> None:
    response = client.post(
        "/api/calc/syngas-water", json={**_BASE, "composition_key": key}
    )
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("method", _KNOWN_METHODS)
def test_every_known_method_still_succeeds(client: Any, method: str) -> None:
    response = client.post("/api/calc/syngas-water", json={**_BASE, "method": method})
    assert response.status_code == 200, response.text
