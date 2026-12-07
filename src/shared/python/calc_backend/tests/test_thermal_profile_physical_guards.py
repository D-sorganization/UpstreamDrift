"""Thermal-profile must fail closed on non-physical inputs (#16201).

Pairs D-sorganization/Tools#6239. Temperatures below absolute zero were
integrated as if valid, and an unknown ``power_profile`` silently behaved like
``constant``.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.unit

_BASE: dict[str, Any] = {
    "thermal_mass_j_per_k": 1000.0,
    "heat_loss_coeff_w_per_k": 10.0,
    "power_w": 500.0,
    "t_start_s": 0.0,
    "t_end_s": 100.0,
    "num_points": 11,
}


@pytest.fixture(scope="module")
def client() -> Any:
    """Return a test client over the calc_backend app."""
    from calc_backend.app import app

    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("field", "value", "needle"),
    [
        ("initial_temp_c", -300.0, "absolute zero"),
        ("ambient_temp_c", -273.16, "absolute zero"),
        ("power_profile", "lienar_ramp", "power_profile"),
    ],
)
def test_rest_rejects_non_physical(
    client: Any, field: str, value: Any, needle: str
) -> None:
    response = client.post("/api/calc/thermal-profile", json={**_BASE, field: value})
    assert response.status_code == 422
    assert needle in response.json()["detail"]


@pytest.mark.parametrize("profile", ["constant", "linear_ramp", "step"])
def test_known_profiles_succeed_at_absolute_zero(client: Any, profile: str) -> None:
    payload = {**_BASE, "power_profile": profile, "initial_temp_c": -273.15}
    response = client.post("/api/calc/thermal-profile", json=payload)
    assert response.status_code == 200, response.text
