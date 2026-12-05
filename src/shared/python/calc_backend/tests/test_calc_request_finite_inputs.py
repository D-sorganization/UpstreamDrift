"""Calculator requests reject NaN and Infinity and fail closed (#16202).

Pairs D-sorganization/Tools#6237. Pydantic's ``gt``/``ge`` bounds accept
``inf``, and an unbounded ``float`` accepts ``nan``, so calculators answered
such inputs with non-finite results. FastAPI's default 422 handler also echoes
the rejected ``inf`` input, which ``JSONResponse`` cannot serialize, so a
rejected request came back as HTTP 500.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

pytestmark = pytest.mark.unit

NON_FINITE = (math.nan, math.inf, -math.inf)

_THERMAL = {
    "thermal_mass_j_per_k": 1000.0,
    "heat_loss_coeff_w_per_k": 10.0,
    "power_w": 500.0,
    "t_start_s": 0.0,
    "t_end_s": 100.0,
    "num_points": 11,
}
_PRESSURE_DROP = {
    "pipe_diameter_m": 0.1,
    "pipe_length_m": 100.0,
    "roughness_m": 0.000045,
    "flow_rate_kg_s": 1.0,
    "temperature_k": 300.0,
    "pressure_pa": 101325.0,
    "molecular_weight_kg_mol": 0.029,
}
_FLOW_RATE = {"value": 1.0, "from_unit": "kg/s", "to_unit": "lb/s", "category": "mass"}
_SYNGAS = {"temperature_c": 60.0, "pressure_bar": 20.0}

_REST_CASES = [
    ("/api/calc/thermal-profile", _THERMAL, "power_w"),
    ("/api/calc/thermal-profile", _THERMAL, "t_end_s"),
    ("/api/calc/pressure-drop", _PRESSURE_DROP, "flow_rate_kg_s"),
    ("/api/calc/pressure-drop", _PRESSURE_DROP, "pipe_diameter_m"),
    ("/api/calc/pressure-drop-v2", _PRESSURE_DROP, "flow_rate_kg_s"),
    ("/api/calc/flow-rate", _FLOW_RATE, "value"),
    ("/api/calc/syngas-water", _SYNGAS, "pressure_bar"),
]


def _request_models() -> dict[str, type[BaseModel]]:
    """Return the request model of every registered calculator, by id.

    The registry is the set of calculators reachable over REST, the same scope
    Tools#6237 enforces; unmounted contracts are out of scope.
    """
    from calc_backend.app import app  # noqa: F401  # importing app wires the registry
    from calc_backend.registry.store import CALCULATOR_REGISTRY

    return {
        calculator_id: entry.spec.request_model
        for calculator_id, entry in CALCULATOR_REGISTRY.items()
    }


@pytest.fixture(scope="module")
def client() -> Any:
    """TestClient that returns 5xx responses instead of raising."""
    from calc_backend.app import app

    return TestClient(app, raise_server_exceptions=False)


def test_request_models_are_discovered() -> None:
    assert {"thermal-profile", "pressure-drop", "syngas-water"} <= set(
        _request_models()
    )


def test_pressure_drop_v2_is_mounted_and_registered() -> None:
    """Tools#6159 companion: the shadowed v2 router is on the app and registry."""
    from calc_backend.app import CALCULATOR_ROUTERS
    from calc_backend.registry.store import CALCULATOR_REGISTRY

    prefixes = {router.prefix for router in CALCULATOR_ROUTERS}
    assert "/api/calc/pressure-drop-v2" in prefixes
    assert "pressure-drop-v2" in CALCULATOR_REGISTRY
    assert "pressure-drop-v2-validate" in CALCULATOR_REGISTRY


def test_pressure_drop_v2_error_envelope_fails_the_registry_call() -> None:
    """An HTTP 200 error envelope must not count as a successful registry run."""
    from calc_backend.contracts.pressure_drop_v2 import PressureDropRequestV2
    from calc_backend.registry.store import CALCULATOR_REGISTRY

    request = PressureDropRequestV2(
        pipe_diameter_m=0.1,
        pipe_length_m=10.0,
        flow_rate_kg_s=1e300,
        temperature_k=300.0,
        pressure_pa=101325.0,
        molecular_weight_kg_mol=0.029,
    )
    with pytest.raises(ValueError):
        CALCULATOR_REGISTRY["pressure-drop-v2"].spec.fn(request)


def test_every_request_model_rejects_non_finite_floats() -> None:
    permissive = sorted(
        calculator_id
        for calculator_id, model in _request_models().items()
        if model.model_config.get("allow_inf_nan") is not False
    )
    assert permissive == []


@pytest.mark.parametrize(("path", "payload", "field"), _REST_CASES)
@pytest.mark.parametrize("bad", NON_FINITE, ids=["nan", "inf", "-inf"])
def test_rest_rejects_non_finite_with_json_safe_422(
    client: Any, path: str, payload: dict[str, Any], field: str, bad: float
) -> None:
    # json.dumps emits the non-standard NaN/Infinity tokens, as a lenient
    # client would; the server parses them, so validation must reject them and
    # the 422 body must still serialize.
    response = client.post(
        path,
        content=json.dumps({**payload, field: bad}),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422, response.text
    errors = response.json()["detail"]
    rejected = [error for error in errors if error["loc"][-1] == field]
    assert rejected and rejected[0]["input"] == str(bad), errors


@pytest.mark.parametrize(("path", "payload"), [(p, b) for p, b, _ in _REST_CASES])
def test_finite_requests_still_succeed(
    client: Any, path: str, payload: dict[str, Any]
) -> None:
    response = client.post(path, json=payload)
    assert response.status_code == 200, response.text
