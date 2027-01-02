"""Registered contract inputs must reach their real HTTP handlers (#17523)."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jsonschema")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from jsonschema import Draft202012Validator  # noqa: E402

from src.api.routes import tool_contract_runs as runs  # noqa: E402
from src.api.routes import tool_contracts as route  # noqa: E402
from src.shared.python.tool_contract import ToolContract  # noqa: E402
from tests.unit.tool_contract.test_contract_backend_route_parity import (  # noqa: E402
    _CLAIMS,
    _fronting_routes,
    _help_faults,
    _properties,
    _required,
)
from tests.unit.tool_contract.test_contract_route_parity import _sample  # noqa: E402

pytestmark = pytest.mark.unit

# Runners with no route of their own: the generic run route is their only one.
_RUN_ONLY = {"momentum_visuals"}


def test_every_registered_runner_has_a_checked_request_model() -> None:
    missing = set(runs._RUNNER_REGISTRY.tools()) - set(_CLAIMS) - _RUN_ONLY
    assert not missing, (
        f"registered runners without backend route checks: {sorted(missing)}"
    )


def test_run_only_preflight_accepts_the_contract_defaults() -> None:
    for tool_id in _RUN_ONLY:
        contract = route._REGISTRY.get(tool_id)
        validated = runs._validate_run_inputs(contract, {})
        parsed = runs._PREFLIGHT[tool_id](validated)
        assert parsed.model_dump() == validated, f"{tool_id}: defaults differ"


def test_study_preflight_uses_the_route_body() -> None:
    tool_id = "perturbation_analysis"
    contract, model = _CLAIMS[tool_id]
    assert tool_id in runs._RUNNER_REGISTRY.tools()
    assert any(
        r.path == "/analysis/cross-engine" for r in _fronting_routes(tool_id, model)
    ), f"{tool_id}: missing cross-engine study POST"
    validated = runs._validate_run_inputs(contract, {})
    parsed = runs._PREFLIGHT[tool_id](validated)
    assert type(parsed) is model, f"{tool_id}: runner and route request models differ"
    assert parsed == model(), f"{tool_id}: runner and route defaults differ"


@pytest.fixture(scope="module")
def validation_client() -> TestClient:
    app = FastAPI()
    app.include_router(route.router)
    return TestClient(app)


def _accepted(
    client: TestClient, tool_id: str, inputs: dict[str, Any]
) -> dict[str, Any]:
    response = client.post(
        f"/tool-contracts/{tool_id}/validate", json={"inputs": inputs}
    )
    assert response.status_code == 200, f"{tool_id}: {response.text}"
    body = response.json()
    assert body["tool_id"] == tool_id
    return body["inputs"]


def _refused(
    client: TestClient, tool_id: str, inputs: dict[str, Any], field: str
) -> None:
    response = client.post(
        f"/tool-contracts/{tool_id}/validate", json={"inputs": inputs}
    )
    assert response.status_code == 422, f"{tool_id}: expected rejection for {field}"
    detail = response.json()["detail"]
    assert detail["code"] == "invalid_tool_inputs", f"{tool_id}: {detail}"
    assert field in {err["field"] for err in detail["errors"]}, (
        f"{tool_id}: {field} missing from {detail}"
    )


@pytest.mark.parametrize(
    "contract", route._REGISTRY.contracts(), ids=lambda c: c.tool_id
)
def test_registered_inputs_reach_validation_route(
    contract: ToolContract, validation_client: TestClient
) -> None:
    """Exercise the actual HTTP envelope, including tools with no execution endpoint."""
    tool_id = contract.tool_id
    schema = contract.input_schema
    props = _properties(schema)
    defaults = {n: p["default"] for n, p in props.items() if "default" in p}
    sample = {}
    for name, prop in props.items():
        value, errors = _sample(prop)
        assert not errors, f"{tool_id}: {name}: {errors[0]}"
        sample[name] = value
        hint = contract.ui_hints.fields.get(name)
        if hint and hint.help:
            faults = _help_faults(name, hint.help, prop)
            assert not faults, f"{tool_id}: {faults[0]}"

    required = _required(schema) - defaults.keys()
    minimal = {name: sample[name] for name in required}
    assert _accepted(validation_client, tool_id, minimal) == defaults | minimal, tool_id
    assert _accepted(validation_client, tool_id, sample) == sample, tool_id
    for name in sorted(required):
        partial = minimal.copy()
        del partial[name]
        _refused(validation_client, tool_id, partial, name)
    probes: tuple[Any, ...] = ({}, [], False, "bad", 0, None)
    for name, prop in props.items():
        validator = Draft202012Validator(prop)
        for wrong in probes:
            if not validator.is_valid(wrong):
                _refused(validation_client, tool_id, minimal | {name: wrong}, name)
                break
        else:
            pytest.fail(f"{tool_id}: no rejection probe for {name}")
    _refused(validation_client, tool_id, minimal | {"__unknown__": 1}, "__unknown__")


@pytest.mark.parametrize(
    ("field", "invalid", "valid"),
    [
        ("n_shots", 1, 2),
        ("seed", -1, 0),
        ("loft_deg", 0, 1),
        ("loft_deg", 45, 44),
        ("attack_angle_deg", -30, -29),
        ("attack_angle_deg", 30, 29),
        ("clubhead_mass_kg", 0, 0.2),
    ],
)
def test_shot_pattern_documented_limits_match_core_and_http(
    validation_client: TestClient, field: str, invalid: float, valid: float
) -> None:
    from src.tools.shot_pattern_analysis.core import AnalysisConfig

    tool_id = "shot_pattern_analysis"
    bad: dict[str, Any] = {field: invalid}
    good: dict[str, Any] = {field: valid}
    with pytest.raises(ValueError):
        AnalysisConfig(**bad)
    _refused(validation_client, tool_id, bad, field)
    assert _accepted(validation_client, tool_id, good)[field] == getattr(
        AnalysisConfig(**good), field
    )
