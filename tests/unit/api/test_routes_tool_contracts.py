"""Tool contracts over HTTP (Issue #17282 / Epic #17252)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api.routes import tool_contracts as route  # noqa: E402
from src.api.routes.cross_engine_tool_contract import (  # noqa: E402
    perturbation_contract,
)
from src.shared.python.tool_contract import ToolContract, input_digest  # noqa: E402
from src.tools.putting_analytics_gui.tool_contract import (  # noqa: E402
    putting_analytics_contract,
)
from src.tools.swing_report_package.tool_contract import (  # noqa: E402
    swing_report_contract,
)

pytestmark = pytest.mark.unit

_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schemas" / "tool-contract-v1.json"
_URL = "/api/v1/tool-contracts"
_VALIDATE = f"{_URL}/swing_report_package/validate"
_INPUTS = {"bundle": "swing.npz", "out": "package", "checked": ["case_total"]}


@pytest.fixture
def client() -> TestClient:
    """Serve only the tool contract routes, at the versioned prefix."""
    app = FastAPI()
    app.include_router(route.router, prefix="/api/v1")
    return TestClient(app)


def test_list_gives_id_title_and_version_of_each_contract(client: TestClient) -> None:
    response = client.get(_URL)
    assert response.status_code == 200
    titles = {
        "perturbation_analysis": "Perturbation Analysis",
        "putting_analytics": "Putting Analytics",
        "shot_pattern_analysis": "Shot Pattern Analysis",
        "swing_report_package": "Swing Report Package",
    }
    assert response.json() == [
        {"tool_id": tool_id, "title": title, "schema_version": 1}
        for tool_id, title in titles.items()
    ]


@pytest.mark.parametrize(
    "contract",
    [perturbation_contract(), putting_analytics_contract(), swing_report_contract()],
    ids=lambda contract: contract.tool_id,
)
def test_contract_is_served_whole_and_matches_the_schema(
    client: TestClient, contract: ToolContract
) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    response = client.get(f"{_URL}/{contract.tool_id}")
    assert response.status_code == 200
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(response.json())
    assert ToolContract.model_validate(response.json()) == contract


def test_unknown_tool_is_404_and_named(client: TestClient) -> None:
    response = client.get(f"{_URL}/ghost")
    assert response.status_code == 404
    assert "'ghost'" in response.json()["detail"]


def test_valid_inputs_come_back_normalised_with_their_digest(
    client: TestClient,
) -> None:
    pytest.importorskip("jsonschema")
    response = client.post(_VALIDATE, json={"inputs": _INPUTS})
    assert response.status_code == 200
    filled = _INPUTS | {"package": "default", "swing": "swing", "club": "Driver"}
    assert response.json() == {
        "tool_id": "swing_report_package",
        "schema_version": 1,
        "inputs": filled,
        "input_digest": input_digest(swing_report_contract(), filled),
    }


def test_invalid_inputs_are_422_with_every_error(client: TestClient) -> None:
    pytest.importorskip("jsonschema")
    values = _INPUTS | {"ghost": 1, "package": "nope"}
    response = client.post(_VALIDATE, json={"inputs": values})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert set(detail) == {"code", "errors"}
    assert detail["code"] == "invalid_tool_inputs"
    assert [set(error) for error in detail["errors"]] == [{"field", "message"}] * 2
    assert [error["field"] for error in detail["errors"]] == ["package", "ghost"]
    assert "'nope'" in detail["errors"][0]["message"]


def test_omitted_inputs_are_validated_as_empty(client: TestClient) -> None:
    pytest.importorskip("jsonschema")
    response = client.post(_VALIDATE, json={})
    assert response.status_code == 422
    fields = [error["field"] for error in response.json()["detail"]["errors"]]
    assert fields == ["bundle", "out", "checked"]


@pytest.mark.parametrize("body", [{"inputs": _INPUTS, "run": True}, {"inputs": []}])
def test_a_malformed_body_is_refused(client: TestClient, body: Any) -> None:
    response = client.post(_VALIDATE, json=body)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_validating_an_unknown_tool_is_404(client: TestClient) -> None:
    response = client.post(f"{_URL}/ghost/validate", json={"inputs": {}})
    assert response.status_code == 404
    assert response.json() == client.get(f"{_URL}/ghost").json()


def test_a_runtime_without_jsonschema_answers_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    response = client.post(_VALIDATE, json={"inputs": _INPUTS})
    assert response.status_code == 503
    assert "unavailable in this runtime" in response.json()["detail"]
