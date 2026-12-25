"""Tool contracts over HTTP (Issue #17282 / Epic #17252)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api.routes import tool_contracts as route  # noqa: E402
from src.shared.python.tool_contract import ToolContract  # noqa: E402
from src.tools.swing_report_package.tool_contract import (  # noqa: E402
    swing_report_contract,
)

pytestmark = pytest.mark.unit

_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "schemas" / "tool-contract-v1.json"
_URL = "/api/v1/tool-contracts"


@pytest.fixture
def client() -> TestClient:
    """Serve only the tool contract routes, at the versioned prefix."""
    app = FastAPI()
    app.include_router(route.router, prefix="/api/v1")
    return TestClient(app)


def test_list_gives_id_title_and_version_of_each_contract(client: TestClient) -> None:
    response = client.get(_URL)
    assert response.status_code == 200
    row = {"tool_id": "swing_report_package", "title": "Swing Report Package"}
    assert response.json() == [row | {"schema_version": 1}]


def test_contract_is_served_whole_and_matches_the_schema(client: TestClient) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    response = client.get(f"{_URL}/swing_report_package")
    assert response.status_code == 200
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(response.json())
    assert ToolContract.model_validate(response.json()) == swing_report_contract()


def test_unknown_tool_is_404_and_named(client: TestClient) -> None:
    response = client.get(f"{_URL}/ghost")
    assert response.status_code == 404
    assert "'ghost'" in response.json()["detail"]
