"""Tool contracts over HTTP (Issue #17282 / Epic #17252)."""

from __future__ import annotations

import json
import subprocess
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
        "bunkershot3d": "BunkerShot3D Designer Workbench",
        "character_builder": "Character Builder",
        "momentum_visuals": "Momentum Visuals",
        "perturbation_analysis": "Perturbation Analysis",
        "putting_analytics": "Putting Analytics",
        "shadow_tracker": "Shadow Tracker",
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


@pytest.mark.parametrize(
    "tool_id",
    ["bunkershot3d", "character_builder", "shadow_tracker"],
)
def test_newly_registered_contracts_fetch_and_validate_defaults(
    client: TestClient, tool_id: str
) -> None:
    """Newly merged contracts are served and accept empty default submissions."""
    jsonschema = pytest.importorskip("jsonschema")
    fetched = client.get(f"{_URL}/{tool_id}")
    assert fetched.status_code == 200
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(fetched.json())

    validated = client.post(f"{_URL}/{tool_id}/validate", json={"inputs": {}})
    assert validated.status_code == 200
    body = validated.json()
    assert body["tool_id"] == tool_id
    assert body["schema_version"] == 1
    assert isinstance(body["input_digest"], str) and len(body["input_digest"]) == 64


def test_every_slider_has_a_default(client: TestClient) -> None:
    """The page always submits a slider's value: with no default, its minimum.

    An optional input shown as a slider would so override what it leaves alone.
    """
    for row in client.get(_URL).json():
        contract = client.get(f"{_URL}/{row['tool_id']}").json()
        properties = contract["input_schema"]["properties"]
        for name, hint in contract["ui_hints"]["fields"].items():
            if hint["control"] == "slider":
                default = properties[name].get("default")
                assert default is not None, (row["tool_id"], name)


def test_tool_contracts_route_imports_without_pyqt6_or_cv2() -> None:
    """Importing the API route registry must not pull in PyQt6 or cv2."""
    repo_root = Path(__file__).resolve().parents[3]
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        "class _Block:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname in ('PyQt6', 'cv2') or fullname.startswith(('PyQt6.', 'cv2.')):\n"
        "            raise ImportError(f'blocked {fullname}')\n"
        "sys.meta_path.insert(0, _Block())\n"
        f"root = Path({str(repo_root)!r}).resolve()\n"
        "sys.path.insert(0, str(root))\n"
        "from src.api.routes import tool_contracts as t\n"
        "ids = [row.tool_id for row in t.list_tool_contracts()]\n"
        "for expected in ('bunkershot3d', 'character_builder', 'shadow_tracker'):\n"
        "    if expected not in ids:\n"
        "        raise SystemExit(f'missing {expected} in {ids}')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
