"""Split REST handlers must translate client-input rejections into 400s.

Ports the Tools #6695/#6694 regression tests to the UpstreamDrift tree:
inertia-from-mesh validates mass/density before loading the mesh, and
the generation endpoints return structured 400s instead of propagating
KeyError/ValueError out of the dispatcher.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from model_generation.api import APIResponse, ModelGenerationAPI

pytestmark = pytest.mark.unit

_ASCII_STL = b"solid mesh\nendsolid mesh\n"

_BASE_LINK = {
    "name": "base",
    "inertial": {
        "origin": {"xyz": "0 0 0", "rpy": "0 0 0"},
        "mass": {"value": "1.0"},
        "inertia": {
            "ixx": "0.1",
            "ixy": "0",
            "ixz": "0",
            "iyy": "0.1",
            "iyz": "0",
            "izz": "0.1",
        },
    },
}


def _api() -> ModelGenerationAPI:
    from model_generation.api import ModelGenerationAPI

    return ModelGenerationAPI()


def _post(path: str, body: dict) -> APIResponse:
    from model_generation.api import APIRequest, HTTPMethod

    request = APIRequest(method=HTTPMethod.POST, path=path, body=body)
    return _api().handle_request(request)  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("field", "value"),
    [("mass", -1.0), ("mass", 0.0), ("density", -1.0), ("density", 0.0)],
)
def test_mesh_upload_rejects_nonpositive_mass_or_density(
    monkeypatch: pytest.MonkeyPatch, field: str, value: float
) -> None:
    """Nonpositive mass/density returns 400 before the mesh loads (#6695)."""
    from model_generation.api import APIRequest, HTTPMethod

    loaded: list[object] = []

    def load(path: str | Path) -> object:
        loaded.append(path)
        raise AssertionError("mesh loader must not be called")

    monkeypatch.setitem(sys.modules, "trimesh", types.SimpleNamespace(load=load))
    request = APIRequest(
        method=HTTPMethod.POST,
        path="/api/v1/inertia/from-mesh",
        body={field: value, "filename": "mesh.stl"},
        files={"mesh": _ASCII_STL},
    )

    response = _api().inertia_from_mesh(request)  # type: ignore[attr-defined]

    assert response.status_code == 400
    assert field in response.body["error"]
    assert loaded == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"links": [{}]}, "Invalid link at index 0: missing required field 'name'"),
        (
            {"links": [_BASE_LINK], "joints": [{"name": "mount", "child": "base"}]},
            "Invalid joint at index 0: missing required field 'parent'",
        ),
        ({"links": "base"}, "'links' must be a list"),
        (
            {"links": [_BASE_LINK], "joints": ["mount"]},
            "Invalid joint at index 0: expected an object",
        ),
    ],
)
def test_malformed_graph_entries_are_client_errors(body: dict, message: str) -> None:
    """Rejected graph entries are structured 400s, not KeyErrors (#6694)."""
    result = _post("/api/v1/generate/from-params", body)

    assert result.status_code == 400  # type: ignore[attr-defined]
    assert result.body["error"] == message  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({"height": 0.0}, "height_m must be positive, got 0.0"),
        ({"mass": -1.0}, "mass_kg must be positive, got -1.0"),
    ],
)
def test_humanoid_parameter_rejections_are_client_errors(
    body: dict, detail: str
) -> None:
    """Builder preconditions surface as a 400 through the dispatcher (#6694)."""
    result = _post("/api/v1/generate/humanoid", body)

    assert result.status_code == 400  # type: ignore[attr-defined]
    assert result.body["error"] == f"Invalid generation parameters: {detail}"  # type: ignore[attr-defined]


def test_humanoid_non_numeric_parameters_are_client_errors() -> None:
    """Non-numeric height also answers a structured 400 (#6694)."""
    result = _post("/api/v1/generate/humanoid", {"height": "tall"})

    assert result.status_code == 400  # type: ignore[attr-defined]
    assert result.body["error"].startswith(  # type: ignore[attr-defined]
        "Invalid generation parameters: "
    )
