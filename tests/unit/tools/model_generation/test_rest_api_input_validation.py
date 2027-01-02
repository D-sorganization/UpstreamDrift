"""Document handlers accept inline XML content only, on every adapter."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from model_generation.api.rest_api_fastapi import FastAPIAdapter
from model_generation.api.rest_api_flask import FlaskAdapter
from model_generation.api.rest_api import ModelGenerationAPI

_URDF = '<robot name="marker_robot"><link name="base_link"/></robot>'
_MJCF = (
    '<mujoco model="marker_robot"><worldbody><body name="base">'
    '<geom type="sphere" size="0.1"/></body></worldbody></mujoco>'
)

Post = Callable[[str, dict[str, Any]], tuple[int, str]]

_CASES = [
    ("/api/v1/parse", _URDF, lambda value: {"content": value}),
    ("/api/v1/convert/urdf-to-mjcf", _URDF, lambda value: {"content": value}),
    ("/api/v1/convert/mjcf-to-urdf", _MJCF, lambda value: {"content": value}),
    ("/api/v1/editor/compose", _URDF, lambda value: {"sources": {"a": value}}),
]
_IDS = ["parse", "urdf-to-mjcf", "mjcf-to-urdf", "compose"]


def _flask_post(api: Any) -> Post:
    flask = pytest.importorskip("flask")
    app = flask.Flask(__name__)
    FlaskAdapter(api).register(app)
    client = app.test_client()

    def post(path: str, body: dict[str, Any]) -> tuple[int, str]:
        response = client.post(path, json=body)
        return response.status_code, response.get_data(as_text=True)

    return post


def _fastapi_post(api: Any) -> Post:
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    app = fastapi.FastAPI()
    FastAPIAdapter(api).register(app)
    client = testclient.TestClient(app)

    def post(path: str, body: dict[str, Any]) -> tuple[int, str]:
        response = client.post(path, json=body)
        return response.status_code, response.text

    return post


@pytest.fixture(params=[_flask_post, _fastapi_post], ids=["flask", "fastapi"])
def post(request: pytest.FixtureRequest) -> Post:
    return request.param(ModelGenerationAPI())


@pytest.mark.unit
@pytest.mark.parametrize(("route", "document", "body"), _CASES, ids=_IDS)
def test_inline_document_is_accepted(
    post: Post, route: str, document: str, body: Callable[[str], dict[str, Any]]
) -> None:
    status, _ = post(route, body(document))
    assert status == 200


@pytest.mark.unit
@pytest.mark.parametrize(("route", "document", "body"), _CASES, ids=_IDS)
def test_non_xml_string_is_treated_as_invalid_content(
    post: Post,
    tmp_path: Path,
    route: str,
    document: str,
    body: Callable[[str], dict[str, Any]],
) -> None:
    local = tmp_path / "local.xml"
    local.write_text(document, encoding="utf-8")

    status, text = post(route, body(str(local)))

    assert status in (400, 422)
    assert "marker_robot" not in text


@pytest.mark.unit
@pytest.mark.parametrize(("route", "document", "body"), _CASES, ids=_IDS)
def test_non_string_content_is_rejected(
    post: Post, route: str, document: str, body: Callable[[str], dict[str, Any]]
) -> None:
    status, _ = post(route, body(["not", "text"]))  # type: ignore[arg-type]
    assert status in (400, 422)
