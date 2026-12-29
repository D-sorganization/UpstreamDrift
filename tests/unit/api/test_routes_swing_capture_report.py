"""Capture report and comparison routes (#17825), one service with the CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("jsonschema")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api.routes import swing_report as route  # noqa: E402
from src.shared.python.reporting.swing_report.capture_cli import main  # noqa: E402
from src.shared.python.reporting.swing_report.capture_report import (  # noqa: E402
    capture_report,
)
from tests.shared.reporting.swing_report import _synthetic_swing as syn  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def swing() -> dict[str, Any]:
    return capture_report(syn.make_capture(), label="Before")


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(route.router)
    return TestClient(app)


def test_capture_route_normalises_a_swing(client: TestClient, swing) -> None:
    assert client.post("/swing-report/capture", json={"input": swing}).json() == swing
    bare = client.post("/swing-report/capture", json={"input": swing["manifest"]})
    assert bare.status_code == 200, bare.text
    assert bare.json()["curves"] is None


@pytest.mark.parametrize("kind", ["swing", "averaged"])
def test_compare_route_equals_the_command_line(
    client: TestClient, tmp_path: Path, swing, kind: str
) -> None:
    other = (
        syn.averaged_reference() if kind == "averaged" else {**swing, "label": "After"}
    )
    paths = [tmp_path / name for name in ("a.json", "b.json", "out.json")]
    paths[0].write_text(json.dumps(swing), encoding="utf-8")
    paths[1].write_text(json.dumps(other), encoding="utf-8")
    argv = [str(paths[0]), "--compare", str(paths[1]), "--out", str(paths[2])]
    assert main(argv) == 0
    body = {"baseline": swing, "comparison": other}
    response = client.post("/swing-report/compare", json=body)
    assert response.status_code == 200, response.text
    assert response.json() == json.loads(paths[2].read_text("utf-8"))


def test_routes_refuse_invalid_documents(client: TestClient, swing) -> None:
    average = syn.averaged_reference()
    for path, body in (
        ("capture", {"input": {}}),
        ("capture", {"input": average}),
        ("compare", {"baseline": swing, "comparison": {}}),
        ("compare", {"baseline": swing, "comparison": swing, "pairing": "tour"}),
        (
            "compare",
            {"baseline": swing, "comparison": average, "pairing": "shot_type"},
        ),
    ):
        assert client.post(f"/swing-report/{path}", json=body).status_code == 422


def test_routes_never_open_a_file_named_in_a_request(
    client: TestClient, tmp_path: Path
) -> None:
    """A capture declaration names a local file, so only the CLI accepts one."""
    declaration = {"kind": "capture", "source": str(tmp_path / "swing.c3d")}
    response = client.post("/swing-report/capture", json={"input": declaration})
    assert response.status_code == 422
    assert str(tmp_path) not in response.text


def test_portfolio_route_returns_the_page(client: TestClient, swing) -> None:
    from src.shared.python.reporting.swing_report.portfolio import build_portfolio

    document = syn.portfolio(swing, {**swing, "label": "After"})
    page = client.post("/swing-report/portfolio", json={"document": document})
    assert page.status_code == 200, page.text
    assert page.json() == build_portfolio(document)


def test_portfolio_route_refuses_files_and_invalid_documents(
    client: TestClient, tmp_path: Path, swing
) -> None:
    document = syn.portfolio(swing)
    document["reports"][0]["report"] = str(tmp_path / "before.json")
    body: dict[str, Any]
    valid = syn.portfolio(swing)
    for body in (
        {"document": document},
        {"document": {}},
        {"document": valid, "extra": 1},
    ):
        response = client.post("/swing-report/portfolio", json=body)
        assert response.status_code == 422
        assert str(tmp_path) not in response.text


def test_deeply_nested_documents_are_refused(client: TestClient, swing) -> None:
    nested = "[" * 100 + "]" * 100
    report = json.dumps(swing).replace(
        '"conventions": {', f'"conventions": {{"x": {nested}, ', 1
    )
    document = json.dumps(syn.portfolio(swing)).replace(json.dumps(swing), report)
    for name, body in (
        ("capture", f'{{"input": {report}}}'),
        ("compare", f'{{"baseline": {report}, "comparison": {report}}}'),
        ("portfolio", f'{{"document": {document}}}'),
    ):
        response = client.post(
            f"/swing-report/{name}",
            content=body,
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422, name
        assert "nested too deeply" in response.text, name


_PORTFOLIO = "/swing-report/portfolio"


def test_portfolio_http_contract(client: TestClient, swing: dict[str, Any]) -> None:
    doc = syn.portfolio(swing, {**swing, "label": "After"})
    doc["comparisons"][0]["pairing"] = []
    assert client.post(_PORTFOLIO, json={"document": doc}).status_code == 422


def test_portfolio_excessive_depth(client: TestClient) -> None:
    raw = b'{"document":{"reports":' + b"[" * 1500 + b"]" * 1500 + b"}}"
    response = client.post(
        _PORTFOLIO, content=raw, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


def test_portfolio_http_body_budget(
    client: TestClient, swing: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = json.dumps({"document": syn.portfolio(swing)}).encode()
    monkeypatch.setattr(route, "MAX_PORTFOLIO_BYTES", len(raw), raising=False)
    headers = {"Content-Type": "application/json"}
    assert client.post(_PORTFOLIO, content=raw, headers=headers).status_code == 200
    for content in (raw + b" ", iter([raw, b" "])):
        assert (
            client.post(_PORTFOLIO, content=content, headers=headers).status_code == 413
        )


@pytest.mark.parametrize(
    "normal", [[0, 0, 0], [True, 0, 0], [1, 0], [1e200] * 3, [float("nan"), 0, 1]]
)
def test_invalid_normal_is_refused_by_http(
    client: TestClient, swing: dict[str, Any], normal: list[float]
) -> None:
    doc = syn.portfolio(json.loads(json.dumps(swing)))
    doc["reports"][0]["report"]["manifest"]["conventions"]["plane"]["normal"] = normal
    response = client.post(
        _PORTFOLIO,
        content=json.dumps({"document": doc}),
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_portfolio_stops_reading_at_the_first_excess_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections.abc import AsyncIterator

    from httpx import ASGITransport, AsyncClient

    app = FastAPI()
    app.include_router(route.router)
    monkeypatch.setattr(route, "MAX_PORTFOLIO_BYTES", 4)

    async def chunks() -> AsyncIterator[bytes]:
        yield b"1234"
        yield b"5"
        pytest.fail("read beyond the first oversized chunk")

    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(_PORTFOLIO, content=chunks())
    assert response.status_code == 413
    schema = app.openapi()["paths"][_PORTFOLIO]["post"]["requestBody"]
    assert schema["content"]["application/json"]["schema"]["$ref"].endswith(
        "/SwingPortfolioRequest"
    )


def test_chunked_portfolio_respects_api_upload_limit(client: TestClient) -> None:
    from src.api.config import MAX_UPLOAD_SIZE_BYTES

    chunks = iter([b" " * MAX_UPLOAD_SIZE_BYTES, b"{}"])
    assert client.post(_PORTFOLIO, content=chunks).status_code == 413


@pytest.mark.parametrize(
    ("length", "status"),
    [("+2", 400), ("10485761", 413), ("9" * 5000, 413)],
    ids=["malformed", "over-limit", "over-integer-limit"],
)
def test_portfolio_rejects_invalid_declared_length(
    client: TestClient, length: str, status: int
) -> None:
    response = client.post(_PORTFOLIO, content=b"{}", headers={"Content-Length": length})
    assert response.status_code == status


def test_portfolio_does_not_echo_nonfinite_extra_fields(client: TestClient) -> None:
    response = client.post(
        _PORTFOLIO,
        content=b'{"document": {}, "extra": NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert "NaN" not in response.text
