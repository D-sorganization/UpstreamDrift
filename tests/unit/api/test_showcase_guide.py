"""Discovery and selection contracts for the Parkland Fairway guide (#17987)."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from src.shared.python.gui_capabilities import GuiSelectionState, get_default_registry
from src.shared.python.showcase.side_by_side_cli import build_showcase_layout

pytestmark = pytest.mark.unit
_BASE = "/api/v1/showcase"


@pytest.fixture(scope="module")
def client() -> TestClient:
    from src.api.routes.showcase_guide import router

    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    return TestClient(app)


def test_guide_mirrors_shared_registry_and_layout(client: TestClient) -> None:
    response = client.get(f"{_BASE}/guide")
    assert response.status_code == 200
    guide = response.json()
    assert guide["registry"] == get_default_registry().to_dict()
    assert guide["execution_available"] is False
    assert guide["input_extensions"] == [".c3d", ".rw3"]
    layout = guide["layout"]
    assert layout["panels"] == asdict(build_showcase_layout())["panels"]
    assert (layout["width"], layout["height"], layout["dark_theme"]) == (
        1920,
        1080,
        True,
    )
    defaults = asdict(GuiSelectionState())
    del defaults["registry"]
    assert guide["defaults"] == defaults
    assert (
        guide["defaults"]
        == client.post(f"{_BASE}/selection/validate", json={}).json()["selection"]
    )


def test_every_advertised_choice_round_trips_without_mutating_defaults(
    client: TestClient,
) -> None:
    guide = client.get(f"{_BASE}/guide").json()
    for field in guide["defaults"]:
        for option in guide["registry"][field + "s"]:
            value = option["value" if field == "tracer_style" else "id"]
            request = {field: value}
            response = client.post(f"{_BASE}/selection/validate", json=request)
            assert response.status_code == 200
            assert response.json()["selection"] == guide["defaults"] | request
            assert response.json()["execution_available"] is False
    assert client.get(f"{_BASE}/guide").json() == guide


@pytest.mark.parametrize(
    ("preset", "scale", "speed"),
    [
        ("baseline", 1.0, None),
        ("longer", 1.12, None),
        ("shorter", 0.88, None),
        ("125mph", 1.0, 125.0),
    ],
)
def test_resolves_variation_targets_only(
    client: TestClient, preset: str, scale: float, speed: float | None
) -> None:
    result = client.post(
        f"{_BASE}/selection/validate", json={"swing_variation_preset": preset}
    ).json()
    assert result["variation"]["arc_length_scale"] == scale
    assert result["variation"]["target_chs_mph"] == speed
    assert result["variation"]["id"] == preset


@pytest.mark.parametrize(
    "field",
    [
        "shaft_flex_preset",
        "tracer_style",
        "ball_position_preset",
        "showcase_export",
        "swing_variation_preset",
    ],
)
def test_unknown_id_fails_closed_without_echo(client: TestClient, field: str) -> None:
    response = client.post(f"{_BASE}/selection/validate", json={field: "unlisted"})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "unknown_value"
    assert "unlisted" not in response.text


@pytest.mark.parametrize(
    "invalid",
    [
        {"registry": {}},
        {"input_path": "example.c3d"},
        {"export": True},
        {"shaft_flex_preset": 4},
        {"tracer_style": None},
        {"ball_position_preset": True},
    ],
)
def test_rejects_coercion_and_undeclared_fields(
    client: TestClient, invalid: dict[str, object]
) -> None:
    assert client.post(f"{_BASE}/selection/validate", json=invalid).status_code == 422
