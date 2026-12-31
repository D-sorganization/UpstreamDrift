"""Shared Shot Lab request, result and HTTP boundary contracts (#18169)."""

from dataclasses import asdict

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.routes.shot_lab import router
from src.shared.python.physics.shot_lab import Scenario
from src.shared.python.physics.shot_presets import preset
from src.shared.python.physics.shot_sampling import Spreads
from src.tools.shot_pattern_analysis.shot_lab_preview import LabRequest, controls

pytestmark = pytest.mark.unit
ROOT = "/api/v1/tools/shot-lab"


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router, prefix="/api/v1")
    return TestClient(app)


def test_controls_cover_physics_dataclasses(client) -> None:
    schema = client.get(f"{ROOT}/controls").json()
    assert schema == controls().model_dump(mode="json")
    keys = set(asdict(Scenario())) - {"left"}
    assert {field["key"] for field in schema["fields"]} == keys
    assert schema["spreads"] == asdict(Spreads())
    assert set(schema["presets"]) == {
        "custom",
        "neutral",
        "draw",
        "fade",
        "high",
        "low",
    }
    for name, values in schema["presets"].items():
        assert set(values) == keys
        assert Scenario(**values) == (Scenario() if name == "custom" else preset(name))


@pytest.mark.parametrize(
    "changes",
    [
        {"count": 0},
        {"count": 1001},
        {"seed": True},
        {"seed": 1.2},
        {"seed": -1},
        {"preset": "slice"},
        {"left": 1},
        {"values": {"grip_gain": 0.5}},
        {"values": {"ball_mm": 76}},
        {"spreads": {"aim_deg": -1}},
        {"values": {"left": True}},
        {"spreads": {"speed_mps": 1}},
        {"extra": True},
    ],
)
def test_reject_invalid_before_simulation(client, changes) -> None:
    payload = LabRequest().model_dump()
    for key, value in changes.items():
        if isinstance(value, dict):
            payload[key].update(value)
        else:
            payload[key] = value
    assert client.post(f"{ROOT}/preview", json=payload).status_code == 422


def test_preset_defaults_and_custom_edits() -> None:
    assert LabRequest(preset="draw", left=True).scenario() == preset("draw", left=True)
    edited = controls().presets["fade"] | {"grip_gain": 0.25}
    assert LabRequest(preset="fade", values=edited).scenario().grip_gain == 0.25
    assert LabRequest().scenario() == Scenario()


@pytest.mark.parametrize(
    ("values", "contact"),
    [
        ({"clearance_mm": -1}, "ground"),
        ({"strike_toe_mm": 60}, "miss"),
    ],
)
def test_lost_contacts_remain_visible(client, values, contact) -> None:
    payload = LabRequest(count=3, setup=False, residual=False).model_dump()
    payload["values"].update(values)
    response = client.post(f"{ROOT}/preview", json=payload)
    assert response.status_code == 200
    result = response.json()
    group = result["groups"][-1]
    assert group["flights"] == [None] * 3
    assert group["delivery"]["status"] == contact
    assert f"{contact.title()} 3" in group["summary"]
    assert "0/3" in group["summary"]
    assert "Small Sample" in group["summary"]
    assert "No valid flight" in group["summary"]


def test_missing_native_wheel_leaves_controls_available(client, monkeypatch) -> None:
    from src.shared.python.physics import rust_kernel

    monkeypatch.setattr(rust_kernel, "_RUST_AVAILABLE", False)
    assert client.get(f"{ROOT}/controls").status_code == 200
    response = client.post(f"{ROOT}/preview", json={"count": 1})
    assert response.status_code == 503
    assert "upstream_physics" in response.json()["detail"]


def test_same_seed_replays_both_sources_and_miss_denominator(client) -> None:
    payload = LabRequest(
        preset="draw", seed=71, count=8, spreads=Spreads(strike_toe_mm=50)
    ).model_dump()

    def run(seed: int):
        result = client.post(f"{ROOT}/preview", json=payload | {"seed": seed})
        assert result.status_code == 200
        return result.json()["groups"]

    groups = run(71)
    assert groups == run(71)
    assert groups != run(72)
    assert [f is None for f in groups[-1]["flights"]] == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert "7/8 valid" in groups[-1]["summary"]
    assert "Retention" in groups[-1]["summary"]
