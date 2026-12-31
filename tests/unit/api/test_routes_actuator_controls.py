"""The actuator controls route against the real manager and engine interface."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import get_engine_manager, get_logger
from src.api.routes.actuator_controls import router
from src.api.routes.physics import clear_physics_caches
from src.shared.python.engine_core.engine_manager import EngineManager
from src.shared.python.engine_core.mock_engine import MockPhysicsEngine

pytestmark = pytest.mark.unit

PANEL = "/simulation/actuators"


class _RefusingEngine(MockPhysicsEngine):
    """An engine whose control vector is shorter than its joint list."""

    def set_control(self, torques: list[float] | np.ndarray) -> None:
        raise ValueError(f"Control vector size mismatch: got {len(torques)}")


@pytest.fixture(autouse=True)
def fresh_control_interfaces() -> Iterator[None]:
    clear_physics_caches()
    yield
    clear_physics_caches()


def _client(engine: Any) -> TestClient:
    manager = EngineManager()
    manager.active_physics_engine = engine
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_engine_manager] = lambda: manager
    app.dependency_overrides[get_logger] = lambda: None
    return TestClient(app)


@pytest.fixture
def engine() -> MockPhysicsEngine:
    return MockPhysicsEngine(num_joints=3)


@pytest.fixture
def client(engine: MockPhysicsEngine) -> TestClient:
    return _client(engine)


def _command(index: int, value: float, **extra: Any) -> dict[str, Any]:
    return {"actuator_index": index, "value": value, **extra}


def test_the_panel_lists_the_joints_of_the_loaded_engine(
    client: TestClient, engine: MockPhysicsEngine
) -> None:
    panel = client.get(PANEL).json()
    assert [a["name"] for a in panel["actuators"]] == engine.get_joint_names()
    assert panel["n_actuators"] == 3
    assert panel["engine_name"] == "MockPhysicsEngine"
    assert panel["available_control_types"] == ["constant"]


def test_the_panel_is_empty_without_an_engine() -> None:
    panel = _client(None).get(PANEL).json()
    assert (panel["n_actuators"], panel["actuators"]) == (0, [])
    assert panel["engine_name"] == "none"


def test_a_command_reaches_the_engine_and_keeps_the_other_joints(
    client: TestClient, engine: MockPhysicsEngine
) -> None:
    assert client.post(PANEL, json=_command(0, 0.5)).status_code == 200
    reply = client.post(PANEL, json=_command(1, 1.5))
    assert reply.json()["status"] == "ok"
    assert reply.json()["applied_value"] == 1.5
    np.testing.assert_allclose(engine.get_applied_control(), [0.5, 1.5, 0.0])
    values = [a["value"] for a in client.get(PANEL).json()["actuators"]]
    assert values == [0.5, 1.5, 0.0]


def test_a_command_beyond_the_limit_is_clamped(
    client: TestClient, engine: MockPhysicsEngine
) -> None:
    limit = client.get(PANEL).json()["actuators"][0]["max_value"]
    reply = client.post(PANEL, json=_command(0, limit + 1.0)).json()
    assert (reply["applied_value"], reply["clamped"]) == (limit, True)
    assert engine.get_applied_control()[0] == limit


def test_a_command_without_an_engine_is_refused() -> None:
    client = _client(None)
    assert client.post(PANEL, json=_command(0, 0.5)).status_code == 400
    batch = {"commands": [_command(0, 0.5)]}
    assert client.post(f"{PANEL}/batch", json=batch).status_code == 400


def test_an_unknown_joint_is_refused(client: TestClient) -> None:
    assert client.post(PANEL, json=_command(3, 0.0)).status_code == 400


@pytest.mark.parametrize("control_type", ["polynomial", "pd_gains", "trajectory"])
def test_a_control_type_nothing_carries_out_is_refused(
    client: TestClient, engine: MockPhysicsEngine, control_type: str
) -> None:
    client.post(PANEL, json=_command(0, 0.5))
    reply = client.post(PANEL, json=_command(0, 2.0, control_type=control_type))
    assert reply.status_code == 501
    assert control_type in reply.json()["detail"]
    np.testing.assert_allclose(engine.get_applied_control(), [0.5, 0.0, 0.0])


def test_a_command_the_engine_refuses_is_not_recorded() -> None:
    client = _client(_RefusingEngine(num_joints=2))
    reply = client.post(PANEL, json=_command(0, 0.5))
    assert reply.status_code == 400
    assert "size mismatch" in reply.json()["detail"]
    assert client.get(PANEL).json()["actuators"][0]["value"] == 0.0


def test_a_batch_reports_each_command(
    client: TestClient, engine: MockPhysicsEngine
) -> None:
    commands = [
        _command(0, 0.5),
        _command(9, 1.0),
        _command(1, 2.0, control_type="trajectory"),
        _command(2, -3.0),
    ]
    replies = client.post(f"{PANEL}/batch", json={"commands": commands}).json()
    statuses = [reply["status"].split(":")[0] for reply in replies]
    assert statuses == ["ok", "error", "error", "ok"]
    np.testing.assert_allclose(engine.get_applied_control(), [0.5, 0.0, -3.0])
