"""The actuator route against the manager and engine interface the server uses."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi import HTTPException  # noqa: E402

from src.api.models.requests import ActuatorCommandRequest  # noqa: E402
from src.api.routes.actuator_controls import (  # noqa: E402
    get_actuator_panel,
    send_actuator_command,
)
from src.shared.python.engine_core.engine_manager import EngineManager  # noqa: E402
from src.shared.python.engine_core.mock_engine import MockPhysicsEngine  # noqa: E402

pytestmark = pytest.mark.unit


def _manager(engine: Any) -> EngineManager:
    manager = EngineManager()
    manager.active_physics_engine = engine
    return manager


def test_the_panel_lists_the_loaded_engines_joints() -> None:
    engine = MockPhysicsEngine(num_joints=3)
    panel = asyncio.run(get_actuator_panel(_manager(engine), None))
    assert [a.name for a in panel.actuators] == engine.get_joint_names()


def test_a_command_reaches_the_loaded_engine_and_keeps_the_others() -> None:
    engine = MockPhysicsEngine(num_joints=3)
    engine.set_control(np.array([0.5, 0.0, 0.25]))
    command = ActuatorCommandRequest(
        actuator_index=1, value=1.5, control_type="constant", parameters={}
    )
    reply = asyncio.run(send_actuator_command(command, _manager(engine), None))
    assert reply.status == "ok"
    np.testing.assert_allclose(engine.get_applied_control(), [0.5, 1.5, 0.25])


def test_a_command_without_an_engine_is_not_reported_as_applied() -> None:
    command = ActuatorCommandRequest(
        actuator_index=1, value=1.5, control_type="constant", parameters={}
    )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(send_actuator_command(command, _manager(None), None))
    assert exc.value.status_code == 400


def test_the_control_type_and_its_parameters_matter() -> None:
    """A type the route cannot carry out must not be reported as applied."""
    engine = MockPhysicsEngine(num_joints=3)
    command = ActuatorCommandRequest(
        actuator_index=1, value=1.5, control_type="pd_gains", parameters={"kp": 3.0}
    )
    before = engine.get_applied_control()
    with pytest.raises(HTTPException) as exc:
        asyncio.run(send_actuator_command(command, _manager(engine), None))
    assert exc.value.status_code == 501
    np.testing.assert_array_equal(engine.get_applied_control(), before)
