from src.api.routes.actuator_controls import _get_actuator_info
from src.shared.python.engine_core.engine_manager import EngineManager
from src.shared.python.engine_core.mock_engine import MockPhysicsEngine


def test_get_actuator_info_no_engine() -> None:
    """No joints are made up when no engine is loaded."""
    assert _get_actuator_info(EngineManager()) == []


def test_get_actuator_info_with_engine() -> None:
    engine = MockPhysicsEngine(num_joints=2)
    engine_manager = EngineManager()
    engine_manager.active_physics_engine = engine  # type: ignore[assignment]

    acts = _get_actuator_info(engine_manager)
    assert [a.name for a in acts] == engine.get_joint_names()
    assert [a.index for a in acts] == [0, 1]
    assert acts[0].value == 0.0
    assert acts[0].min_value == -acts[0].max_value
