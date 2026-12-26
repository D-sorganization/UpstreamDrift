"""Per-actuator control routes.

Provides endpoints for querying actuator state and holding a constant torque on
single joints of the loaded engine. Commands go through the control interface
that ``/simulation/control/actuators`` uses, so both see the same torques.

The other control types of ``ActuatorCommandRequest`` (polynomial, PD gains,
trajectory) are refused: nothing evaluates them while a simulation runs.

See issue #1198

All dependencies are injected via FastAPI's Depends() mechanism.
No module-level mutable state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, Depends, HTTPException

from src.shared.python.core.contracts import precondition

from ..dependencies import get_engine_manager, get_logger
from ..models.requests import (
    ActuatorBatchCommandRequest,
    ActuatorCommandRequest,
)
from ..models.responses import (
    ActuatorCommandResponse,
    ActuatorInfo,
    ActuatorPanelResponse,
)
from .physics import _get_control_interface

if TYPE_CHECKING:
    from src.shared.python.control_interface import ControlInterface
    from src.shared.python.engine_core.engine_manager import EngineManager

router = APIRouter()

#: The control types this route carries out.
SUPPORTED_CONTROL_TYPES = ("constant",)


def _get_actuator_info(engine_manager: EngineManager) -> list[ActuatorInfo]:
    """Describe the joints of the loaded engine, or nothing when none is loaded."""
    control = _get_control_interface(engine_manager)
    if control is None:
        return []
    return [
        ActuatorInfo(
            index=joint["index"],
            name=joint["name"],
            control_type="constant",
            value=joint["current_torque"],
            min_value=-joint["torque_limit"],
            max_value=joint["torque_limit"],
            units="N*m",
            joint_type="revolute",
        )
        for joint in control.get_state()["joints"]
    ]


def _require_control(engine_manager: EngineManager) -> ControlInterface:
    """Return the control interface of the loaded engine.

    Raises:
        HTTPException: 400 when no engine is loaded.
    """
    control: ControlInterface | None = _get_control_interface(engine_manager)
    if control is None:
        raise HTTPException(
            status_code=400,
            detail="No physics engine loaded. Load an engine first.",
        )
    # Engines may already have controls before this route creates its interface.
    # Preserve that vector instead of overwriting other joints with cached zeros.
    read_control = getattr(control.engine, "get_applied_control", None)
    if callable(read_control):
        control.set_torques(read_control())
    return control


def _apply_command(
    control: ControlInterface, command: ActuatorCommandRequest
) -> ActuatorCommandResponse:
    """Hold a constant torque on one joint and leave the others as they are.

    Raises:
        HTTPException: 501 for a control type that nothing carries out; 400 for
            an unknown joint, or when the engine refuses the command. The
            recorded torques are then unchanged.
    """
    if command.control_type not in SUPPORTED_CONTROL_TYPES:
        raise HTTPException(
            status_code=501,
            detail=f"Control type '{command.control_type}' is not supported here; "
            f"use one of {list(SUPPORTED_CONTROL_TYPES)}",
        )
    index = command.actuator_index
    if index >= control.n_joints:
        raise HTTPException(
            status_code=400,
            detail=f"Actuator index {index} out of range (0..{control.n_joints - 1})",
        )

    previous = control.current_torques
    try:
        control.set_joint_torque(index, command.value)
        torques = control.current_torques
        control.engine.set_control(torques)
    except (ValueError, RuntimeError) as exc:
        control.set_torques(previous)
        raise HTTPException(
            status_code=400, detail=f"The engine refused the command: {exc}"
        ) from exc
    control.set_strategy("direct_torque")

    applied = float(torques[index])
    return ActuatorCommandResponse(
        actuator_index=index,
        applied_value=applied,
        control_type=command.control_type,
        status="ok",
        clamped=applied != command.value,
    )


@router.get(
    "/simulation/actuators",
    response_model=ActuatorPanelResponse,
)
async def get_actuator_panel(
    engine_manager: Any = Depends(get_engine_manager),
    logger: Any = Depends(get_logger),
) -> ActuatorPanelResponse:
    """Get the current actuator panel state.

    Returns per-actuator descriptors with current values, limits,
    and available control types for the frontend slider panel. The list is
    empty when no engine is loaded.

    Args:
        engine_manager: Injected engine manager.
        logger: Injected logger.

    Returns:
        Actuator panel state.
    """
    try:
        actuators = _get_actuator_info(engine_manager)
        engine = engine_manager.get_active_physics_engine()
        return ActuatorPanelResponse(
            n_actuators=len(actuators),
            actuators=actuators,
            available_control_types=list(SUPPORTED_CONTROL_TYPES),
            engine_name="none" if engine is None else type(engine).__name__,
        )
    except (RuntimeError, TypeError, AttributeError) as exc:
        if logger:
            logger.exception("Error getting actuator panel")
        raise HTTPException(
            status_code=500, detail=f"Actuator panel error: {str(exc)}"
        ) from exc


@router.post(
    "/simulation/actuators",
    response_model=ActuatorCommandResponse,
)
@precondition(
    lambda command, engine_manager=None, logger=None: command.actuator_index >= 0,
    "Actuator index must be non-negative",
)
async def send_actuator_command(
    command: ActuatorCommandRequest,
    engine_manager: Any = Depends(get_engine_manager),
    logger: Any = Depends(get_logger),
) -> ActuatorCommandResponse:
    """Send a command to a single actuator.

    Holds the specified torque on the joint. Values are clamped to its limits.

    Args:
        command: Actuator command.
        engine_manager: Injected engine manager.
        logger: Injected logger.

    Returns:
        Command acknowledgment with applied value.
    """
    return _apply_command(_require_control(engine_manager), command)


@router.post(
    "/simulation/actuators/batch",
    response_model=list[ActuatorCommandResponse],
)
@precondition(
    lambda batch, engine_manager=None, logger=None: len(batch.commands) > 0,
    "Batch must contain at least one command",
)
async def send_actuator_batch(
    batch: ActuatorBatchCommandRequest,
    engine_manager: Any = Depends(get_engine_manager),
    logger: Any = Depends(get_logger),
) -> list[ActuatorCommandResponse]:
    """Send commands to multiple actuators simultaneously.

    Applies all commands in order and returns per-actuator results. A command
    that was not applied has a status that starts with ``error:``.

    Args:
        batch: Batch of actuator commands.
        engine_manager: Injected engine manager.
        logger: Injected logger.

    Returns:
        List of command acknowledgments.
    """
    if not (batch is not None):
        raise ValueError("batch must be provided")
    control = _require_control(engine_manager)
    results: list[ActuatorCommandResponse] = []
    for command in batch.commands:
        try:
            results.append(_apply_command(control, command))
        except HTTPException as exc:
            results.append(
                ActuatorCommandResponse(
                    actuator_index=command.actuator_index,
                    applied_value=0.0,
                    control_type=command.control_type,
                    status=f"error: {exc.detail}",
                    clamped=False,
                )
            )
    return results
