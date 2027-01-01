"""FastAPI dependency injection providers.

This module provides dependency functions for FastAPI's Depends() mechanism,
enabling proper separation of concerns and testability.

All services are stored in app.state during startup and retrieved via
these dependency functions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from fastapi import HTTPException, Request, WebSocket

if TYPE_CHECKING:
    from src.shared.python.engine_core.engine_manager import EngineManager
    from src.shared.python.gui_pkg.video_pose_pipeline import VideoPosePipeline

    from src.shared.python.pose_estimation.registry import EstimatorInfo

    from .services.analysis_service import AnalysisService
    from .services.simulation_service import SimulationService
    from .task_manager import TaskManager


def get_engine_manager(request: Request) -> EngineManager:
    """Retrieve the EngineManager from app state.

    Args:
        request: FastAPI request object.

    Returns:
        EngineManager instance.

    Raises:
        HTTPException: If engine manager not initialized.
    """
    manager = getattr(request.app.state, "engine_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Engine manager not initialized")
    return cast("EngineManager", manager)


def get_ws_engine_manager(websocket: WebSocket) -> EngineManager | None:
    """Retrieve the EngineManager from app state for WebSocket routes.

    WebSocket handlers cannot surface FastAPI ``HTTPException`` responses after
    the upgrade path starts, so this accessor returns ``None`` when app state is
    missing and lets the route send an explicit WebSocket error frame.

    Args:
        websocket: FastAPI WebSocket object.

    Returns:
        EngineManager instance, or ``None`` when not initialized.
    """
    app_state = getattr(getattr(websocket, "app", None), "state", None)
    manager = getattr(app_state, "engine_manager", None)
    if manager is None:
        return None
    return cast("EngineManager", manager)


def get_simulation_service(request: Request) -> SimulationService:
    """Retrieve the SimulationService from app state.

    Args:
        request: FastAPI request object.

    Returns:
        SimulationService instance.

    Raises:
        HTTPException: If simulation service not initialized.
    """
    service = getattr(request.app.state, "simulation_service", None)
    if service is None:
        raise HTTPException(
            status_code=503, detail="Simulation service not initialized"
        )
    return cast("SimulationService", service)


def get_analysis_service(request: Request) -> AnalysisService:
    """Retrieve the AnalysisService from app state.

    Args:
        request: FastAPI request object.

    Returns:
        AnalysisService instance.

    Raises:
        HTTPException: If analysis service not initialized.
    """
    service = getattr(request.app.state, "analysis_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Analysis service not initialized")
    return cast("AnalysisService", service)


def get_video_pipeline(
    request: Request, estimator_type: str = "mediapipe"
) -> VideoPosePipeline | EstimatorInfo:
    """Check the requested backend or honor a preconfigured pipeline override.

    Keep the original dependency hook for applications that inject a detector.
    The production API checks availability here and builds its configured
    detector only after validating the upload.
    """
    state = request.app.state
    pipeline = getattr(state, "video_pipeline", None)
    if pipeline is not None:
        return cast("VideoPosePipeline", pipeline)
    probe = getattr(state, "video_backend_probe", None)
    if probe is None:
        raise HTTPException(status_code=503, detail="Video pipeline not initialized")
    return cast("EstimatorInfo", probe(estimator_type))


def get_task_manager(request: Request) -> TaskManager:
    """Retrieve the TaskManager from app state.

    Args:
        request: FastAPI request object.

    Returns:
        TaskManager instance.

    Raises:
        HTTPException: If task manager not initialized.
    """
    manager = getattr(request.app.state, "task_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Task manager not initialized")
    return cast("TaskManager", manager)


def get_logger(request: Request) -> Any:
    """Retrieve the logger from app state.

    Args:
        request: FastAPI request object.

    Returns:
        Logger instance.
    """
    return getattr(request.app.state, "logger", None)
