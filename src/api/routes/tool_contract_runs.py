"""Generic run routes for contracted tools on the shared TaskManager (#17332).

* ``POST /tool-contracts/{tool_id}/runs`` validates inputs against the
  contract, checks that a runner is registered, admits a task on the shared
  :class:`~src.api.task_manager.TaskManager`, and starts the runner on a
  bounded worker pool (HTTP ``202``).
* ``GET /tool-contracts/{tool_id}/runs/{run_id}`` returns status, progress,
  and (only once ``completed``) results naming ``run_id`` and ``input_digest``.
* ``POST /tool-contracts/{tool_id}/runs/{run_id}/cancel`` cancels an active
  run through :func:`~src.api.job_cancellation.cancel_unsettled_job`.

No Qt or cv2 dependency is imported at module load time.
"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable, Mapping
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, JsonValue, ValidationError

from src.api.dependencies import get_task_manager
from src.api.job_cancellation import cancel_unsettled_job
from src.api.routes.bunker_workbench_jobs import BunkerJobPool
from src.api.routes.cross_engine import (
    CrossEngineStudyRequest,
    _require_finite_json,
)
from src.api.routes.cross_engine_tool_contract import study_request
from src.api.routes.tool_contracts import _REGISTRY, ToolInputsRequest
from src.api.task_manager import TaskManager, TaskStatus
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolRunner,
    ToolRunnerRegistry,
    UnknownToolContractError,
    UnknownToolRunnerError,
    input_digest,
    validate_inputs,
)

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_TOOL_CONTRACT_RUNS = 4
_KIND_PREFIX = "tool-contract/"
_UUID_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_RUN_POOL = BunkerJobPool(MAX_TOOL_CONTRACT_RUNS)


class ToolRunResult(BaseModel):
    """Completed run output carrying the identifiers that bind it to its inputs."""

    run_id: str
    input_digest: str
    data: dict[str, JsonValue]


class ToolRunStatus(BaseModel):
    """Public lifecycle snapshot for a single contracted tool run."""

    run_id: str
    tool_id: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    progress_percent: float = Field(ge=0.0, le=100.0)
    input_digest: str
    error: str | None = None
    results: ToolRunResult | None = None


def _parse_perturbation_request(
    inputs: Mapping[str, JsonValue],
) -> CrossEngineStudyRequest:
    """Nest flat contract inputs into a validated ``CrossEngineStudyRequest``."""
    return CrossEngineStudyRequest.model_validate(study_request(inputs))


def _invoke_perturbation(
    inputs: Mapping[str, JsonValue],
    _contract: ToolContract,
) -> Mapping[str, JsonValue]:
    """Run the shared cross-engine study function and reject non-finite numbers."""
    from src.shared.python.analysis.cross_engine import run_cross_engine_study
    from src.shared.python.pendulum_simulator.cross_engine_perturbation import (
        CrossEngineSimConfig,
    )

    request = _parse_perturbation_request(inputs)
    sim_config = CrossEngineSimConfig(**request.config.model_dump())
    study = run_cross_engine_study(
        request.engines,
        sim_config,
        allow_stub_substitution=request.allow_stub_substitution,
    )
    _require_finite_json(study)
    return {"study": study}


def _build_default_runners() -> ToolRunnerRegistry:
    """Build the default runner registry; ``swing_report_package`` has none."""
    registry = ToolRunnerRegistry(_REGISTRY)
    registry.register(
        "perturbation_analysis",
        lambda: ToolRunner(
            runner_id="perturbation_analysis",
            result_kinds=("study",),
            invoke=_invoke_perturbation,
        ),
    )
    return registry


_RUNNER_REGISTRY = _build_default_runners()
_PREFLIGHT_VALIDATORS: dict[str, Callable[[Mapping[str, JsonValue]], Any]] = {
    "perturbation_analysis": _parse_perturbation_request,
}


def _error_response(code: int, err_code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=code, detail={"code": err_code, "message": message}
    )


def _check_run_id(run_id: str) -> str:
    if not _UUID_PATTERN.fullmatch(run_id):
        raise _error_response(status.HTTP_404_NOT_FOUND, "run_not_found", "no such run")
    return run_id


def _task_kind(tool_id: str) -> str:
    return f"{_KIND_PREFIX}{tool_id}"


def _read_run_status(tm: TaskManager, tool_id: str, run_id: str) -> dict[str, Any]:
    task = tm.get(run_id)
    if task is None or task.get("kind") != _task_kind(tool_id):
        raise _error_response(status.HTTP_404_NOT_FOUND, "run_not_found", "no such run")
    run_status = str(task["status"])
    digest = str(task["digest"])
    results: dict[str, Any] | None = None
    if run_status == TaskStatus.COMPLETED.value:
        stored = task.get("result")
        if (
            not isinstance(stored, Mapping)
            or stored.get("run_id") != run_id
            or stored.get("input_digest") != digest
        ):
            raise RuntimeError(f"Stored result for run {run_id!r} failed binding check")
        results = dict(stored)
    return {
        "run_id": run_id,
        "tool_id": tool_id,
        "status": run_status,
        "progress_percent": float(task.get("progress", 0.0)),
        "input_digest": digest,
        "error": task.get("error") if run_status == TaskStatus.FAILED.value else None,
        "results": results,
    }


def _validate_run_inputs(
    contract: ToolContract, raw_inputs: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    try:
        validated = validate_inputs(contract, raw_inputs)
    except ImportError as exc:
        logger.warning("Tool input validation unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Tool input validation is unavailable in this runtime: {exc}",
        ) from exc
    except InvalidToolInputsError as exc:
        errors = [error.model_dump() for error in exc.errors]
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "invalid_tool_inputs", "errors": errors},
        ) from exc

    preflight = _PREFLIGHT_VALIDATORS.get(contract.tool_id)
    if preflight is not None:
        try:
            preflight(validated)
        except ValidationError as exc:
            errors = [
                {
                    "field": ".".join(str(p) for p in err.get("loc", ())) or "$",
                    "message": err.get("msg", "invalid input"),
                }
                for err in exc.errors()
            ]
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"code": "invalid_tool_inputs", "errors": errors},
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={
                    "code": "invalid_tool_inputs",
                    "errors": [{"field": "$", "message": str(exc)}],
                },
            ) from exc
    return validated


def _execute_worker(
    tm: TaskManager,
    registry: ToolRunnerRegistry,
    tool_id: str,
    run_id: str,
    inputs: dict[str, JsonValue],
) -> None:
    if not tm.mark_running(run_id):
        return
    try:
        record = registry.run(tool_id, inputs)
    except Exception as exc:  # pragma: no cover - defensive boundary
        logger.exception("Tool contract run %s crashed", run_id)
        tm.mark_failed(run_id, f"{type(exc).__name__}: {exc}")
        return
    if record.status == "failed":
        tm.mark_failed(run_id, record.reason or "runner failed")
        return
    if record.results is None:
        tm.mark_failed(run_id, "runner completed without results")
        return
    payload = {
        "run_id": run_id,
        "input_digest": record.input_digest,
        "data": dict(record.results),
    }
    tm.mark_completed(run_id, payload)


@router.post(
    "/tool-contracts/{tool_id}/runs",
    response_model=ToolRunStatus,
    status_code=status.HTTP_202_ACCEPTED,
)
def start_tool_contract_run(
    tool_id: str,
    request: ToolInputsRequest,
    tm: TaskManager = Depends(get_task_manager),
) -> dict[str, Any]:
    """Validate inputs and submit a contracted tool run on ``TaskManager``."""
    try:
        contract = _REGISTRY.get(tool_id)
    except UnknownToolContractError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    registry = _RUNNER_REGISTRY
    try:
        registry.get(tool_id)
    except UnknownToolRunnerError as exc:
        raise _error_response(
            status.HTTP_409_CONFLICT, "runner_not_registered", str(exc)
        ) from exc

    validated = _validate_run_inputs(contract, request.inputs)
    digest = input_digest(contract, validated)
    run_id = str(uuid.uuid4())
    if not _RUN_POOL.try_reserve(run_id):
        raise _error_response(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "run_capacity_saturated",
            f"all {MAX_TOOL_CONTRACT_RUNS} tool contract run slots are busy",
        )
    task = {
        "status": TaskStatus.PENDING.value,
        "kind": _task_kind(tool_id),
        "tool_id": tool_id,
        "digest": digest,
        "progress": 0.0,
    }
    try:
        tm.admit_active(run_id, task)
    except RuntimeError as exc:
        _RUN_POOL.release(run_id)
        raise _error_response(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "run_capacity_saturated",
            str(exc),
        ) from exc

    _RUN_POOL.start(
        run_id,
        lambda: _execute_worker(tm, registry, tool_id, run_id, validated),
    )
    return _read_run_status(tm, tool_id, run_id)


@router.get("/tool-contracts/{tool_id}/runs/{run_id}", response_model=ToolRunStatus)
def get_tool_contract_run(
    tool_id: str,
    run_id: str,
    tm: TaskManager = Depends(get_task_manager),
) -> dict[str, Any]:
    """Return status and progress; ``results`` is populated only when completed."""
    return _read_run_status(tm, tool_id, _check_run_id(run_id))


@router.post(
    "/tool-contracts/{tool_id}/runs/{run_id}/cancel",
    response_model=ToolRunStatus,
)
def cancel_tool_contract_run(
    tool_id: str,
    run_id: str,
    tm: TaskManager = Depends(get_task_manager),
) -> dict[str, Any]:
    """Cancel an active run via ``cancel_unsettled_job``; 409 when settled."""
    checked_id = _check_run_id(run_id)
    current = _read_run_status(tm, tool_id, checked_id)
    cancel_unsettled_job(tm, checked_id, current["status"])
    return _read_run_status(tm, tool_id, checked_id)
