"""Generic run routes for contracted tools on the shared TaskManager (#17332)."""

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
from src.api.routes.cross_engine import CrossEngineStudyRequest, _require_finite_json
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
from src.tools.momentum_visuals import tool_contract as momentum
from src.tools.momentum_visuals.controls import MomentumControls

logger = logging.getLogger(__name__)
router = APIRouter()
MAX_TOOL_CONTRACT_RUNS = 4
_KIND_PREFIX = "tool-contract/"
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_RUN_POOL = BunkerJobPool(MAX_TOOL_CONTRACT_RUNS)


class ToolRunStatus(BaseModel):
    """One run; ``results`` maps each kind its contract declares to its value."""

    run_id: str
    tool_id: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    progress_percent: float = Field(ge=0.0, le=100.0)
    input_digest: str
    error: str | None = None
    results: dict[str, JsonValue] | None = None


def _parse_perturbation(inputs: Mapping[str, JsonValue]) -> CrossEngineStudyRequest:
    return CrossEngineStudyRequest.model_validate(study_request(inputs))


def _invoke_perturbation(
    inputs: Mapping[str, JsonValue], _contract: ToolContract
) -> Mapping[str, JsonValue]:
    from src.shared.python.analysis.cross_engine import run_cross_engine_study
    from src.shared.python.pendulum_simulator.cross_engine_perturbation import (
        CrossEngineSimConfig,
    )

    req = _parse_perturbation(inputs)
    sim_cfg = CrossEngineSimConfig(**req.config.model_dump())
    study = run_cross_engine_study(
        req.engines, sim_cfg, allow_stub_substitution=req.allow_stub_substitution
    )
    _require_finite_json(study)
    return {"study": study}


def _build_default_runners() -> ToolRunnerRegistry:
    registry = ToolRunnerRegistry(_REGISTRY)
    registry.register(
        "perturbation_analysis",
        lambda: ToolRunner("perturbation_analysis", ("study",), _invoke_perturbation),
    )
    registry.register(
        momentum.TOOL_ID,
        lambda: ToolRunner(momentum.TOOL_ID, (momentum.RESULT_KIND,), momentum.invoke),
    )
    return registry


_RUNNER_REGISTRY = _build_default_runners()
_PREFLIGHT: dict[str, Callable[[Mapping[str, JsonValue]], Any]] = {
    "perturbation_analysis": _parse_perturbation,
    momentum.TOOL_ID: MomentumControls.model_validate,
}


def _http_err(code: int, err_code: str, msg: str) -> HTTPException:
    return HTTPException(status_code=code, detail={"code": err_code, "message": msg})


def _invalid_422(errors: list[dict[str, Any]]) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail={"code": "invalid_tool_inputs", "errors": errors},
    )


def _check_run_id(run_id: str) -> str:
    if not _UUID_RE.fullmatch(run_id):
        raise _http_err(status.HTTP_404_NOT_FOUND, "run_not_found", "no such run")
    return run_id


def _task_kind(tool_id: str) -> str:
    return f"{_KIND_PREFIX}{tool_id}"


def _read_status(tm: TaskManager, tool_id: str, run_id: str) -> dict[str, Any]:
    task = tm.get(run_id)
    if task is None or task.get("kind") != _task_kind(tool_id):
        raise _http_err(status.HTTP_404_NOT_FOUND, "run_not_found", "no such run")
    run_status, digest = str(task["status"]), str(task["digest"])
    results: dict[str, Any] | None = None
    if run_status == TaskStatus.COMPLETED.value:
        stored = task.get("result")
        if (
            not isinstance(stored, Mapping)
            or stored.get("run_id") != run_id
            or stored.get("input_digest") != digest
        ):
            raise RuntimeError(f"Stored result for run {run_id!r} failed binding check")
        results = dict(stored["data"])
    return {
        "run_id": run_id,
        "tool_id": tool_id,
        "status": run_status,
        "progress_percent": float(task.get("progress", 0.0)),
        "input_digest": digest,
        "error": task.get("error") if run_status == TaskStatus.FAILED.value else None,
        "results": results,
    }


def _preflight_errors(
    contract: ToolContract, exc: ValidationError
) -> list[dict[str, Any]]:
    """Name the contract's own input, or ``""`` for the inputs as a whole."""
    props = contract.input_schema["properties"]
    names = props if isinstance(props, Mapping) else {}
    return [
        {
            "field": next((p for p in reversed(e["loc"]) if p in names), ""),
            "message": e["msg"].removeprefix("Value error, "),
        }
        for e in exc.errors()
    ]


def _validate_run_inputs(
    contract: ToolContract, raw: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    try:
        validated = validate_inputs(contract, raw)
    except ImportError as exc:
        logger.warning("Tool input validation unavailable: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Tool input validation is unavailable in this runtime: {exc}",
        ) from exc
    except InvalidToolInputsError as exc:
        raise _invalid_422([e.model_dump() for e in exc.errors]) from exc
    preflight = _PREFLIGHT.get(contract.tool_id)
    if preflight is not None:
        try:
            preflight(validated)
        except ValidationError as exc:
            raise _invalid_422(_preflight_errors(contract, exc)) from exc
        except ValueError as exc:
            raise _invalid_422([{"field": "", "message": str(exc)}]) from exc
    return validated


def _run_worker(
    tm: TaskManager,
    registry: ToolRunnerRegistry,
    tool_id: str,
    run_id: str,
    inputs: dict[str, JsonValue],
) -> None:
    if not tm.mark_running(run_id):
        return
    try:
        rec = registry.run(tool_id, inputs)
    except Exception as exc:  # pragma: no cover - defensive boundary
        logger.exception("Tool contract run %s crashed", run_id)
        tm.mark_failed(run_id, f"{type(exc).__name__}: {exc}")
        return
    if rec.status == "failed" or rec.results is None:
        tm.mark_failed(run_id, rec.reason or "runner completed without results")
        return
    tm.mark_completed(
        run_id,
        {
            "run_id": run_id,
            "input_digest": rec.input_digest,
            "data": dict(rec.results),
        },
    )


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
        raise _http_err(
            status.HTTP_409_CONFLICT, "runner_not_registered", str(exc)
        ) from exc
    validated = _validate_run_inputs(contract, request.inputs)
    run_id = str(uuid.uuid4())
    if not _RUN_POOL.try_reserve(run_id):
        raise _http_err(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "run_capacity_saturated",
            f"all {MAX_TOOL_CONTRACT_RUNS} tool contract run slots are busy",
        )
    task = {
        "status": TaskStatus.PENDING.value,
        "kind": _task_kind(tool_id),
        "tool_id": tool_id,
        "digest": input_digest(contract, validated),
        "progress": 0.0,
    }
    try:
        tm.admit_active(run_id, task)
    except RuntimeError as exc:
        _RUN_POOL.release(run_id)
        raise _http_err(
            status.HTTP_429_TOO_MANY_REQUESTS, "run_capacity_saturated", str(exc)
        ) from exc
    _RUN_POOL.start(
        run_id, lambda: _run_worker(tm, registry, tool_id, run_id, validated)
    )
    return _read_status(tm, tool_id, run_id)


@router.get("/tool-contracts/{tool_id}/runs/{run_id}", response_model=ToolRunStatus)
def get_tool_contract_run(
    tool_id: str, run_id: str, tm: TaskManager = Depends(get_task_manager)
) -> dict[str, Any]:
    """Return status and progress; ``results`` is set only when completed."""
    return _read_status(tm, tool_id, _check_run_id(run_id))


@router.post(
    "/tool-contracts/{tool_id}/runs/{run_id}/cancel", response_model=ToolRunStatus
)
def cancel_tool_contract_run(
    tool_id: str, run_id: str, tm: TaskManager = Depends(get_task_manager)
) -> dict[str, Any]:
    """Cancel an active run via ``cancel_unsettled_job``; 409 when settled."""
    checked = _check_run_id(run_id)
    view = _read_status(tm, tool_id, checked)
    cancel_unsettled_job(tm, checked, view["status"])
    return _read_status(tm, tool_id, checked)
