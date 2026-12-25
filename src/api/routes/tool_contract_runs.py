"""Runs of a contracted tool as tasks of the shared ``TaskManager`` (Issue #17332).

Only a completed run has results; they name the run and its input digest.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, JsonValue

from src.api.dependencies import get_task_manager
from src.api.job_cancellation import cancel_unsettled_job
from src.api.routes import tool_contracts as served
from src.api.task_manager import TaskManager
from src.shared.python import tool_contract as tc
from src.shared.python.core.contracts import require

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tool-contracts/{tool_id}/runs")

_Tasks = Annotated[TaskManager, Depends(get_task_manager)]
_RUN_ID = r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}"
_KIND = "tool-contract/{}"
# What a run can raise that is a failed run, not a defect of the worker.
_RUN_ERRORS = (ValueError, RuntimeError, ImportError, ArithmeticError, LookupError)


class ToolRunStatus(BaseModel):
    """One run; ``results`` only when completed, ``error`` only when failed."""

    run_id: str
    tool_id: str
    status: Literal["pending", "running", "completed", "failed", "cancelled"]
    progress_percent: float
    input_digest: str
    error: str | None
    results: dict[str, JsonValue] | None


def _refuse(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code, detail={"code": code, "message": message})


def _run(tm: TaskManager, run_id: str, digest: str, *work: Any) -> None:
    """Settle the run with ``run_tool(*work)``, unless it was cancelled."""
    if not tm.mark_running(run_id):
        return
    error: str | None = "the worker exited without a result"
    try:
        result = {"run_id": run_id, "input_digest": digest}
        tm.mark_completed(run_id, result | {"results": tc.run_tool(*work)})
        error = None
    except _RUN_ERRORS as exc:
        logger.exception("Tool run %s failed", run_id)
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if error is not None:
            tm.mark_failed(run_id, error)


@router.get("/{run_id}")
def get_tool_run(tool_id: str, run_id: str, tm: _Tasks) -> ToolRunStatus:
    """Return the state of a run; 404 unless it is a run of ``tool_id``."""
    task = tm.get(run_id) if re.fullmatch(_RUN_ID, run_id) else None
    if task is None or task.get("kind") != _KIND.format(tool_id):
        raise _refuse(404, "run_not_found", f"tool {tool_id!r} has no such run")
    state, digest = task["status"], task["digest"]
    stored = task.get("result") if state == "completed" else None
    if stored is not None:
        named = (stored["run_id"], stored["input_digest"])
        require(named == (run_id, digest), "a result must name its run", run_id)
    run = {"run_id": run_id, "tool_id": tool_id, "status": state}
    run |= {"progress_percent": task["progress"], "input_digest": digest}
    run |= {"error": task.get("error") if state == "failed" else None}
    return ToolRunStatus.model_validate(run | {"results": stored and stored["results"]})


@router.post("", status_code=202)
def start_tool_run(
    tool_id: str, request: served.ToolInputsRequest, work: BackgroundTasks, tm: _Tasks
) -> ToolRunStatus:
    """Start a run. Refusals, in order: 404 unknown tool, 409 no runner, 422 or
    503 as the validate route, 429 task manager full; none leaves a task behind.
    """
    contract = served.get_tool_contract(tool_id)
    try:
        runner = served.RUNNERS.get(tool_id)
    except tc.NoToolRunnerError as exc:
        raise _refuse(409, "tool_not_runnable", str(exc)) from exc
    valid = served.validate_tool_inputs(tool_id, request)
    run_id, digest = str(uuid.uuid4()), valid.input_digest
    task: dict[str, Any] = {"status": "pending", "kind": _KIND.format(tool_id)}
    try:
        tm.admit_active(run_id, task | {"progress": 0.0, "digest": digest})
    except RuntimeError as exc:
        raise _refuse(429, "run_capacity_saturated", str(exc)) from exc
    work.add_task(_run, tm, run_id, digest, contract, runner, valid.inputs)
    return get_tool_run(tool_id, run_id, tm)


@router.post("/{run_id}/cancel")
def cancel_tool_run(tool_id: str, run_id: str, tm: _Tasks) -> ToolRunStatus:
    """Cancel a run; a no-op if already cancelled, 409 once completed or failed.

    A runner already executing is not interrupted; its result is discarded, as
    the task manager refuses to settle a cancelled task.
    """
    cancel_unsettled_job(tm, run_id, get_tool_run(tool_id, run_id, tm).status)
    return get_tool_run(tool_id, run_id, tm)
