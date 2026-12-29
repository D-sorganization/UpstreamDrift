"""Agent API capability runs with v1 records — shared by REST and MCP (#15021)."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, Literal

from .counterfactual_run import execute_golden_ztcf
from .golf_simulator_run import execute_golden_golf_shot
from .kinetic_match_capability import run_kinetic_match_capability
from .native_export_jobs import export_status, submit_export
from .payload_bounds import bound_payload, canonical_json, finite_json
from .predict_inputs import check_document_limits, receipt_from_request
from .store import SimulationRunStore
from .worker import get_repo_sha

CapabilityId = Literal[
    "counterfactual_ztcf_golden",
    "golf_simulator_golden_shot",
    "native_export_describe",
    "native_export_validate",
    "native_export_run",
    "native_export_status",
    "kinetic_match",
    "predict_intervention",
]

CapabilityExecutor = Callable[[dict[str, Any] | None], dict[str, Any]]
EnvelopeFields = Callable[[dict[str, Any]], dict[str, Any]]


def _native_export_describe(request: dict[str, Any] | None) -> dict[str, Any]:
    """Exporter request schema (#15150 G8); imported lazily (exporter deps)."""
    from src.tools.native_viewer_export.request_schema import describe

    return describe(request)


def _native_export_validate(request: dict[str, Any] | None) -> dict[str, Any]:
    """Checked exporter request and its command line (#15150 G8)."""
    from src.tools.native_viewer_export.request_schema import validate

    return validate(request or {})


def _predict_intervention(request: dict[str, Any] | None) -> dict[str, Any]:
    """Prediction receipt (#17189); a blocked receipt is a successful run."""
    return receipt_from_request(request or {})


_EXECUTORS: dict[CapabilityId, CapabilityExecutor] = {
    "counterfactual_ztcf_golden": execute_golden_ztcf,
    "golf_simulator_golden_shot": execute_golden_golf_shot,
    "native_export_describe": _native_export_describe,
    "native_export_validate": _native_export_validate,
    "native_export_run": submit_export,
    "native_export_status": export_status,
    "kinetic_match": run_kinetic_match_capability,
    "predict_intervention": _predict_intervention,
}


#: Bounds on the blockers repeated outside ``delivery``. A blocker can echo a
#: name from the request, and the envelope has to stay small when the receipt
#: itself is spilled to an artifact. The receipt always holds them whole.
_SUMMARY_BLOCKERS = 16
_SUMMARY_BLOCKER_CHARS = 512


def _prediction_fields(receipt: dict[str, Any]) -> dict[str, Any]:
    """Say outside ``delivery`` whether the receipt predicts or is blocked.

    Returns:
        ``{"prediction": {"status", "blockers", "blockers_truncated"}}``. The
        blockers are at most ``_SUMMARY_BLOCKERS`` texts of at most
        ``_SUMMARY_BLOCKER_CHARS`` characters; the flag is true when any text
        or entry was cut.
    """
    blockers = [str(blocker) for blocker in receipt["blockers"]]
    shown = [text[:_SUMMARY_BLOCKER_CHARS] for text in blockers[:_SUMMARY_BLOCKERS]]
    summary = {
        "status": receipt["status"],
        "blockers": shown,
        "blockers_truncated": shown != blockers,
    }
    return {"prediction": summary}


#: Top-level fields a capability adds to its succeeded envelope, read from the
#: whole result body so that they survive an artifact spill.
_ENVELOPE_FIELDS: dict[CapabilityId, EnvelopeFields] = {
    "predict_intervention": _prediction_fields,
}


def _refusal_before_hashing(
    capability_id: str, request: dict[str, Any] | None
) -> ValueError | None:
    """Refuse a prediction request that could not even be hashed (#17189)."""
    if capability_id != "predict_intervention":
        return None
    try:
        if not isinstance(request, dict):
            raise ValueError("request must be an object")
        check_document_limits(request, "request")
    except ValueError as exc:
        return exc
    return None


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def input_sha256(capability_id: str, request: dict[str, Any] | None) -> str:
    """Hash pinned golden inputs for parity checks."""
    payload = {
        "capability_id": capability_id,
        "request": request or {},
        "golden_binding": "v1",
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def _error_body(exc: Exception) -> dict[str, Any]:
    """Failed-envelope ``error``: the message, plus the receipt when one is carried.

    Refusals such as ``AllocationFailedError`` hold a ``receipt`` dict naming
    what failed (``failed_frames``, reasons); callers need it to act (#17121).
    """
    error: dict[str, Any] = {"message": str(exc)}
    receipt = getattr(exc, "receipt", None)
    if isinstance(receipt, dict):
        error["receipt"] = finite_json(receipt)
    return error


def run_agent_capability(
    capability_id: CapabilityId,
    request: dict[str, Any] | None,
    store: SimulationRunStore | None = None,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute one capability and return a v1 run envelope (REST/MCP shared)."""
    try:
        executor = _EXECUTORS[capability_id]
    except KeyError as exc:
        raise ValueError(f"Unknown capability_id '{capability_id}'") from exc
    assigned = run_id or f"agent_{uuid.uuid4().hex}"
    created = _iso_now()
    refusal = _refusal_before_hashing(capability_id, request)
    digest = input_sha256(capability_id, None if refusal else request)
    try:
        if refusal is not None:
            raise refusal
        result_body = executor(request)
    except (RuntimeError, TypeError, ValueError) as exc:
        return {
            "schema": "ud-agent-capability-run/v1",
            "schema_version": "1.0.0",
            "run_id": assigned,
            "capability_id": capability_id,
            "status": "failed",
            "input_sha256": digest,
            "created_at": created,
            "completed_at": _iso_now(),
            "provenance": {"repo_sha": get_repo_sha()},
            "error": _error_body(exc),
        }

    summarise = _ENVELOPE_FIELDS.get(capability_id)
    extra_fields = summarise(result_body) if summarise else {}
    delivery = bound_payload(
        result_body,
        store=store,
        run_id=assigned,
        artifact_name="capability_result.json",
    )
    return {
        "schema": "ud-agent-capability-run/v1",
        "schema_version": "1.0.0",
        "run_id": assigned,
        "capability_id": capability_id,
        "status": "succeeded",
        "input_sha256": digest,
        "created_at": created,
        "completed_at": _iso_now(),
        "provenance": {"repo_sha": get_repo_sha()},
        "delivery": delivery,
        **extra_fields,
    }
