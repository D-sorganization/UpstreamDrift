"""Sidekick chat tools generated from the ``ud-sim-mcp`` tool specs (#17306).

ADR-0066: chat, ``ud-sim-mcp`` and REST share one headless surface. Every chat
simulation tool here is built from :meth:`SimulationMcpServer.tool_specs` and
runs through :meth:`SimulationMcpServer.invoke_tool`, so a tool added there
appears in chat with the same schema.

Chat differs from the MCP transport in four ways:

* ``auth_token`` never reaches the model; the server's own token is supplied.
* ``submit_run`` starts the run in the background and returns after at most
  ``wait_seconds``; ``get_run`` waits the same way, so a long run reports its
  progress instead of hitting the chat tool timeout.
* Payloads naming a run list its stored ``artifacts``.
* Large results spill to an artifact and long artifact text is truncated.
"""

from __future__ import annotations

import functools
import json
import time
from collections.abc import Callable
from typing import Any

from shared.python.ai.tool_registry import (
    Tool,
    ToolCategory,
    ToolParameter,
    ToolRegistry,
)

from .fleet_agent_api import fleet_run_status
from .mcp import SimulationMcpServer
from .payload_bounds import INLINE_PAYLOAD_LIMIT_BYTES, bound_payload, finite_json
from .store import RunNotFoundError, SimulationRunStore

ServerProvider = Callable[[], SimulationMcpServer]

#: Tools-registered chat tools whose handlers only answer ``not_implemented``.
RETIRED_STUB_TOOLS = frozenset(
    {
        "check_energy_conservation",
        "import_file",
        "load_model",
        "run_inverse_dynamics",
        "set_settings",
        "start_simulation",
        "stop_simulation",
        "validate_cross_engine",
    }
)

#: Tools that start work or write files, flagged for user confirmation.
_CONFIRMED_TOOLS = frozenset({"submit_run", "native_export_run", "kinetic_match"})
_TERMINAL_STATUSES = frozenset({"succeeded", "failed", "expired"})
#: Below the 30 s default chat tool timeout.
DEFAULT_WAIT_SECONDS = 15.0
_POLL_SECONDS = 0.1
_RESULT_ARTIFACT = "result_data.json"


class _SpecParameter(ToolParameter):
    """Tool parameter that keeps the full JSON Schema of its MCP property."""

    def __init__(self, name: str, schema: dict[str, Any], required: bool) -> None:
        super().__init__(
            name=name,
            description=schema.get("description", ""),
            type=schema["type"],
            required=required,
            enum=schema.get("enum"),
        )
        self._schema = schema

    def to_json_schema(self) -> dict[str, Any]:
        """Return the tool's JSON schema as offered to chat."""
        return dict(self._schema)


@functools.lru_cache(maxsize=1)
def default_server() -> SimulationMcpServer:
    """The process-wide server over ``./sim_results``, created on first use."""
    return SimulationMcpServer()


def _wait_for_run(store: SimulationRunStore, run_id: str, seconds: float) -> None:
    """Return when the run finishes or ``seconds`` elapse, whichever is first."""
    deadline = time.monotonic() + seconds
    while store.get_run(run_id).status not in _TERMINAL_STATUSES:
        if time.monotonic() >= deadline:
            return
        time.sleep(_POLL_SECONDS)


def _bound_for_chat(
    payload: dict[str, Any], store: SimulationRunStore
) -> dict[str, Any]:
    """Limit the payload to what a chat context can hold and list artifacts."""
    out = dict(payload)
    if "artifact_name" in out:
        content = out["content"]
        out["content"] = content[:INLINE_PAYLOAD_LIMIT_BYTES]
        out["truncated"] = len(content) > INLINE_PAYLOAD_LIMIT_BYTES
        return out
    run_id = out.get("run_id")
    if not run_id:
        return out
    result = out.get("result")
    if isinstance(result, dict) and result.get("data"):
        data = bound_payload(
            finite_json(result["data"]),
            store=store,
            run_id=run_id,
            artifact_name=_RESULT_ARTIFACT,
        )
        out["result"] = {**result, "data": data}
    out["artifacts"] = store.list_artifacts(run_id)
    return out


def _decode(envelope: dict[str, Any]) -> dict[str, Any]:
    """The JSON payload of an MCP result; raises ``RuntimeError`` on ``isError``."""
    text = envelope["content"][0]["text"]
    if envelope.get("isError"):
        raise RuntimeError(text)
    return json.loads(text)


def _handler(
    name: str, server_provider: ServerProvider, wait_seconds: float
) -> Callable[..., dict[str, Any]]:
    def run(**arguments: Any) -> dict[str, Any]:
        server = server_provider()
        store = server.store
        arguments["auth_token"] = server.security.auth_token
        if name == "submit_run":
            run_id = server.start_run(arguments).run_id
            arguments = {"auth_token": arguments["auth_token"], "run_id": run_id}
        if name in ("submit_run", "get_run"):
            try:
                _wait_for_run(store, arguments["run_id"], wait_seconds)
            except RunNotFoundError as exc:
                raise ValueError(f"Run '{arguments['run_id']}' not found") from exc
            envelope = server.invoke_tool("get_run", arguments)
        else:
            envelope = server.invoke_tool(name, arguments)
        return _bound_for_chat(_decode(envelope), store)

    return run


def _tool_from_spec(
    spec: dict[str, Any], server_provider: ServerProvider, wait_seconds: float
) -> Tool:
    name, schema = spec["name"], spec["inputSchema"]
    required = schema.get("required", [])
    description = spec["description"]
    if name == "submit_run":
        description += ". Long runs continue in the background; poll get_run."
    return Tool(
        name=name,
        description=description,
        handler=_handler(name, server_provider, wait_seconds),
        parameters=[
            _SpecParameter(prop, prop_schema, prop in required)
            for prop, prop_schema in schema["properties"].items()
            if prop != "auth_token"
        ],
        category=ToolCategory.SIMULATION,
        requires_confirmation=name in _CONFIRMED_TOOLS,
    )


def summarize_run(store: SimulationRunStore, run_id: str) -> dict[str, Any]:
    """Deterministic summary of a stored run for the assistant to rephrase.

    Raises:
        ValueError: ``run_id`` is malformed or names no stored run.
    """
    try:
        record = store.get_run(run_id)
    except RunNotFoundError as exc:
        raise ValueError(f"Unknown run_id: {run_id}") from exc
    analysis = (record.result.analysis_results if record.result else None) or {}
    metrics = {
        key: value
        for key, value in sorted(analysis.items())
        if isinstance(value, (bool, int, float, str))
    }
    engine, duration = record.request.engine_type, record.request.duration
    listed = ", ".join(f"{k}={v}" for k, v in metrics.items()) or "none recorded"
    return {
        "run_id": run_id,
        "status": fleet_run_status(record.status),
        "engine": engine,
        "duration_s": duration,
        "key_metrics": metrics,
        "artifacts": store.list_artifacts(run_id),
        "summary": (
            f"Run {run_id} on the {engine} engine ({duration} s requested): "
            f"{record.status}; key metrics: {listed}."
        ),
    }


def register_sim_run_chat_tools(
    registry: ToolRegistry,
    server_provider: ServerProvider = default_server,
    *,
    wait_seconds: float = DEFAULT_WAIT_SECONDS,
) -> None:
    """Register every ``ud-sim-mcp`` tool and the stored-run summary for chat.

    ``server_provider`` is called on tool use, not here, so registering creates
    no results directory.

    Raises:
        ValueError: ``wait_seconds`` is negative.
    """
    if wait_seconds < 0:
        raise ValueError(f"wait_seconds must be >= 0, got {wait_seconds}")
    for spec in SimulationMcpServer.tool_specs():
        registry.register_tool(_tool_from_spec(spec, server_provider, wait_seconds))

    @registry.register(
        name="summarize_simulation_run",
        description=(
            "Summarize a stored simulation run by id: status, engine, duration, "
            "key metrics, artifacts and a natural-language summary."
        ),
        category=ToolCategory.ANALYSIS,
    )
    def summarize_simulation_run(run_id: str) -> dict[str, Any]:
        return summarize_run(server_provider().store, run_id)


def run_state(result: Any) -> dict[str, Any] | None:
    """Run id, status and artifacts of a chat tool result, if it names a run."""
    if not isinstance(result, dict) or "artifacts" not in result:
        return None
    status = fleet_run_status(result.get("status"))
    if status is None or not result.get("run_id"):
        return None
    return {
        "run_id": result["run_id"],
        "status": status,
        "artifacts": result["artifacts"],
    }
