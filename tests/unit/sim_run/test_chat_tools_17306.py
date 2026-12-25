"""Sidekick chat tools come from the ``ud-sim-mcp`` specs (#17306, ADR-0066)."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.sim_run.mcp import SecurityPolicy, SimulationMcpServer
from src.sim_run.models import Provenance, ResultEnvelope, RunRecord
from src.sim_run.store import SimulationRunStore

pytestmark = pytest.mark.unit

STUBS = {
    "check_energy_conservation",
    "import_file",
    "load_model",
    "run_inverse_dynamics",
    "set_settings",
    "start_simulation",
    "stop_simulation",
    "validate_cross_engine",
}


class FakePool:
    """Worker pool that completes a run once ``release`` is set."""

    def __init__(self, store: SimulationRunStore, data: dict[str, Any]) -> None:
        self.store = store
        self.data = data
        self.release = threading.Event()

    def execute_run(self, record: RunRecord) -> RunRecord:
        self.store.start_run(record.run_id)
        assert self.release.wait(10)
        self.store.save_artifact(record.run_id, "plot.csv", "t,q\n0,1\n")
        provenance = Provenance(
            repo_sha="abc",
            engine_type=record.request.engine_type,
            engine_version=None,
            input_sha256="0" * 64,
            created_at=record.created_at,
            completed_at=None,
            host=None,
        )
        envelope = ResultEnvelope(
            run_id=record.run_id,
            provenance=provenance,
            success=True,
            data=self.data,
            analysis_results={"peak_speed": 42.0, "series": [1, 2]},
        )
        return self.store.complete_run(record.run_id, envelope)


def _server(
    tmp_path: Path, data: dict[str, Any] | None = None, **policy: Any
) -> SimulationMcpServer:
    store = SimulationRunStore(tmp_path / "runs")
    pool: Any = FakePool(store, data or {"times": [0.0, 0.1]})
    return SimulationMcpServer(
        store=store, worker_pool=pool, security_policy=SecurityPolicy(**policy)
    )


def _registry(server: SimulationMcpServer, wait_seconds: float = 5.0) -> Any:
    from shared.python.ai.tool_registry import ToolRegistry
    from src.sim_run.chat_tools import register_sim_run_chat_tools

    registry = ToolRegistry()
    register_sim_run_chat_tools(registry, lambda: server, wait_seconds=wait_seconds)
    return registry


def _chat_service(tmp_path: Path) -> Any:
    from src.api.services.chat_service import ChatService

    with patch.object(ChatService, "_load_adapter", lambda self: None):
        service = ChatService()
    service.PERSIST_DIR = tmp_path / "chat"
    return service


def test_chat_service_offers_every_sim_run_tool_and_no_stub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    service = _chat_service(tmp_path)
    names = {tool.name for tool in service._tool_registry.list_tools()}
    assert not names & STUBS
    specs = {spec["name"] for spec in SimulationMcpServer.tool_specs()}
    assert specs <= names
    # Listing tools must not create a results store in the working directory.
    assert not (tmp_path / "sim_results").exists()


def test_chat_schema_is_the_mcp_schema_without_the_token(tmp_path: Path) -> None:
    server = _server(tmp_path)
    registry = _registry(server)
    for spec in server.tool_specs():
        expected = dict(spec["inputSchema"]["properties"])
        expected.pop("auth_token")
        schema = registry.get_tool(spec["name"]).to_json_schema()["parameters"]
        assert schema["properties"] == expected
        assert sorted(schema["required"]) == sorted(
            spec["inputSchema"].get("required", [])
        )


def test_submit_run_reports_progress_then_artifacts(tmp_path: Path) -> None:
    server = _server(tmp_path, auth_token="secret")
    pending = _registry(server, wait_seconds=0.0)
    submitted = pending.execute(
        "submit_run", {"engine_type": "mujoco", "duration": 0.1}
    )
    assert submitted.success, submitted.error
    run_id = submitted.result["run_id"]
    assert submitted.result["status"] in {"QUEUED", "RUNNING"}
    assert submitted.result["artifacts"] == []

    server.worker_pool.release.set()  # type: ignore[attr-defined]
    done = _registry(server).execute("get_run", {"run_id": run_id})
    assert done.success, done.error
    assert done.result["status"] == "SUCCEEDED"
    assert done.result["artifacts"] == ["plot.csv"]

    artifact = pending.execute(
        "fetch_artifact", {"run_id": run_id, "artifact_name": "plot.csv"}
    )
    assert artifact.result["content"] == "t,q\n0,1\n"
    assert artifact.result["truncated"] is False

    summary = pending.execute("summarize_simulation_run", {"run_id": run_id})
    assert summary.result["engine"] == "mujoco"
    assert summary.result["key_metrics"] == {"peak_speed": 42.0}
    assert run_id in summary.result["summary"]


def test_large_results_spill_to_an_artifact(tmp_path: Path) -> None:
    server = _server(tmp_path, data={"q": [0.123456] * 20_000})
    server.worker_pool.release.set()  # type: ignore[attr-defined]
    registry = _registry(server)
    run = registry.execute("submit_run", {"engine_type": "mujoco"}).result
    assert run["status"] == "SUCCEEDED"
    assert run["result"]["data"]["encoding"] == "artifact"
    assert run["artifacts"] == ["plot.csv", "result_data.json"]
    fetched = registry.execute(
        "fetch_artifact",
        {"run_id": run["run_id"], "artifact_name": "result_data.json"},
    ).result
    assert fetched["truncated"] is True
    assert len(json.dumps(run)) + len(fetched["content"]) < 80_000


def test_private_mode_and_bad_requests_fail_honestly(tmp_path: Path) -> None:
    denied = _registry(_server(tmp_path, private_mode=True)).execute(
        "submit_run", {"engine_type": "mujoco"}
    )
    assert not denied.success
    assert "Private Mode" in denied.error
    missing = _registry(_server(tmp_path)).execute("get_run", {"run_id": "run_x"})
    assert not missing.success
    assert "not found" in missing.error


def test_background_crash_marks_the_run_failed(tmp_path: Path) -> None:
    server = _server(tmp_path)
    server.worker_pool = MagicMock()
    server.worker_pool.execute_run.side_effect = OSError("no worker")
    run = _registry(server).execute("submit_run", {"engine_type": "mujoco"}).result
    assert run["status"] == "FAILED"
    assert "no worker" in run["error"]["message"]


def test_chat_stream_event_carries_run_state(tmp_path: Path) -> None:
    service = _chat_service(tmp_path)
    server = _server(tmp_path)
    server.worker_pool.release.set()  # type: ignore[attr-defined]
    service._tool_registry = _registry(server)
    # ``submit_run`` requires confirmation (#17314) and chat has no approval
    # channel, so the chat service refuses it (#17304). Submit directly and
    # carry the run state through the unflagged ``get_run`` tool instead.
    run_id = service._tool_registry.execute(
        "submit_run", {"engine_type": "mujoco"}
    ).result["run_id"]
    call = {"name": "get_run", "arguments": json.dumps({"run_id": run_id})}
    delta = {"tool_calls": [{"index": 0, "id": "c1", "function": call}]}
    turns = iter(
        [
            [SimpleNamespace(content="", tool_call_delta=delta)],
            [SimpleNamespace(content="done", tool_call_delta=None)],
        ]
    )
    service._adapter = MagicMock()
    service._adapter.stream_response.side_effect = lambda *_a: iter(next(turns))
    ctx = service.get_or_create_session(None)
    service.add_user_message(ctx.session_id, "run it")

    async def collect() -> list[Any]:
        return [item async for item in service.stream_response(ctx.session_id)]

    event = asyncio.run(collect())[1]
    assert event["type"] == "tool_call_result"
    assert event["run"]["status"] == "SUCCEEDED"
    assert event["run"]["artifacts"] == ["plot.csv"]
    assert event["run"]["run_id"].startswith("run_")
