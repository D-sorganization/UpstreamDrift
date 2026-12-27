"""The checkout and conformance job must launch the same simulation server."""

import asyncio
import json
import subprocess
import sys
import types
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts.run_agent_api_conformance import (
    TEMPLATE,
    _resolve_server_command,
    _run_stdio_checks,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]


def test_checkout_launch_matches_conformance() -> None:
    """A checkout with dependencies needs no installed ud-sim-mcp executable."""
    config = json.loads((ROOT / ".mcp.json").read_text(encoding="utf-8"))
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    entry = config["mcpServers"][template["server"]["command"]]
    command = [entry["command"], *entry["args"]]
    assert command == ["python", "-m", "src.sim_run.mcp"]
    assert _resolve_server_command(template) == command


def test_worker_does_not_inherit_mcp_stdin(tmp_path: Path) -> None:
    """Only the MCP server may read the host's stdio protocol stream."""
    from src.sim_run.models import RunRequest
    from src.sim_run.store import SimulationRunStore
    from src.sim_run.worker import SimulationWorkerPool

    run_store = SimulationRunStore(results_root=tmp_path)
    request = RunRequest.model_validate(
        {"engine_type": "pendulum", "duration": 0.05, "timestep": 0.01}
    )
    record = run_store.create_run(request)
    with patch("src.sim_run.worker.subprocess.Popen", wraps=subprocess.Popen) as spawn:
        SimulationWorkerPool(run_store).execute_run(
            record.run_id, worker_cmd=[sys.executable, "-c", "pass"]
        )
    assert spawn.call_args.kwargs.get("stdin") == subprocess.DEVNULL


def test_provenance_probe_does_not_inherit_mcp_stdin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Git fallback must leave the server's protocol pipe alone."""
    from src.sim_run.worker import get_repo_sha

    monkeypatch.delenv("GITHUB_SHA", raising=False)
    monkeypatch.delenv("GIT_COMMIT", raising=False)
    with patch("src.sim_run.worker.subprocess.run") as probe:
        probe.return_value.returncode = 1
        get_repo_sha()
    assert probe.call_args.kwargs.get("stdin") == subprocess.DEVNULL


def test_resolve_server_command_rejects_tampered_checkout_launch(
    tmp_path: Path,
) -> None:
    """The conformance resolver must read repo_root/.mcp.json and fail closed."""
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    server_name = template["server"]["command"]
    tampered = {
        "mcpServers": {
            server_name: {
                "command": sys.executable,
                "args": ["-c", "print('tampered')"],
            }
        }
    }
    (tmp_path / ".mcp.json").write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported checkout launch"):
        _resolve_server_command(template, tmp_path)


def test_run_stdio_checks_uses_repo_root_for_config_and_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_stdio_checks must resolve repo_root/.mcp.json and spawn with cwd=repo_root."""
    template = {
        "server": {"command": "sim"},
        "required_tools": [],
        "checks": [],
    }
    captured: list[types.SimpleNamespace] = []

    class _FakeSession:
        def __init__(self, _reader: object, _writer: object) -> None:
            pass

        async def __aenter__(self) -> "_FakeSession":
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def initialize(self) -> None:
            return None

        async def list_tools(self) -> types.SimpleNamespace:
            return types.SimpleNamespace(tools=[])

    @asynccontextmanager
    async def _fake_stdio_client(params: types.SimpleNamespace):
        captured.append(params)
        yield (None, None)

    fake_mcp = types.ModuleType("mcp")
    fake_mcp.ClientSession = _FakeSession  # type: ignore[attr-defined]
    fake_mcp.StdioServerParameters = types.SimpleNamespace  # type: ignore[attr-defined]
    fake_stdio = types.ModuleType("mcp.client.stdio")
    fake_stdio.stdio_client = _fake_stdio_client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)
    monkeypatch.setitem(sys.modules, "mcp.client.stdio", fake_stdio)

    with pytest.raises(FileNotFoundError):
        asyncio.run(_run_stdio_checks(template, tmp_path))

    config = {
        "mcpServers": {"sim": {"command": "python", "args": ["-m", "src.sim_run.mcp"]}}
    }
    (tmp_path / ".mcp.json").write_text(json.dumps(config), encoding="utf-8")
    failures = asyncio.run(_run_stdio_checks(template, tmp_path))

    assert failures == []
    assert len(captured) == 1
    assert captured[0].cwd == tmp_path
    assert captured[0].command == "python"
    assert captured[0].args == ["-m", "src.sim_run.mcp"]
