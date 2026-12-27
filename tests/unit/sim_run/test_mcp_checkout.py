"""The checkout and conformance job must launch the same simulation server."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from scripts.run_agent_api_conformance import TEMPLATE, _resolve_server_command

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
