"""The checkout and conformance job must launch the same simulation server."""

import json
from pathlib import Path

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
