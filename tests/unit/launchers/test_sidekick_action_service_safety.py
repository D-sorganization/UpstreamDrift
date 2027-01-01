"""The launcher's Sidekick action service is gated and audited (#17305)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from src.launchers import sidekick_host_port
from src.launchers.sidekick_host_port import (
    LauncherHostActionPort,
    create_launcher_action_service,
)

pytestmark = pytest.mark.unit

_SIMULATION_ACTIONS = (
    "host.simulation.get_status",
    "host.simulation.configure",
    "host.simulation.run",
    "host.simulation.summarize_metrics",
)


class _Host:
    """Tab host double with one open tab."""

    def __init__(self) -> None:
        self.focused: list[str] = []

    def open_tool_ids(self) -> list[str]:
        return ["workspace"]

    def active_tool_id(self) -> str | None:
        return "workspace"

    def focus_tab(self, tool_id: str) -> None:
        self.focused.append(tool_id)

    def open_tab(self, tool_id: str) -> int:
        del tool_id
        return 0

    def close_tab(self, target: int | str, *, destroy: bool = True) -> bool:
        del target, destroy
        return True

    def backgrounded_tools(self) -> set[str]:
        return set()

    def popped_out_tools(self) -> set[str]:
        return set()


class _SimulationOrchestrator:
    """Orchestrator double that really implements configure and run."""

    def __init__(self) -> None:
        self.configured: list[dict[str, Any]] = []
        self.runs = 0

    def configure_simulation(self, **kwargs: Any) -> None:
        self.configured.append(kwargs)

    def run_simulation(self) -> dict[str, Any]:
        self.runs += 1
        return {"frames": 3}


@pytest.fixture(autouse=True)
def audit_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the per-user config root at ``tmp_path``; return the audit file."""
    monkeypatch.setattr(
        sidekick_host_port, "user_config_dir", lambda: tmp_path, raising=False
    )
    return tmp_path / "sidekick_action_audit.jsonl"


def _bare_launcher() -> types.SimpleNamespace:
    """A launcher like the shipped one: no simulation methods at all."""
    return types.SimpleNamespace(orchestrator=types.SimpleNamespace())


def _audit_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_unlisted_write_is_denied_and_audited(audit_path: Path) -> None:
    service = create_launcher_action_service(
        launcher=_bare_launcher(), embedded_host=_Host()
    )

    denied = service.invoke("subtab.workspace.set_variable", {"name": "x", "value": 1})
    snapshot = service.invoke("subtab.workspace.snapshot", {})

    assert denied.ok is False
    assert "forbidden by policy" in (denied.error or "")
    assert snapshot.ok is True
    records = _audit_records(audit_path)
    assert [(r["action_id"], r["ok"]) for r in records] == [
        ("subtab.workspace.set_variable", False),
        ("subtab.workspace.snapshot", True),
    ]


def test_navigation_stays_allowed() -> None:
    host = _Host()
    service = create_launcher_action_service(
        launcher=_bare_launcher(), embedded_host=host
    )

    assert service.invoke("subtab.focus", {"tab_id": "workspace"}).ok is True
    assert service.invoke("host.launcher.list_tiles", {}).ok is True
    assert host.focused == ["workspace"]


@pytest.mark.parametrize(
    ("action_id", "params"),
    [
        ("host.simulation.configure", {"timestep": 0.001}),
        ("host.simulation.run", {}),
    ],
)
def test_simulation_changes_require_confirmation(
    action_id: str, params: dict[str, Any]
) -> None:
    orchestrator = _SimulationOrchestrator()
    service = create_launcher_action_service(
        launcher=types.SimpleNamespace(orchestrator=orchestrator)
    )

    unconfirmed = service.invoke(action_id, params)
    assert unconfirmed.ok is False
    assert "_confirmed" in (unconfirmed.error or "")
    assert (orchestrator.configured, orchestrator.runs) == ([], 0)

    assert service.invoke(action_id, {**params, "_confirmed": True}).ok is True
    assert len(orchestrator.configured) + orchestrator.runs == 1


@pytest.mark.parametrize("action_id", _SIMULATION_ACTIONS)
def test_unsupported_simulation_reports_not_implemented(action_id: str) -> None:
    service = create_launcher_action_service(launcher=_bare_launcher())

    result = service.invoke(action_id, {"_confirmed": True})

    assert result.ok is False
    assert "not implemented" in (result.error or "")


def test_configure_echoes_only_supplied_parameters() -> None:
    orchestrator = _SimulationOrchestrator()
    port = LauncherHostActionPort(types.SimpleNamespace(orchestrator=orchestrator))

    result = port.invoke("host.simulation.configure", {"timestep": 0.001})

    assert result.value == {"configured": True, "timestep": 0.001}
    assert orchestrator.configured == [{"timestep": 0.001}]


def test_embed_adapter_survives_panel_without_action_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.tools.sidekick._embed_adapter import _SidekickEmbedAdapter

    class _Panel:
        def __init__(self, parent: Any) -> None:
            self.parent = parent

    module = types.ModuleType("src.shared.python.ai.gui.assistant_panel")
    module.AIAssistantPanel = _Panel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)

    parent = types.SimpleNamespace(sidekick_action_service=object())

    assert isinstance(_SidekickEmbedAdapter().create_main_widget(parent), _Panel)
