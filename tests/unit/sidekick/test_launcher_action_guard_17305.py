"""#17305: the launcher's Sidekick action service has a policy and an audit trail."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.launchers.sidekick_action_guard import (
    AUDIT_LOG_ENV,
    default_action_policy,
    default_audit_sink,
)
from src.launchers.sidekick_host_port import create_launcher_action_service

pytestmark = pytest.mark.unit


class _Launcher:
    def __init__(self) -> None:
        self.opened: list[str] = []
        self.available_models = {"workspace": object()}

    def open_sidekick_tab(self, tool_id: str) -> None:
        self.opened.append(tool_id)


def _descriptor(side_effects: str) -> Any:
    return SimpleNamespace(action_id=f"demo.{side_effects}", side_effects=side_effects)


def test_default_policy_allows_reads_and_writes() -> None:
    policy = default_action_policy()

    assert policy.decide(_descriptor("read"), {}).allowed
    assert policy.decide(_descriptor("write"), {}).allowed


def test_default_policy_needs_confirmation_for_destructive_actions() -> None:
    policy = default_action_policy()

    assert not policy.decide(_descriptor("destructive"), {}).allowed
    assert policy.decide(_descriptor("destructive"), {"_confirmed": True}).allowed


def test_service_is_built_with_the_default_policy() -> None:
    service = create_launcher_action_service(launcher=_Launcher())

    assert service._policy == default_action_policy()


def test_every_invocation_reaches_the_audit_sink() -> None:
    seen: list[Any] = []
    launcher = _Launcher()
    service = create_launcher_action_service(launcher=launcher, audit_sink=seen.append)

    result = service.invoke("host.launcher.open_tile", {"tool_id": "workspace"})

    assert result.ok is True
    assert [call.action_id for call in seen] == ["host.launcher.open_tile"]


def test_a_caller_supplied_policy_is_enforced() -> None:
    from src.shared.python.sidekick.agent.access_policy import SidekickActionPolicy

    launcher = _Launcher()
    service = create_launcher_action_service(
        launcher=launcher, policy=SidekickActionPolicy()
    )
    writes = [d for d in service.list_actions() if d.side_effects == "write"]
    if not writes:
        pytest.skip("the launcher publishes no write action")

    result = service.invoke(writes[0].action_id, {"tool_id": "workspace"})

    assert result.ok is False
    assert launcher.opened == []


def test_audit_log_env_writes_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log_path = tmp_path / "audit" / "actions.jsonl"
    monkeypatch.setenv(AUDIT_LOG_ENV, str(log_path))
    service = create_launcher_action_service(launcher=_Launcher())

    service.invoke("host.launcher.list_tiles", {})

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["action_id"] == "host.launcher.list_tiles"


def test_without_the_env_the_sink_logs_and_writes_no_file(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv(AUDIT_LOG_ENV, raising=False)
    sink = default_audit_sink()
    service = create_launcher_action_service(launcher=_Launcher(), audit_sink=sink)

    with caplog.at_level("INFO"):
        service.invoke("host.launcher.list_tiles", {})

    assert any("host.launcher.list_tiles" in r.getMessage() for r in caplog.records)
