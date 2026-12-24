"""ChatService tool-loop gates: turn cap, confirmation, access mode (#17304)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from src.api.services.chat_service import ChatService
from src.shared.python.ai._settings_model import AISettings
from src.shared.python.ai.access_policy import ChatAccessMode

pytestmark = pytest.mark.unit

# Far above any sensible cap, yet finite so an unbounded loop fails, not hangs.
_RUNAWAY_TURNS = 60


class _ToolAdapter:
    """Requests ``tool`` for ``turns`` adapter turns, then answers ``done``."""

    def __init__(self, tool: str, turns: int = 1) -> None:
        self._tool = tool
        self._turns = turns
        self.calls = 0
        self.declared: list[str] = []

    def stream_response(self, _msg: str, _ctx: Any, tools: list[Any]) -> Iterator[Any]:
        self.calls += 1
        self.declared = [tool.name for tool in tools]
        if self.calls > self._turns:
            yield SimpleNamespace(content="done", tool_call_delta=None)
            return
        call = {
            "index": 0,
            "id": f"c{self.calls}",
            "function": {"name": self._tool, "arguments": "{}"},
        }
        yield SimpleNamespace(content="", tool_call_delta={"tool_calls": [call]})


def _service(tmp_path: Any, mode: ChatAccessMode, **kwargs: Any) -> ChatService:
    settings = AISettings(access_mode=mode)
    with (
        patch.object(ChatService, "_load_adapter"),
        patch.object(AISettings, "load", return_value=settings),
    ):
        svc = ChatService(**kwargs)
    svc.PERSIST_DIR = tmp_path / "chat_sessions"  # type: ignore[misc]
    return svc


def _spy(svc: ChatService, name: str) -> list[dict[str, Any]]:
    """Replace the handler of a registered tool; return its call log."""
    calls: list[dict[str, Any]] = []
    tool = svc._tool_registry.get_tool(name)
    assert tool is not None
    tool.parameters = []

    def _handler(**arguments: Any) -> str:
        calls.append(arguments)
        return "ran"

    tool.handler = _handler
    return calls


def _chat(svc: ChatService, adapter: _ToolAdapter) -> tuple[Any, list[Any]]:
    svc._adapter = adapter  # type: ignore[assignment]
    ctx = svc.get_or_create_session(None)
    svc.add_user_message(ctx.session_id, "hi")

    async def _run() -> list[Any]:
        return [item async for item in svc.stream_response(ctx.session_id)]

    return ctx, asyncio.run(_run())


def test_tool_loop_stops_at_cap_with_terminal_message(tmp_path: Any) -> None:
    svc = _service(tmp_path, ChatAccessMode.AGENT_TOOLS)
    calls = _spy(svc, "list_glossary_terms")
    adapter = _ToolAdapter("list_glossary_terms", turns=_RUNAWAY_TURNS)

    ctx, items = _chat(svc, adapter)

    assert adapter.calls < _RUNAWAY_TURNS, "tool loop is unbounded"
    assert adapter.calls == len(calls) == svc.MAX_TOOL_ROUNDS
    assert isinstance(items[-1], str)
    assert "tool-call limit" in items[-1]
    assert ctx.messages[-1].role == "assistant"
    assert ctx.messages[-1].content == items[-1].strip()


# ``run_inverse_dynamics`` is flagged by its registrar; ``start_engine`` spawns
# a GUI process and ``claude_ask`` a CLI agent, but neither registrar flags it.
@pytest.mark.parametrize("tool", ["run_inverse_dynamics", "start_engine", "claude_ask"])
def test_confirmation_tool_is_refused_without_approver(
    tmp_path: Any, tool: str
) -> None:
    svc = _service(tmp_path, ChatAccessMode.AGENT_TOOLS)
    calls = _spy(svc, tool)

    ctx, items = _chat(svc, _ToolAdapter(tool))

    assert calls == [], f"{tool} executed without approval"
    assert items[1]["type"] == "tool_error"
    assert "requires confirmation" in items[1]["detail"]
    assert items[-1] == "done"
    assert [m.role for m in ctx.messages][-2:] == ["tool", "assistant"]


@pytest.mark.parametrize("approved", [True, False])
def test_approver_decides_confirmation_tool(tmp_path: Any, approved: bool) -> None:
    requests: list[tuple[str, str, dict[str, Any]]] = []

    def _approver(session_id: str, name: str, arguments: dict[str, Any]) -> bool:
        requests.append((session_id, name, arguments))
        return approved

    svc = _service(tmp_path, ChatAccessMode.AGENT_TOOLS, tool_approver=_approver)
    calls = _spy(svc, "start_engine")

    ctx, items = _chat(svc, _ToolAdapter("start_engine"))

    assert requests == [(ctx.session_id, "start_engine", {})]
    assert len(calls) == int(approved)
    assert items[1]["type"] == ("tool_call_result" if approved else "tool_error")


def test_non_callable_approver_is_rejected() -> None:
    with pytest.raises(TypeError, match="tool_approver"):
        ChatService(tool_approver="yes")  # type: ignore[arg-type]


def test_no_repo_access_declares_and_runs_no_tools(tmp_path: Any) -> None:
    svc = _service(tmp_path, ChatAccessMode.NO_REPO_ACCESS)
    calls = _spy(svc, "list_glossary_terms")
    adapter = _ToolAdapter("list_glossary_terms")

    _ctx, items = _chat(svc, adapter)

    assert adapter.declared == []
    assert calls == [], "undeclared tool executed"
    assert "access mode" in items[1]["detail"]


def test_read_only_mode_declares_only_read_only_tools(tmp_path: Any) -> None:
    from src.shared.python.ai.access_policy import READ_ONLY_REPO_TOOL_NAMES

    svc = _service(tmp_path, ChatAccessMode.READ_ONLY_DIAGNOSTICS)
    declared = {tool.name for tool in svc._tool_declarations}

    assert declared
    assert declared <= READ_ONLY_REPO_TOOL_NAMES


def test_unavailable_settings_fail_closed(tmp_path: Any) -> None:
    with (
        patch.object(ChatService, "_load_adapter"),
        patch.object(AISettings, "load", side_effect=ImportError("no Qt")),
    ):
        svc = ChatService()

    assert svc._tool_declarations == []
