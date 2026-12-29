"""Streaming StreamWorker must execute provider tool calls (#17529)."""

from __future__ import annotations

import sys
import types

import pytest

try:
    import PyQt6.QtCore  # noqa: F401
except (ImportError, OSError) as _exc:
    pytest.skip(f"PyQt6 not loadable: {_exc}", allow_module_level=True)

from src.shared.python.ai.gui.assistant.streaming import StreamWorker
from src.shared.python.ai.types import (
    AgentChunk,
    ConversationContext,
    ToolCall,
    ToolResult,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.fixture
def qapp():  # noqa: ANN202
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(sys.argv[:1])


def _delta(arguments_fragment: str) -> dict:
    return {
        "tool_calls": [
            {
                "index": 0,
                "id": "call-1",
                "function": {
                    "name": "sidekick.action.subtab.focus",
                    "arguments": arguments_fragment,
                },
            }
        ]
    }


class _FakeAdapter:
    def __init__(self) -> None:
        self.calls = 0
        self.contexts_at_call: list[list[tuple[str, str, str | None]]] = []

    def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
        self.calls += 1
        self.contexts_at_call.append(
            [(m.role, m.content, m.tool_call_id) for m in context.messages]
        )
        if message:
            yield AgentChunk(
                content="", tool_call_delta=_delta('{"tab_id": "works'), index=0
            )
            yield AgentChunk(content="", tool_call_delta=_delta('pace"}'), index=1)
        else:
            yield AgentChunk(content="Focused the workspace tab.", index=0)


def test_stream_worker_tool_call_delta_round_trip(qapp) -> None:
    adapter = _FakeAdapter()
    context = ConversationContext()
    seen: list[ToolCall] = []

    def executor(call: ToolCall) -> ToolResult:
        seen.append(call)
        return ToolResult(
            tool_call_id=call.id,
            success=True,
            result={"focused": call.arguments.get("tab_id")},
        )

    worker = StreamWorker(
        adapter, "focus workspace", context, [], tool_executor=executor
    )
    emitted: list[str] = []
    worker.chunk_received.connect(emitted.append)
    worker.run()

    assert adapter.calls == 2
    assert [c.name for c in seen] == ["sidekick.action.subtab.focus"]
    assert seen[0].arguments == {"tab_id": "workspace"}
    tool_msgs = [x for x in adapter.contexts_at_call[1] if x[0] == "tool"]
    assert tool_msgs and tool_msgs[0][2] == "call-1"
    assert "workspace" in tool_msgs[0][1]
    roles = [x[0] for x in adapter.contexts_at_call[1]]
    assert roles.index("assistant") < roles.index("tool")
    assert emitted == ["Focused the workspace tab."]


def test_stream_worker_direct_tool_calls(qapp) -> None:
    class Adapter:
        def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
            if message:
                call = ToolCall("d1", "sidekick.action.x", {"v": 1})
                yield types.SimpleNamespace(
                    content="", tool_calls=[call], tool_call_delta=None
                )
            else:
                yield AgentChunk(content="done", index=0)

    context = ConversationContext()
    worker = StreamWorker(
        Adapter(),
        "hi",
        context,
        [],
        tool_executor=lambda c: ToolResult(c.id, True, result="ok"),
    )
    emitted: list[str] = []
    worker.chunk_received.connect(emitted.append)
    worker.run()
    assert emitted == ["done"]
    assert (
        context.messages[-1].role == "tool"
        and context.messages[-1].tool_call_id == "d1"
    )


@pytest.mark.parametrize(
    "bad_rounds", [True, 0, -1, 1.5, float("nan"), float("inf"), "5", None]
)
def test_max_tool_rounds_validation(qapp, bad_rounds) -> None:  # noqa: ANN001
    with pytest.raises((TypeError, ValueError)):
        StreamWorker(
            _FakeAdapter(),
            "hi",
            ConversationContext(),
            [],
            tool_executor=lambda c: None,
            max_tool_rounds=bad_rounds,
        )


def test_tool_executor_must_be_callable(qapp) -> None:
    with pytest.raises(TypeError):
        StreamWorker(
            _FakeAdapter(), "hi", ConversationContext(), [], tool_executor="nope"
        )  # type: ignore[arg-type]


def test_legacy_panel_execute_tool_call_dispatches_to_registry(qapp) -> None:
    from src.shared.python.ai.access_policy import ChatAccessMode
    from src.shared.python.ai.gui.assistant.panel import AIAssistantPanel
    from src.shared.python.ai.tool_registry import ToolRegistry

    registry = ToolRegistry()

    @registry.register("echo_tool", "echo")
    def echo(value: str = "") -> str:
        return f"echo:{value}"

    panel = AIAssistantPanel.__new__(AIAssistantPanel)
    panel._tools_registry = registry
    panel._access_mode = ChatAccessMode.AGENT_TOOLS
    ok = panel._execute_tool_call(ToolCall("t1", "echo_tool", {"value": "hi"}))
    assert ok.success and ok.result == "echo:hi"
    unknown = panel._execute_tool_call(ToolCall("t2", "no_such_tool", {}))
    assert not unknown.success and unknown.tool_call_id == "t2"
    unnamed = panel._execute_tool_call(ToolCall("t3", "", {}))
    assert not unnamed.success


def test_legacy_panel_refuses_confirmation_gated_tool(qapp) -> None:
    from src.shared.python.ai.access_policy import ChatAccessMode
    from src.shared.python.ai.gui.assistant.panel import AIAssistantPanel
    from src.shared.python.ai.tool_registry import ToolRegistry

    registry = ToolRegistry()
    ran: list[str] = []

    @registry.register("guarded_tool", "guarded", requires_confirmation=True)
    def guarded(value: str = "") -> str:
        ran.append(value)
        return "ran"

    panel = AIAssistantPanel.__new__(AIAssistantPanel)
    panel._tools_registry = registry
    panel._access_mode = ChatAccessMode.AGENT_TOOLS
    # A provider-supplied _confirmed flag must not bypass the gate.
    result = panel._execute_tool_call(
        ToolCall("t9", "guarded_tool", {"value": "x", "_confirmed": True})
    )
    assert not result.success and result.tool_call_id == "t9"
    assert "confirmation" in (result.error or "").lower()
    assert ran == []


@pytest.mark.parametrize(
    ("tool_name", "arg_name"),
    [("read_file", "file_path"), ("list_directory", "directory_path")],
)
def test_legacy_panel_refuses_outside_project_paths(
    qapp, tmp_path, tool_name, arg_name
) -> None:
    from src.shared.python.ai.access_policy import ChatAccessMode
    from src.shared.python.ai.gui.assistant.panel import AIAssistantPanel
    from src.shared.python.ai.tool_registry import ToolRegistry

    project_root = tmp_path / "project"
    project_root.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    inside = project_root / "note.txt"
    inside.write_text("hello", encoding="utf-8")

    registry = ToolRegistry()
    seen: list[str] = []

    @registry.register("read_file", "read a file")
    def read_file(file_path: str = ".") -> str:
        seen.append(file_path)
        return file_path

    @registry.register("list_directory", "list a directory")
    def list_directory(directory_path: str = ".") -> str:
        seen.append(directory_path)
        return directory_path

    panel = AIAssistantPanel.__new__(AIAssistantPanel)
    panel._tools_registry = registry
    panel._access_mode = ChatAccessMode.READ_ONLY_DIAGNOSTICS
    panel._project_root = project_root

    for bad_path in (str(outside), "../secret.txt"):
        result = panel._execute_tool_call(
            ToolCall("esc", tool_name, {arg_name: bad_path})
        )
        assert not result.success and result.tool_call_id == "esc"
        assert "outside the project folder" in (result.error or "").lower()
    assert seen == []

    allowed_result = panel._execute_tool_call(
        ToolCall("ok", tool_name, {arg_name: "note.txt"})
    )
    assert allowed_result.success
    assert seen == [str(inside.resolve())]


def test_legacy_panel_enforces_access_mode(qapp, tmp_path) -> None:
    from src.shared.python.ai.access_policy import ChatAccessMode
    from src.shared.python.ai.gui.assistant.panel import AIAssistantPanel
    from src.shared.python.ai.tool_registry import ToolRegistry

    registry = ToolRegistry()

    @registry.register("read_file", "read a file")
    def read_file(file_path: str = ".") -> str:
        return file_path

    @registry.register("echo_tool", "echo")
    def echo(value: str = "") -> str:
        return f"echo:{value}"

    panel = AIAssistantPanel.__new__(AIAssistantPanel)
    panel._tools_registry = registry
    panel._project_root = tmp_path

    # Default (unset) fails closed like NO_REPO_ACCESS.
    assert not panel._execute_tool_call(ToolCall("d1", "echo_tool", {})).success
    assert not panel._execute_tool_call(
        ToolCall("d2", "read_file", {"file_path": "a.txt"})
    ).success

    panel._access_mode = ChatAccessMode.NO_REPO_ACCESS
    assert not panel._execute_tool_call(
        ToolCall("n1", "read_file", {"file_path": "a.txt"})
    ).success

    panel._access_mode = ChatAccessMode.READ_ONLY_DIAGNOSTICS
    assert panel._execute_tool_call(
        ToolCall("r1", "read_file", {"file_path": "a.txt"})
    ).success
    blocked = panel._execute_tool_call(ToolCall("r2", "echo_tool", {}))
    assert not blocked.success and "disallowed" in (blocked.error or "").lower()

    panel._access_mode = ChatAccessMode.AGENT_TOOLS
    assert panel._execute_tool_call(
        ToolCall("a1", "echo_tool", {"value": "ok"})
    ).success


@pytest.mark.parametrize("placeholder", ["claude_cli", "codex_cli", "cline_cli"])
def test_legacy_panel_refuses_placeholder_cli_tools(qapp, placeholder) -> None:  # noqa: ANN001
    from src.shared.python.ai.gui.assistant.panel import AIAssistantPanel
    from src.shared.python.ai.tool_registry import ToolRegistry

    registry = ToolRegistry()
    ran: list[str] = []

    @registry.register(placeholder, "placeholder CLI")
    def cli_tool(command: str = "") -> str:
        ran.append(command)
        return f"Executed: {command}"

    panel = AIAssistantPanel.__new__(AIAssistantPanel)
    panel._tools_registry = registry
    result = panel._execute_tool_call(ToolCall("t10", placeholder, {"command": "rm x"}))
    assert not result.success
    assert ran == []


def test_screen_provider_tool_call_strips_confirmation_without_mutation() -> None:
    from src.shared.python.ai.gui._panel_stream import screen_provider_tool_call

    supplied = {"value": "x", "_confirmed": True}
    arguments, refusal = screen_provider_tool_call(ToolCall("s1", "echo", supplied))
    assert refusal is None
    assert arguments == {"value": "x"}
    assert supplied == {"value": "x", "_confirmed": True}


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("", "tool call has no name"),
        (None, "tool call has no name"),
        ("claude_cli", "claude_cli is not available in this chat"),
        ("codex_cli", "codex_cli is not available in this chat"),
        ("cline_cli", "cline_cli is not available in this chat"),
    ],
)
def test_both_panels_share_provider_tool_call_refusals(qapp, name, error) -> None:  # noqa: ANN001
    from src.shared.python.ai.gui import assistant_panel
    from src.shared.python.ai.gui._panel_stream import screen_provider_tool_call
    from src.shared.python.ai.gui.assistant import panel as legacy_panel

    call = ToolCall("s2", name, {})
    legacy = legacy_panel.AIAssistantPanel.__new__(legacy_panel.AIAssistantPanel)
    canonical = assistant_panel.AIAssistantPanel.__new__(
        assistant_panel.AIAssistantPanel
    )
    refusals = [
        screen_provider_tool_call(call)[1],
        legacy._execute_tool_call(call),
        canonical._execute_provider_tool_call(call),
    ]
    for refusal in refusals:
        assert refusal is not None and not refusal.success
        assert refusal.tool_call_id == "s2"
        assert refusal.error == error


def test_bounded_rounds(qapp) -> None:
    class Always:
        def __init__(self) -> None:
            self.calls = 0

        def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
            self.calls += 1
            yield AgentChunk(
                content="", tool_call_delta=_delta('{"tab_id":"workspace"}'), index=0
            )

    adapter = Always()
    worker = StreamWorker(
        adapter,
        "hi",
        ConversationContext(),
        [],
        tool_executor=lambda c: ToolResult(c.id, True, result="ok"),
        max_tool_rounds=2,
    )
    errors: list[str] = []
    worker.error.connect(errors.append)
    worker.run()
    assert adapter.calls == 2
    assert errors and "limit" in errors[0].lower()
