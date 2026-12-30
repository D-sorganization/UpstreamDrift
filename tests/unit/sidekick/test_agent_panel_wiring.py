"""AIAssistantPanel wiring for launcher-owned Sidekick actions (#7209, #17305)."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
import sys
import types
from typing import Any
from unittest.mock import Mock

import pytest

from src.launchers import sidekick_host_port
from src.launchers.sidekick_host_port import create_launcher_action_service

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _isolated_audit_dir(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the action audit file out of the real user config directory."""
    monkeypatch.setattr(sidekick_host_port, "user_config_dir", lambda: tmp_path)


class _Host:
    def __init__(self) -> None:
        self.opened = ["workspace", "model_explorer"]
        self.focused: list[str] = []

    def open_tool_ids(self) -> list[str]:
        return list(self.opened)

    def active_tool_id(self) -> str | None:
        return self.opened[-1] if self.opened else None

    def focus_tab(self, tool_id: str) -> None:
        if tool_id not in self.opened:
            raise KeyError(tool_id)
        self.focused.append(tool_id)

    def open_tab(self, tool_id: str) -> int:
        if tool_id not in self.opened:
            self.opened.append(tool_id)
        return self.opened.index(tool_id)

    def close_tab(self, target: int | str, *, destroy: bool = True) -> bool:
        del destroy
        if target not in self.opened:
            return False
        self.opened.remove(str(target))
        return True

    def backgrounded_tools(self) -> set[str]:
        return set()

    def popped_out_tools(self) -> set[str]:
        return set()


class _Launcher:
    def open_sidekick_tab(self, tool_id: str) -> None:
        self.opened = tool_id


@pytest.fixture
def qapp() -> Any:
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(sys.argv[:1])


def _panel(qapp: Any, tmp_path, monkeypatch: pytest.MonkeyPatch) -> Any:
    del qapp
    import src.shared.python.ai.gui.assistant_panel as panel_mod

    monkeypatch.setattr(panel_mod.AIAssistantPanel, "_load_history", lambda self: None)
    return panel_mod.AIAssistantPanel(project_root=tmp_path)


def test_panel_without_action_service_exposes_no_sidekick_tools(
    qapp, tmp_path, monkeypatch
) -> None:
    panel = _panel(qapp, tmp_path, monkeypatch)

    assert panel._sidekick_tool_declarations() == []
    assert "Launcher Actions" not in _prompt_preferences(panel)


def test_panel_set_action_service_adds_prompt_and_tool_catalog(
    qapp, tmp_path, monkeypatch
) -> None:
    panel = _panel(qapp, tmp_path, monkeypatch)
    service = create_launcher_action_service(
        launcher=_Launcher(),
        embedded_host=_Host(),
    )

    panel.set_action_service(service)
    tools = panel._sidekick_tool_declarations()

    assert service._dispatcher is panel._main_thread_dispatcher
    assert "subtab.list" in _prompt_preferences(panel)["Launcher Actions"]
    assert "sidekick-action-subtab-list" in [tool.name for tool in tools]


def test_panel_invokes_sidekick_actions_on_gui_thread(
    qapp, tmp_path, monkeypatch
) -> None:
    host = _Host()
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(
            launcher=_Launcher(),
            embedded_host=host,
        )
    )

    result = panel.invoke_sidekick_action(
        "subtab.focus",
        {"tab_id": "workspace"},
    )

    assert result.ok is True
    assert host.focused == ["workspace"]


def _prompt_preferences(panel: Any) -> dict[str, Any]:
    """Return the prompt-memory section the adapters render."""
    return panel._context.metadata["prompt_memory"]["preferences"]


def _action_names(declarations: list[Any]) -> list[str]:
    """Extract the provider-facing tool names from one declaration list."""
    return [entry.name for entry in declarations]


def test_attached_actions_reach_the_real_send_path(qapp, tmp_path, monkeypatch) -> None:
    """The declarations come from the path ``_process_message`` uses.

    Asserting on ``_build_tool_declarations`` instead of the Sidekick
    helper alone kills the false pass where a panel declares actions in
    a test harness but the shipped send path never includes them.
    """
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(
            launcher=_Launcher(),
            embedded_host=_Host(),
        )
    )

    send_path = _action_names(panel._build_tool_declarations())

    assert set(_action_names(panel._sidekick_tool_declarations())) <= set(send_path)
    assert "sidekick-action-subtab-focus" in send_path


def test_real_adapter_receives_valid_tools_and_the_catalogue(
    qapp, tmp_path, monkeypatch
) -> None:
    """Drive a real adapter's ``stream_response`` with a fake client."""
    from src.shared.python.ai.adapters.openai_adapter import OpenAIAdapter

    sent: dict[str, Any] = {}

    def _create(**kwargs: Any) -> list[Any]:
        sent.update(kwargs)
        return []

    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=_create))
    )
    adapter = OpenAIAdapter(api_key="test-key")
    monkeypatch.setattr(adapter, "_get_client", lambda: client)
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(launcher=_Launcher(), embedded_host=_Host())
    )

    list(
        adapter.stream_response("hi", panel._context, panel._build_tool_declarations())
    )

    names = [tool["function"]["name"] for tool in sent["tools"]]
    assert "sidekick-action-subtab-focus" in names
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) for name in names)
    system = "".join(m["content"] for m in sent["messages"] if m["role"] == "system")
    assert "subtab.focus" in system


def test_declared_tool_name_dispatches_to_its_action(
    qapp, tmp_path, monkeypatch
) -> None:
    host = _Host()
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(launcher=_Launcher(), embedded_host=host)
    )

    result = panel.invoke_sidekick_action(
        "sidekick-action-subtab-focus", {"tab_id": "workspace"}
    )

    assert result.ok is True
    assert host.focused == ["workspace"]


def test_detaching_the_service_clears_prompt_and_declarations(
    qapp, tmp_path, monkeypatch
) -> None:
    """A detached service must stop advertising actions the model cannot run."""
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(
            launcher=_Launcher(),
            embedded_host=_Host(),
        )
    )
    assert "Launcher Actions" in _prompt_preferences(panel)

    panel.set_action_service(None)

    assert "Launcher Actions" not in _prompt_preferences(panel)
    assert panel._sidekick_tool_declarations() == []


@pytest.mark.parametrize("rejected", [object(), "subtab.focus", 7, ["subtab.list"]])
def test_set_action_service_rejects_non_service_without_attaching(
    qapp, tmp_path, monkeypatch, rejected: Any
) -> None:
    """Wrong-typed input is refused at the seam, leaving the panel unchanged."""
    panel = _panel(qapp, tmp_path, monkeypatch)

    with pytest.raises(TypeError, match="SidekickActionService"):
        panel.set_action_service(rejected)

    assert panel._sidekick_tool_declarations() == []
    assert "Launcher Actions" not in _prompt_preferences(panel)


def test_invoke_without_an_attached_service_runs_nothing(
    qapp, tmp_path, monkeypatch
) -> None:
    """The refusal is typed and precedes any dispatch."""
    panel = _panel(qapp, tmp_path, monkeypatch)

    with pytest.raises(RuntimeError, match="no Sidekick action service is attached"):
        panel.invoke_sidekick_action("subtab.focus", {"tab_id": "workspace"})


def test_panel_denied_action_is_audited_and_never_reaches_the_host(
    qapp, tmp_path, monkeypatch
) -> None:
    """A policy denial through the surface still leaves an audit record."""
    host = _Host()
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(
            launcher=_Launcher(),
            embedded_host=host,
        )
    )

    denied = panel.invoke_sidekick_action(
        "subtab.workspace.set_variable",
        {"name": "x", "value": 1},
    )

    assert denied.ok is False
    assert "forbidden by policy" in (denied.error or "")
    assert host.focused == []
    records = [
        json.loads(line)
        for line in (tmp_path / "sidekick_action_audit.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [(r["action_id"], r["ok"]) for r in records] == [
        ("subtab.workspace.set_variable", False)
    ]


def test_panel_reports_unbacked_simulation_action_as_not_implemented(
    qapp, tmp_path, monkeypatch
) -> None:
    """The surface forwards the honest stub instead of a fabricated success."""
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(
            launcher=types.SimpleNamespace(orchestrator=types.SimpleNamespace())
        )
    )

    result = panel.invoke_sidekick_action(
        "host.simulation.run",
        {"_confirmed": True},
    )

    assert result.ok is False
    assert "not implemented" in (result.error or "")


def test_panel_tool_mapping_matches_the_planner_export(
    qapp, tmp_path, monkeypatch
) -> None:
    """The panel derives tool entries itself, so pin it against the planner.

    ``AIAssistantPanel`` builds its ``sidekick.action.*`` declarations from the
    service descriptors instead of importing the planner's private prefix. If
    either side renames the namespace or changes which descriptor field becomes
    the tool description, this fails.
    """
    from src.shared.python.ai.gui import assistant_panel as panel_mod
    from src.shared.python.sidekick.agent import planner as planner_mod

    service = create_launcher_action_service(
        launcher=_Launcher(),
        embedded_host=_Host(),
    )

    assert panel_mod._SIDEKICK_TOOL_PREFIX == planner_mod._SIDEKICK_TOOL_PREFIX
    assert panel_mod._sidekick_action_tools(service) == [
        (
            planner_mod._SIDEKICK_TOOL_PREFIX + descriptor.action_id,
            str(descriptor.summary),
            dict(descriptor.params_schema),
        )
        for descriptor in service.list_actions()
    ]


def test_embed_adapter_setter_seam_exists_on_the_shipped_panel(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hook ``_SidekickEmbedAdapter`` calls is defined, not assumed.

    The adapter used to reach for a ``set_action_service`` that
    ``AIAssistantPanel`` never defined, so the launcher's gated service
    never reached a chat surface. Pin the seam here at construction time
    instead of discovering it on the first message.
    """
    from PyQt6.QtWidgets import QWidget

    from src.shared.python.ai.gui.assistant_panel import AIAssistantPanel
    from src.tools.sidekick._embed_adapter import _SidekickEmbedAdapter

    setter = getattr(AIAssistantPanel, "set_action_service", None)
    assert callable(setter)

    service = create_launcher_action_service(
        launcher=_Launcher(),
        embedded_host=_Host(),
    )
    monkeypatch.setattr(AIAssistantPanel, "_load_history", lambda self: None)

    class _Parent(QWidget):
        sidekick_action_service = service

    widget = _SidekickEmbedAdapter().create_main_widget(_Parent())

    assert isinstance(widget, AIAssistantPanel)
    assert widget._sidekick_action_service is service


def _focus_tool_delta(arguments_fragment: str) -> dict[str, Any]:
    """One OpenAI-shaped streamed tool-call delta for subtab.focus."""
    return {
        "tool_calls": [
            {
                "index": 0,
                "id": "call-1",
                "function": {
                    "name": "sidekick-action-subtab-focus",
                    "arguments": arguments_fragment,
                },
            }
        ]
    }


class _ToolCallAdapter:
    """Fake provider: requests one tool on pass 1, answers on pass 2."""

    def __init__(self) -> None:
        self.calls = 0
        self.contexts_at_call: list[list[tuple[str, str, str | None]]] = []

    def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
        from src.shared.python.ai.types import AgentChunk

        self.calls += 1
        self.contexts_at_call.append(
            [(m.role, m.content, m.tool_call_id) for m in context.messages]
        )
        if self.calls == 1:
            yield AgentChunk(
                content="",
                tool_call_delta=_focus_tool_delta('{"tab_id": "works'),
                index=0,
            )
            yield AgentChunk(
                content="",
                tool_call_delta=_focus_tool_delta('pace"}'),
                index=1,
            )
        else:
            yield AgentChunk(content="Focused the workspace tab.", index=0)


def test_stream_worker_executes_provider_tool_call_round_trip(
    qapp, tmp_path, monkeypatch
) -> None:
    """A streamed tool_call reaches invoke_sidekick_action and returns.

    The OpenAI adapter streams tool calls as fragmented ``tool_call_delta``
    dicts; the worker must assemble them, dispatch through the panel's
    executor, append the result to the context, and stream a continuation
    pass that can see the tool result.
    """
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker

    host = _Host()
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(launcher=_Launcher(), embedded_host=host)
    )
    adapter = _ToolCallAdapter()
    worker = PanelStreamWorker(
        Mock(wraps=adapter),
        "focus workspace",
        panel._context,
        panel._build_tool_declarations(),
        tool_executor=panel._execute_provider_tool_call,
    )
    emitted: list[str] = []
    worker.chunk_received.connect(emitted.append)

    worker.run()

    assert host.focused == ["workspace"]
    assert adapter.calls == 2
    tool_messages = [
        (content, tool_call_id)
        for role, content, tool_call_id in adapter.contexts_at_call[1]
        if role == "tool"
    ]
    assert tool_messages and tool_messages[0][1] == "call-1"
    assert "workspace" in tool_messages[0][0]
    assert emitted == ["Focused the workspace tab."]


def test_stream_worker_without_executor_does_not_loop(
    qapp, tmp_path, monkeypatch
) -> None:
    """No executor keeps the legacy single-pass behaviour."""
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker

    panel = _panel(qapp, tmp_path, monkeypatch)
    adapter = _ToolCallAdapter()
    worker = PanelStreamWorker(Mock(wraps=adapter), "hi", panel._context, [])

    worker.run()

    assert adapter.calls == 1


def test_stream_worker_tool_loop_is_bounded(qapp, tmp_path, monkeypatch) -> None:
    """A provider that always requests tools cannot loop forever."""
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker
    from src.shared.python.ai.types import AgentChunk

    class _AlwaysToolAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
            self.calls += 1
            yield AgentChunk(
                content="",
                tool_call_delta=_focus_tool_delta('{"tab_id": "workspace"}'),
                index=0,
            )

    panel = _panel(qapp, tmp_path, monkeypatch)
    executed: list[str] = []

    def _executor(tool_call):  # noqa: ANN001, ANN202
        from src.shared.python.ai.types import ToolResult

        executed.append(tool_call.name)
        return ToolResult(tool_call_id=tool_call.id, success=True, result="ok")

    adapter = _AlwaysToolAdapter()
    worker = PanelStreamWorker(
        Mock(wraps=adapter),
        "hi",
        panel._context,
        [],
        tool_executor=_executor,
        max_tool_rounds=2,
    )

    errors: list[str] = []
    worker.error.connect(errors.append)
    worker.run()

    assert errors and "limit" in errors[0].lower()
    assert adapter.calls == 2
    assert executed == ["sidekick-action-subtab-focus"] * 2


@pytest.mark.parametrize("arguments", ["{", "[1]", "false"])
def test_invalid_direct_arguments_never_dispatch(
    qapp, tmp_path, monkeypatch, arguments
):
    """A broken provider payload must never become a valid no-argument action."""
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker

    class Adapter:
        def stream_response(self, message, context, tools):
            call = types.SimpleNamespace(id="bad", name="action", arguments=arguments)
            yield types.SimpleNamespace(content="", tool_calls=[call])

    executed = Mock()
    errors: list[str] = []
    panel = _panel(qapp, tmp_path, monkeypatch)
    worker = PanelStreamWorker(
        Mock(wraps=Adapter()), "hi", panel._context, [], tool_executor=executed
    )
    worker.error.connect(errors.append)
    worker.run()
    executed.assert_not_called()
    assert errors


def test_direct_tool_round_trip_preserves_shared_chunk_api(qapp, tmp_path, monkeypatch):
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker
    from src.shared.python.ai.types import AgentChunk, ToolResult

    class Adapter:
        def stream_response(self, message, context, tools):
            if message:
                call = types.SimpleNamespace(
                    id="direct", name="test", arguments='{"value": 7}'
                )
                yield types.SimpleNamespace(content="", tool_calls=[call])
            else:
                yield AgentChunk("done", None, True, 1)

    def execute(call):
        return ToolResult(call.id, True, result=call.arguments["value"])

    panel = _panel(qapp, tmp_path, monkeypatch)
    emitted: list[str] = []
    worker = PanelStreamWorker(
        Mock(wraps=Adapter()), "hi", panel._context, [], tool_executor=execute
    )
    worker.chunk_received.connect(emitted.append)
    worker.run()
    assert emitted == ["done"]
    assert panel._context.messages[-1].tool_call_id == "direct"
    assert panel._context.messages[-1].content == "7"
    assert AgentChunk("done", None, True, 1).is_final is True


def test_provider_cannot_confirm_its_own_simulation(qapp, tmp_path, monkeypatch):
    from src.shared.python.ai.types import ToolCall

    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(
            launcher=types.SimpleNamespace(orchestrator=types.SimpleNamespace())
        )
    )
    call = ToolCall("model", "host.simulation.run", {"_confirmed": True})
    result = panel._execute_provider_tool_call(call)
    assert not result.success
    assert "confirm" in (result.error or "").lower()
    assert call.arguments == {"_confirmed": True}


def test_launcher_bootstrap_selects_local_panel_and_worker(qapp, tmp_path):
    """Use the launcher's actual path order in a fresh interpreter."""
    code = """
import launch_upstream_drift
from pathlib import Path
from PyQt6.QtWidgets import QApplication, QWidget
from src.tools.sidekick._embed_adapter import _SidekickEmbedAdapter
from src.shared.python.ai.gui import assistant_panel, _panel_stream
from shared.python.ai.gui.assistant_panel import AIAssistantPanel

app = QApplication([])
parent = QWidget()
panel = _SidekickEmbedAdapter().create_main_widget(parent)
assert type(panel) is AIAssistantPanel
assert callable(panel._execute_provider_tool_call)
base = Path.cwd() / 'src/shared/python/ai/gui'
for mod in (assistant_panel, _panel_stream):
    assert Path(mod.__file__).resolve().parent == base, mod.__file__
"""
    env = dict(os.environ, HOME=str(tmp_path), QT_QPA_PLATFORM="offscreen")
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[3],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize(
    "name",
    ["sidekick.action.subtab.focus", "sidekick-action-subtab-focus", "subtab.focus"],
)
def test_provider_resolves_registered_action_names(qapp, tmp_path, monkeypatch, name):
    from src.shared.python.ai.types import ToolCall

    panel = _panel(qapp, tmp_path, monkeypatch)
    host = _Host()
    panel.set_action_service(
        create_launcher_action_service(launcher=_Launcher(), embedded_host=host)
    )
    result = panel._execute_provider_tool_call(
        ToolCall("id", name, {"tab_id": "workspace"})
    )
    assert result.success and result.result["action_id"] == "subtab.focus"
    assert host.focused == ["workspace"]


@pytest.mark.parametrize(
    ("mode", "name", "confirm", "allowed"),
    [
        ("no_repo_access", "read_file", False, False),
        ("read_only_diagnostics", "write_file", False, False),
        ("read_only_diagnostics", "search_knowledge_base", False, False),
        ("agent_tools", "write_file", True, False),
        ("agent_tools", "write_file", False, True),
        ("read_only_diagnostics", "read_file", False, True),
    ],
)
def test_registry_dispatch_rechecks_policy(
    qapp, tmp_path, monkeypatch, mode, name, confirm, allowed
):
    from src.shared.python.ai.tool_registry import ToolRegistry
    from src.shared.python.ai.types import ToolCall

    panel = _panel(qapp, tmp_path, monkeypatch)
    registry = ToolRegistry()
    called = []

    @registry.register(name, "test", requires_confirmation=confirm)
    def handler():
        called.append(name)
        return "ok"

    panel._tools_registry = registry
    panel._access_mode = mode
    panel._rag_enabled = False
    result = panel._execute_provider_tool_call(
        ToolCall("id", name, {"_confirmed": True})
    )
    assert bool(called) is allowed
    assert result.success is allowed
    if confirm:
        assert "confirm" in result.error.lower()


def test_unknown_registry_tool_returns_failure(qapp, tmp_path, monkeypatch):
    from src.shared.python.ai.types import ToolCall

    panel = _panel(qapp, tmp_path, monkeypatch)
    result = panel._execute_provider_tool_call(ToolCall("id", "not_registered", {}))
    assert result.tool_call_id == "id" and not result.success and result.error


@pytest.mark.parametrize("fragment", ["broken", "[2]", "null"])
def test_malformed_streamed_arguments_get_error_without_dispatch(
    qapp, tmp_path, monkeypatch, fragment
):
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker
    from src.shared.python.ai.types import AgentChunk

    class Adapter:
        def stream_response(self, message, context, tools):
            if message:
                for i, part in enumerate((fragment[:1], fragment[1:])):
                    yield AgentChunk(
                        content="", tool_call_delta=_focus_tool_delta(part), index=i
                    )

    panel = _panel(qapp, tmp_path, monkeypatch)
    calls = Mock()
    worker = PanelStreamWorker(
        Mock(wraps=Adapter()), "hi", panel._context, [], tool_executor=calls
    )
    worker.run()
    calls.assert_not_called()
    reply = panel._context.messages[-1]
    assert reply.tool_call_id == "call-1" and "malformed" in reply.content


def test_worker_reports_execution_error_and_accepts_shared_results(
    qapp, tmp_path, monkeypatch
):
    from shared.python.ai.exceptions import ToolExecutionError
    from shared.python.ai.types import ToolResult
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker

    def execute(call):
        raise ToolExecutionError("unavailable", tool_name=call.name)

    panel = _panel(qapp, tmp_path, monkeypatch)
    for executor, expected in (
        (execute, "unavailable"),
        (lambda call: ToolResult(call.id, True, result="ok"), "ok"),
    ):
        worker = PanelStreamWorker(
            Mock(wraps=_ToolCallAdapter()),
            "hi",
            panel._context,
            [],
            tool_executor=executor,
        )
        worker.run()
        reply = panel._context.messages[-1]
        assert reply.tool_call_id == "call-1" and expected in reply.content


def _fake_adapter_with_provider(name: str) -> Any:
    return types.SimpleNamespace(capabilities=types.SimpleNamespace(provider_name=name))


def test_gemini_provider_is_offered_no_tools(qapp, tmp_path, monkeypatch) -> None:
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel._adapter = _fake_adapter_with_provider("google")
    assert panel._build_tool_declarations() == []


def test_placeholder_cli_tools_are_not_offered(qapp, tmp_path, monkeypatch) -> None:
    panel = _panel(qapp, tmp_path, monkeypatch)
    names = _action_names(panel._build_tool_declarations())
    assert not {"claude_cli", "codex_cli", "cline_cli"} & set(names)


def test_model_file_read_stays_inside_project(qapp, tmp_path, monkeypatch) -> None:
    from src.shared.python.ai.types import ToolCall

    panel = _panel(qapp, tmp_path, monkeypatch)
    panel._access_mode = "read_only_diagnostics"
    inside = panel._project_root / "notes.txt"
    inside.write_text("inside", encoding="utf-8")
    outside = panel._project_root.parent / "secret-outside-17379.txt"
    outside.write_text("secret", encoding="utf-8")

    resolved = panel._path_in_project("notes.txt")
    assert resolved == str(inside.resolve())

    refused = panel._execute_provider_tool_call(
        ToolCall("id", "read_file", {"file_path": str(outside)})
    )
    assert refused.success is False
    assert "outside the project folder" in (refused.error or "")

    shim = panel._execute_provider_tool_call(
        ToolCall("id2", "claude_cli", {"command": "anything"})
    )
    assert shim.success is False


def test_replayed_complete_tool_call_dispatches_once(
    qapp, tmp_path, monkeypatch
) -> None:
    """Issue #17529: one identifier runs one action, never two.

    Some adapters ship the complete tool call on every chunk of a turn, so a
    replay must not duplicate a side-effecting action.
    """
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker
    from src.shared.python.ai.types import ToolCall, ToolResult

    call = ToolCall("dup-1", "read_file", {"file_path": "notes.md"})

    class Adapter:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def stream_response(self, message, context, tools):
            self.messages.append(message)
            if message:
                yield types.SimpleNamespace(content="", tool_calls=[call])
                yield types.SimpleNamespace(content="", tool_calls=[call])
            else:
                yield types.SimpleNamespace(content="done", tool_calls=[])

    panel = _panel(qapp, tmp_path, monkeypatch)
    executed: list[str] = []

    def execute(tool_call):
        executed.append(tool_call.id)
        return ToolResult(tool_call.id, True, result="ok")

    adapter = Adapter()
    emitted: list[str] = []
    worker = PanelStreamWorker(
        Mock(wraps=adapter), "read notes", panel._context, [], tool_executor=execute
    )
    worker.chunk_received.connect(emitted.append)

    worker.run()

    assert executed == ["dup-1"]
    assert emitted == ["done"]
    assert adapter.messages == ["read notes", ""]


def test_null_field_streamed_tool_deltas_reach_the_action_service(
    qapp, tmp_path, monkeypatch
) -> None:
    """The panel loop assembles null-field incremental deltas end to end.

    Anthropic-style start chunks carry ``id`` and ``name`` with ``arguments:
    None``, followed by argument chunks with ``id: None`` and ``name: None``.
    The loop must assemble them, dispatch through the action service, bind the
    tool reply to ``toolu_1``, and stream the continuation text.
    """
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker
    from src.shared.python.ai.types import AgentChunk

    tool_deltas = [
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "toolu_1",
                    "function": {
                        "name": "sidekick-action-subtab-focus",
                        "arguments": None,
                    },
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": None,
                    "function": {"name": None, "arguments": '{"tab_id": "works'},
                }
            ]
        },
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": None,
                    "function": {"name": None, "arguments": 'pace"}'},
                }
            ]
        },
    ]

    class Adapter:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
            self.messages.append(message)
            if message:
                for idx, delta in enumerate(tool_deltas):
                    yield AgentChunk(content="", tool_call_delta=delta, index=idx)
            else:
                yield AgentChunk(content="Focused the workspace tab.", index=0)

    panel = _panel(qapp, tmp_path, monkeypatch)
    host = _Host()
    panel.set_action_service(
        create_launcher_action_service(launcher=_Launcher(), embedded_host=host)
    )
    adapter = Adapter()
    emitted: list[str] = []
    worker = PanelStreamWorker(
        Mock(wraps=adapter),
        "focus workspace",
        panel._context,
        panel._build_tool_declarations(),
        tool_executor=panel._execute_provider_tool_call,
    )
    worker.chunk_received.connect(emitted.append)

    worker.run()

    assert host.focused == ["workspace"]
    assert emitted == ["Focused the workspace tab."]
    assert adapter.messages == ["focus workspace", ""]
    tool_reply = next(m for m in panel._context.messages if m.role == "tool")
    assert tool_reply.tool_call_id == "toolu_1"
    assert "workspace" in tool_reply.content


def test_unnamed_streamed_tool_call_is_never_silently_dropped(
    qapp, tmp_path, monkeypatch
) -> None:
    """Issue #17529: a fragment that never names a tool must still be visible.

    A stream truncated before the name carries an id and argument text but no
    callable tool; dropping it lets the turn end like a normal short answer.
    """
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker
    from src.shared.python.ai.types import AgentChunk

    fragment = {
        "tool_calls": [
            {"index": 0, "id": "half-1", "function": {"arguments": '{"tab":'}}
        ]
    }

    class Adapter:
        def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
            yield AgentChunk(content="", tool_call_delta=fragment, index=0)

    panel = _panel(qapp, tmp_path, monkeypatch)
    executor, errors = Mock(), []
    worker = PanelStreamWorker(
        Mock(wraps=Adapter()), "hi", panel._context, [], tool_executor=executor
    )
    worker.error.connect(errors.append)

    worker.run()

    executor.assert_not_called()
    assert errors and "half-1" in errors[0]


@pytest.mark.parametrize(
    "duplicate",
    [
        {"id": "X", "name": "", "arguments": '{"a":'},
        {"id": "X", "name": "t", "arguments": "{"},
    ],
)
def test_bad_duplicate_does_not_cancel_valid_call(duplicate) -> None:
    """A truncated/malformed replay of a kept id must not poison the valid call."""
    from src.shared.python.ai.gui._panel_stream import _assemble_tool_calls
    from src.shared.python.ai.types import ToolCall

    valid = ToolCall("X", "t", {"a": 1})
    calls, malformed = _assemble_tool_calls([valid], {1: duplicate})

    assert calls == [valid]
    assert malformed == {}


@pytest.mark.unit
def test_index_less_fragments_assemble_one_panel_call() -> None:
    """Fragments with no ``index`` key stay in one slot (PR #17780 Bug A2)."""
    from src.shared.python.ai.gui._panel_stream import (
        _absorb_tool_call_delta,
        _assemble_tool_calls,
    )

    pending: dict[int, dict[str, str]] = {}
    for entry in (
        {"id": "t1", "function": {"name": "t", "arguments": ""}},
        {"function": {"arguments": '{"a":'}},
        {"id": None, "function": {"name": None, "arguments": "1}"}},
    ):
        _absorb_tool_call_delta({"tool_calls": [entry]}, pending)
    calls, malformed = _assemble_tool_calls([], pending)
    assert [(c.id, c.name, c.arguments) for c in calls] == [("t1", "t", {"a": 1})]
    assert malformed == {}


@pytest.mark.unit
def test_index_less_second_panel_call_opens_new_slot() -> None:
    """A new id on an index-less fragment opens a slot instead of merging."""
    from src.shared.python.ai.gui._panel_stream import (
        _absorb_tool_call_delta,
        _assemble_tool_calls,
    )

    pending: dict[int, dict[str, str]] = {}
    for entry in (
        {"id": "t1", "function": {"name": "t", "arguments": '{"a":1}'}},
        {"id": "t2", "function": {"name": "t", "arguments": "{}"}},
    ):
        _absorb_tool_call_delta({"tool_calls": [entry]}, pending)
    calls, malformed = _assemble_tool_calls([], pending)
    assert [(c.id, c.arguments) for c in calls] == [("t1", {"a": 1}), ("t2", {})]
    assert malformed == {}


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_first",
    [
        {"id": "X", "name": "t", "arguments": "{"},
        {"id": "X", "name": "", "arguments": '{"a":'},
    ],
    ids=["named-malformed", "nameless-truncated"],
)
def test_good_duplicate_after_bad_duplicate_wins(bad_first: dict[str, str]) -> None:
    """A well-formed replay replaces an earlier malformed or nameless slot with the same id."""
    from src.shared.python.ai.gui._panel_stream import _assemble_tool_calls

    pending = {
        0: bad_first,
        1: {"id": "X", "name": "t", "arguments": '{"a":1}'},
    }
    calls, malformed = _assemble_tool_calls([], pending)
    assert [(c.id, c.name, c.arguments) for c in calls] == [("X", "t", {"a": 1})]
    assert malformed == {}


def test_panel_worker_executes_good_call_after_nameless_bad_slot_with_same_id(
    qapp, tmp_path, monkeypatch
) -> None:
    """End-to-end: a nameless bad slot must not poison a later valid call with the same id."""
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker
    from src.shared.python.ai.types import AgentChunk, ToolResult

    delta = {
        "tool_calls": [
            {"index": 0, "id": "X", "function": {"arguments": '{"a":'}},
            {"index": 1, "id": "X", "function": {"name": "t", "arguments": '{"a":1}'}},
        ]
    }

    class Adapter:
        def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
            if message:
                yield AgentChunk(content="", tool_call_delta=delta, index=0)
            else:
                yield AgentChunk(content="done", index=0)

    panel = _panel(qapp, tmp_path, monkeypatch)
    executed: list[tuple[str, str, dict[str, object]]] = []
    errors: list[str] = []
    emitted: list[str] = []

    def execute(call):  # noqa: ANN001, ANN202
        executed.append((call.id, call.name, dict(call.arguments)))
        return ToolResult(call.id, True, result="ok")

    worker = PanelStreamWorker(
        Mock(wraps=Adapter()),
        "hi",
        panel._context,
        [],
        tool_executor=execute,
    )
    worker.error.connect(errors.append)
    worker.chunk_received.connect(emitted.append)

    worker.run()

    assert executed == [("X", "t", {"a": 1})]
    assert errors == []
    assert emitted == ["done"]


def test_dropped_call_beside_a_good_call_does_not_end_the_turn(
    qapp, tmp_path, monkeypatch
) -> None:
    """``error`` detaches the panel, so it must not fire while tools still run."""
    from src.shared.python.ai.gui._panel_stream import PanelStreamWorker
    from src.shared.python.ai.types import AgentChunk, ToolResult

    delta = {
        "tool_calls": [
            {"index": 0, "id": "good-1", "function": {"name": "t", "arguments": "{}"}},
            {"index": 1, "id": "half-1", "function": {"arguments": '{"tab":'}},
        ]
    }

    class Adapter:
        def stream_response(self, message, context, tools):  # noqa: ANN001, ANN202
            if message:
                yield AgentChunk(content="", tool_call_delta=delta, index=0)
            else:
                yield AgentChunk(content="done", index=0)

    panel = _panel(qapp, tmp_path, monkeypatch)
    errors: list[str] = []
    emitted: list[str] = []
    worker = PanelStreamWorker(
        Mock(wraps=Adapter()),
        "hi",
        panel._context,
        [],
        tool_executor=lambda call: ToolResult(call.id, True, result="ok"),
    )
    worker.error.connect(errors.append)
    worker.chunk_received.connect(emitted.append)

    worker.run()

    assert errors == []
    assert "half-1" in "".join(emitted)
    assert emitted[-1] == "done"


# ---------------------------------------------------------------------------
# Confirmation chips for gated actions in the StreamWorker tool loop (#17529)
# ---------------------------------------------------------------------------


def _gated_panel(qapp, tmp_path, monkeypatch):  # noqa: ANN001, ANN202
    """Panel with the launcher service, whose simulation actions are gated."""
    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(
            launcher=types.SimpleNamespace(orchestrator=types.SimpleNamespace())
        )
    )
    return panel


def test_provider_destructive_action_yields_a_locked_confirmation_chip(
    qapp, tmp_path, monkeypatch
) -> None:
    """A gated call must reach the user as a chip, not die as a bare error."""
    from src.shared.python.ai.types import ToolCall
    from src.shared.python.sidekick.agent.chat_surface import ActionChipState

    panel = _gated_panel(qapp, tmp_path, monkeypatch)
    chips: list[tuple[str, Any]] = []
    panel.action_confirmation_requested.connect(
        lambda token, chip: chips.append((token, chip))
    )

    result = panel._execute_provider_tool_call(
        ToolCall("call-1", "host.simulation.run", {})
    )

    assert result.success is False
    assert "confirm" in (result.error or "").lower()
    assert len(chips) == 1
    token, chip = chips[0]
    assert isinstance(token, str) and token
    assert chip.action_id == "host.simulation.run"
    assert chip.state is ActionChipState.LOCKED
    assert panel.confirmations.pending_tokens() == (token,)


def test_user_confirmation_dispatches_the_pending_action_exactly_once(
    qapp, tmp_path, monkeypatch
) -> None:
    """The confirmation flag is supplied by the user, then consumed."""
    from src.shared.python.ai.types import ToolCall

    panel = _gated_panel(qapp, tmp_path, monkeypatch)
    panel._execute_provider_tool_call(ToolCall("call-1", "host.simulation.run", {}))
    (token,) = panel.confirmations.pending_tokens()

    outcome = panel.confirmations.confirm(token)

    # "not implemented" is the host stub's honest answer, which proves the
    # user confirmation reached the handler instead of being refused for a
    # lack of it.
    assert outcome.ok is False
    assert "not implemented" in (outcome.error or "")
    assert panel.confirmations.pending_tokens() == ()
    with pytest.raises(KeyError):
        panel.confirmations.confirm(token)


def test_declining_a_pending_confirmation_runs_nothing(
    qapp, tmp_path, monkeypatch
) -> None:
    from src.shared.python.ai.types import ToolCall

    panel = _gated_panel(qapp, tmp_path, monkeypatch)
    panel._execute_provider_tool_call(ToolCall("call-1", "host.simulation.run", {}))
    (token,) = panel.confirmations.pending_tokens()

    panel.confirmations.decline(token)

    assert panel.confirmations.pending_tokens() == ()
    with pytest.raises(KeyError):
        panel.confirmations.confirm(token)


@pytest.mark.parametrize("token", [None, "", 7, [], 1.5, True])
def test_confirm_pending_action_rejects_a_bad_token_without_running_anything(
    qapp, tmp_path, monkeypatch, token
) -> None:
    panel = _gated_panel(qapp, tmp_path, monkeypatch)

    with pytest.raises(ValueError):
        panel.confirmations.confirm(token)

    assert panel.confirmations.pending_tokens() == ()


def test_confirm_pending_action_reports_an_unknown_token(
    qapp, tmp_path, monkeypatch
) -> None:
    panel = _gated_panel(qapp, tmp_path, monkeypatch)

    with pytest.raises(KeyError):
        panel.confirmations.confirm("never-issued")


def test_detaching_the_service_drops_pending_confirmations(
    qapp, tmp_path, monkeypatch
) -> None:
    """A token must never outlive the service that issued it."""
    from src.shared.python.ai.types import ToolCall

    panel = _gated_panel(qapp, tmp_path, monkeypatch)
    panel._execute_provider_tool_call(ToolCall("call-1", "host.simulation.run", {}))
    assert panel.confirmations.pending_tokens()

    panel.set_action_service(None)

    assert panel.confirmations.pending_tokens() == ()


def test_ungated_action_runs_without_producing_a_chip(
    qapp, tmp_path, monkeypatch
) -> None:
    """Only confirmation-gated actions become chips."""
    from src.shared.python.ai.types import ToolCall

    panel = _panel(qapp, tmp_path, monkeypatch)
    host = _Host()
    panel.set_action_service(
        create_launcher_action_service(launcher=_Launcher(), embedded_host=host)
    )
    chips: list[Any] = []
    panel.action_confirmation_requested.connect(lambda _token, chip: chips.append(chip))

    result = panel._execute_provider_tool_call(
        ToolCall("call-1", "subtab.focus", {"tab_id": "workspace"})
    )

    assert result.success is True
    assert host.focused == ["workspace"]
    assert chips == []
    assert panel.confirmations.pending_tokens() == ()


def test_pending_confirmations_are_independent_per_action(
    qapp, tmp_path, monkeypatch
) -> None:
    """Two gated calls produce two independently consumable chips."""
    from src.shared.python.ai.types import ToolCall

    panel = _gated_panel(qapp, tmp_path, monkeypatch)
    panel._execute_provider_tool_call(ToolCall("a", "host.simulation.run", {}))
    panel._execute_provider_tool_call(
        ToolCall("b", "host.simulation.configure", {"timestep": 0.01})
    )

    first, second = panel.confirmations.pending_tokens()
    assert first != second

    panel.confirmations.decline(first)
    assert panel.confirmations.pending_tokens() == (second,)


def _audit_records(tmp_path) -> list[dict[str, Any]]:  # noqa: ANN001
    path = tmp_path / "sidekick_action_audit.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_gated_provider_attempt_is_audited_before_chip_is_parked(
    qapp, tmp_path, monkeypatch
) -> None:
    """The unconfirmed attempt goes through the service (audit/policy/schema)
    first; a chip is parked only because missing confirmation was the sole
    refusal reason (#17529 review)."""
    from src.shared.python.ai.types import ToolCall

    panel = _gated_panel(qapp, tmp_path, monkeypatch)
    chips: list[Any] = []
    panel.action_confirmation_requested.connect(lambda _t, chip: chips.append(chip))

    result = panel._execute_provider_tool_call(
        ToolCall("call-1", "host.simulation.run", {"_confirmed": True})
    )

    assert result.success is False
    assert "confirm" in (result.error or "").lower()
    assert len(chips) == 1
    assert panel.confirmations.pending_tokens()
    records = _audit_records(tmp_path)
    assert [(r["action_id"], r["ok"]) for r in records] == [
        ("host.simulation.run", False)
    ]


def test_destructive_action_outside_allowlist_is_not_parked(
    qapp, tmp_path, monkeypatch
) -> None:
    """A policy-forbidden destructive call gets the policy error, no chip."""
    from src.shared.python.ai.types import ToolCall

    panel = _panel(qapp, tmp_path, monkeypatch)
    panel.set_action_service(
        create_launcher_action_service(launcher=_Launcher(), embedded_host=_Host())
    )
    chips: list[Any] = []
    panel.action_confirmation_requested.connect(lambda _t, chip: chips.append(chip))

    result = panel._execute_provider_tool_call(
        ToolCall("call-1", "subtab.state_profile.delete", {"name": "p1"})
    )

    assert result.success is False
    assert "not in allowlist" in (result.error or "")
    assert chips == []
    assert panel.confirmations.pending_tokens() == ()
    assert [(r["action_id"], r["ok"]) for r in _audit_records(tmp_path)] == [
        ("subtab.state_profile.delete", False)
    ]


def test_destructive_action_with_invalid_params_is_not_parked(
    qapp, tmp_path, monkeypatch
) -> None:
    """Schema failure surfaces to the model immediately; no doomed chip."""
    from src.shared.python.ai.types import ToolCall

    panel = _gated_panel(qapp, tmp_path, monkeypatch)
    chips: list[Any] = []
    panel.action_confirmation_requested.connect(lambda _t, chip: chips.append(chip))

    result = panel._execute_provider_tool_call(
        ToolCall("call-1", "host.simulation.configure", {"timestep": "abc"})
    )

    assert result.success is False
    assert "params validation failed" in (result.error or "")
    assert chips == []
    assert panel.confirmations.pending_tokens() == ()
    assert [(r["action_id"], r["ok"]) for r in _audit_records(tmp_path)] == [
        ("host.simulation.configure", False)
    ]


def test_pending_confirmations_are_bounded(qapp, tmp_path, monkeypatch) -> None:
    """Repeated gated calls cannot grow the ledger without limit."""
    from src.shared.python.ai.gui._panel_confirmations import MAX_PENDING_CONFIRMATIONS
    from src.shared.python.ai.types import ToolCall

    panel = _gated_panel(qapp, tmp_path, monkeypatch)
    for i in range(MAX_PENDING_CONFIRMATIONS + 2):
        panel._execute_provider_tool_call(
            ToolCall(f"call-{i}", "host.simulation.run", {})
        )
    assert len(panel.confirmations.pending_tokens()) == MAX_PENDING_CONFIRMATIONS


def test_ledger_requires_a_callable_dispatch() -> None:
    from src.shared.python.ai.gui._panel_confirmations import ActionConfirmationLedger

    for bad in (None, 3, "dispatch"):
        with pytest.raises(TypeError):
            ActionConfirmationLedger(bad)  # type: ignore[arg-type]


class _ClassifierService:
    """Minimal service double for ``is_unconfirmed_refusal`` verdicts."""

    def __init__(self, descriptor: Any, policy: Any = None) -> None:
        self._descriptor = descriptor
        self._policy = policy

    def list_actions(self) -> tuple[Any, ...]:
        return (self._descriptor,)


def _classifier_ledger() -> Any:
    from src.shared.python.ai.gui._panel_confirmations import ActionConfirmationLedger

    return ActionConfirmationLedger(lambda _aid, _params: None)  # type: ignore[arg-type]


def test_classifier_parks_only_when_confirmation_is_the_sole_refusal() -> None:
    """Policy probe: confirmed allowed + unconfirmed denied parks; a
    policy that also denies the confirmed call (allowlist) does not."""
    from src.shared.python.sidekick.agent.action_contracts import (
        ActionDescriptor,
        ActionResult,
    )

    descriptor = ActionDescriptor(
        action_id="host.simulation.run",
        summary="run",
        params_schema={
            "type": "object",
            "properties": {"timestep": {"type": "number"}},
        },
        side_effects="destructive",
    )
    refusal = ActionResult(ok=False, error="forbidden by policy: ...")

    class _Policy:
        def __init__(self, confirmed_allowed: bool) -> None:
            self._confirmed_allowed = confirmed_allowed

        def decide(self, _desc: Any, params: Any) -> Any:
            allowed = self._confirmed_allowed and params.get("_confirmed") is True
            return types.SimpleNamespace(allowed=allowed)

    ledger = _classifier_ledger()
    allowlisted = _ClassifierService(descriptor, _Policy(confirmed_allowed=True))
    assert ledger.is_unconfirmed_refusal(
        "host.simulation.run", {}, allowlisted, refusal
    )
    denied = _ClassifierService(descriptor, _Policy(confirmed_allowed=False))
    assert not ledger.is_unconfirmed_refusal("host.simulation.run", {}, denied, refusal)
    # Schema-invalid params never park, even with an allowing policy probe.
    assert not ledger.is_unconfirmed_refusal(
        "host.simulation.run", {"timestep": "abc"}, allowlisted, refusal
    )


def test_classifier_without_policy_matches_only_pinned_handler_refusals() -> None:
    """No policy: only the pinned handlers' confirmation refusals park."""
    from src.shared.python.sidekick.agent.action_contracts import (
        ActionDescriptor,
        ActionResult,
    )

    descriptor = ActionDescriptor(
        action_id="host.simulation.run",
        summary="run",
        params_schema={"type": "object", "properties": {}},
        side_effects="destructive",
    )
    service = _ClassifierService(descriptor)
    ledger = _classifier_ledger()
    pinned = ActionResult(
        ok=False,
        error="'host.simulation.run' requires confirmation; pass _confirmed=True",
    )
    assert ledger.is_unconfirmed_refusal("host.simulation.run", {}, service, pinned)
    other = ActionResult(
        ok=False, error="no host port registered; host actions unavailable"
    )
    assert not ledger.is_unconfirmed_refusal("host.simulation.run", {}, service, other)
    ok_result = ActionResult(ok=True, value=1)
    assert not ledger.is_unconfirmed_refusal(
        "host.simulation.run", {}, service, ok_result
    )
