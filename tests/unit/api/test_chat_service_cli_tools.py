"""Host tool use through subscription CLI backends (#17303)."""

from __future__ import annotations

import asyncio
import importlib
import re
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

pytestmark = pytest.mark.unit

_ADAPTERS = "src.shared.python.ai.adapters"
_NONCE_RE = re.compile(r'<sidekick_tool_call nonce="([0-9a-f]+)">')


class _CliStyleFakeAdapter:
    """Mirror the CLI adapters: one prompt string in, whole tool calls out."""

    PROVIDER_NAME = "claude_code"

    def __init__(self) -> None:
        self.messages: list[str] = []
        self.context_roles: list[list[str]] = []

    def stream_response(
        self, message: str, context: Any, tools: list[Any]
    ) -> Iterator[Any]:
        if not message.strip():
            raise ValueError("message must be a non-empty string")
        assert tools, "host tools must reach the adapter"
        self.messages.append(message)
        self.context_roles.append([m.role for m in context.messages])
        if len(self.messages) > 1:
            yield SimpleNamespace(content="done", tool_call_delta=None)
            return
        for call_id, value in (("c1", 1), ("c2", 2)):
            call = {"id": call_id, "name": "probe", "arguments": {"a": value}}
            yield SimpleNamespace(content="", tool_call_delta=call)


def _service(tmp_path: Path, adapter: Any) -> tuple[Any, Any]:
    from src.api.services.chat_service import ChatService
    from src.shared.python.ai.adapters.base import ToolDeclaration

    with patch.object(ChatService, "_load_adapter"):
        svc = ChatService()
    svc.PERSIST_DIR = tmp_path / "chat_sessions"
    svc._adapter = adapter
    svc._tool_declarations = [
        ToolDeclaration("probe", "Probe.", {"a": {"type": "integer"}}, ["a"])
    ]
    svc._tool_registry = MagicMock()
    svc._tool_registry.get_tool.return_value = SimpleNamespace(
        requires_confirmation=False
    )
    svc._tool_registry.execute.return_value = SimpleNamespace(
        success=True, result="42", error=None
    )
    ctx = svc.get_or_create_session(None)
    svc.add_user_message(ctx.session_id, "please probe")
    return svc, ctx


def _collect(svc: Any, session_id: str) -> list[Any]:
    async def _run() -> list[Any]:
        return [item async for item in svc.stream_response(session_id)]

    return asyncio.run(_run())


def test_chat_loop_runs_tools_for_cli_style_adapter(tmp_path: Path) -> None:
    adapter = _CliStyleFakeAdapter()
    svc, ctx = _service(tmp_path, adapter)

    items = _collect(svc, ctx.session_id)

    assert items[-1] == "done"
    executed = [call.args for call in svc._tool_registry.execute.call_args_list]
    assert executed == [("probe", {"a": 1}), ("probe", {"a": 2})]
    # The user turn is the prompt, not also a duplicate in the history.
    assert adapter.messages[0] == "please probe"
    assert "user" not in adapter.context_roles[0]
    assert adapter.context_roles[1][-3:] == ["assistant", "tool", "tool"]
    assert [m.role for m in ctx.messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]


@pytest.mark.parametrize(
    ("module", "class_name"),
    [
        ("claude_code_adapter", "ClaudeCodeAdapter"),
        ("codex_cli_adapter", "CodexCliAdapter"),
        ("gemini_cli_adapter", "GeminiCliAdapter"),
        ("antigravity_cli_adapter", "AntigravityCliAdapter"),
    ],
)
def test_pinned_cli_adapter_completes_host_tool_turn(
    tmp_path: Path, module: str, class_name: str
) -> None:
    """The pinned adapter offers host tools and its calls reach the registry."""
    loaded = importlib.import_module(f"{_ADAPTERS}.{module}")
    assert "ud-tools" in Path(loaded.__file__ or "").parts
    adapter = getattr(loaded, class_name)()
    adapter.binary = "/usr/bin/fake-cli"
    prompts: list[str] = []

    def _fake_cli(*_args: Any, **kwargs: Any) -> Any:
        prompts.append(kwargs["prompt"])
        stdout = "all done"
        if len(prompts) == 1:
            nonce = _NONCE_RE.findall(prompts[0])[0]
            stdout = (
                f'<sidekick_tool_call nonce="{nonce}">'
                '{"action_id":"probe","params":{"a":7}}</sidekick_tool_call>'
            )
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    send_module = importlib.import_module(type(adapter).send_message.__module__)
    svc, ctx = _service(tmp_path, adapter)
    with patch.object(send_module, "invoke_cli_subprocess_for_adapter", _fake_cli):
        items = _collect(svc, ctx.session_id)

    assert items[-1] == "all done"
    svc._tool_registry.execute.assert_called_once_with("probe", {"a": 7})
    assert "Tool: 42" in prompts[1]


def test_pinned_cli_adapter_helper_imports_are_registered() -> None:
    """Every Tools-only ai.adapters helper imported by a pinned adapter is registered."""
    import ast

    from src.shared.python.ud_import_alias_policy import PINNED_TOOLS_MODULES

    repo_root = Path(__file__).resolve().parents[3]
    ud_adapters = repo_root / "src" / "shared" / "python" / "ai" / "adapters"
    tools_adapters = (
        repo_root
        / "vendor"
        / "ud-tools"
        / "src"
        / "shared"
        / "python"
        / "ai"
        / "adapters"
    )
    prefix = "shared.python.ai.adapters."

    missing: dict[str, set[str]] = {}
    for entry in sorted(PINNED_TOOLS_MODULES):
        if not entry.startswith("ai.adapters."):
            continue
        mod_name = entry.removeprefix("ai.adapters.")
        source = (tools_adapters / f"{mod_name}.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            if not node.module.startswith(prefix):
                continue
            dep = node.module.removeprefix(prefix).split(".")[0]
            if not (ud_adapters / f"{dep}.py").is_file() and (
                f"ai.adapters.{dep}" not in PINNED_TOOLS_MODULES
            ):
                missing.setdefault(f"ai.adapters.{dep}", set()).add(entry)

    assert not missing, (
        f"Tools-only ai.adapters helpers missing from PINNED_TOOLS_MODULES: {missing}"
    )

    for helper in ("cli_hygiene", "cli_prompt_delivery", "cli_wait_clock"):
        canonical = importlib.import_module(f"shared.python.ai.adapters.{helper}")
        legacy = importlib.import_module(f"src.shared.python.ai.adapters.{helper}")
        assert canonical is legacy
        assert "ud-tools" in Path(canonical.__file__ or "").parts
