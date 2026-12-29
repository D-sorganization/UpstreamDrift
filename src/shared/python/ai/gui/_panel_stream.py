"""UpstreamDrift tool continuations for the Sidekick panel (#17305)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from shared.python.ai.exceptions import AIError as SharedAIError
from src.shared.python.ai.exceptions import AIError
from src.shared.python.ai.gui.assistant_widgets import StreamWorker
from src.shared.python.ai.types import ConversationContext, ToolCall, ToolResult
from src.shared.python.logging_pkg.logging_config import get_logger

if TYPE_CHECKING:
    from src.shared.python.ai.adapters.base import BaseAgentAdapter

logger = get_logger(__name__)

# Tools can be imported through either package prefix by the launcher.
TOOL_ERRORS = (
    AIError,
    SharedAIError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)

# ``register_panel_tools`` shims that answer "Executed ..." and run nothing;
# they must never be dispatched as if work ran.
PLACEHOLDER_TOOLS = frozenset({"claude_cli", "codex_cli", "cline_cli"})


def screen_provider_tool_call(
    tool_call: ToolCall,
) -> tuple[dict[str, Any], ToolResult | None]:
    """Screen one provider tool call before a panel dispatches it.

    Returns:
        ``(arguments, refusal)``. ``refusal`` is a failed ToolResult when
        the call is unnamed or names a placeholder tool, otherwise ``None``
        and ``arguments`` is a copy without the ``_confirmed`` flag, which
        only a user action may supply.
    """
    if not isinstance(tool_call.name, str) or not tool_call.name:
        error = "tool call has no name"
    elif tool_call.name in PLACEHOLDER_TOOLS:
        error = f"{tool_call.name} is not available in this chat"
    else:
        arguments = dict(tool_call.arguments or {})
        arguments.pop("_confirmed", None)
        return arguments, None
    return {}, ToolResult(tool_call_id=tool_call.id, success=False, error=error)


PATH_ARGUMENTS: dict[str, str] = {
    "read_file": "file_path",
    "list_directory": "directory_path",
}


def discover_project_root(start: Path) -> Path:
    """Find a nearby project root for repository instruction loading."""
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists() or (candidate / "AGENTS.md").is_file():
            return candidate
    return current


def resolve_path_in_project(project_root: Path | str, requested: str) -> str:
    """Resolve a model-supplied path inside the project folder.

    Raises:
        ValueError: If the path leaves the project folder.
    """
    root = Path(project_root).resolve()
    path = (root / requested).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{requested} is outside the project folder")
    return str(path)


def execute_registry_tool_call(
    registry: Any,
    tool_call: ToolCall,
    arguments: dict[str, Any],
    *,
    access_mode: Any,
    project_root: Path | str,
    rag_enabled: bool = True,
    max_expertise: int = 4,
) -> ToolResult:
    """Enforce access mode, confirmation, and project-path confinement."""
    from src.shared.python.ai.access_policy import allowed_tools_for_access_mode

    # Re-evaluate permissions at dispatch, even for calls the provider
    # invented or retained from a turn with broader access.
    allowed = allowed_tools_for_access_mode(
        registry,
        access_mode,
        rag_enabled=rag_enabled,
        max_expertise=max_expertise,
    )
    tool = next((t for t in allowed if t.name == tool_call.name), None)
    if tool is None:
        return ToolResult(
            tool_call_id=tool_call.id,
            success=False,
            error="Unknown or disallowed tool",
        )
    if tool.requires_confirmation:
        return ToolResult(
            tool_call_id=tool_call.id,
            success=False,
            error="Tool requires user confirmation",
        )
    path_argument = PATH_ARGUMENTS.get(tool_call.name)
    if path_argument is not None and (
        path_argument in arguments or tool_call.name == "list_directory"
    ):
        try:
            arguments[path_argument] = resolve_path_in_project(
                project_root, str(arguments.get(path_argument, "."))
            )
        except ValueError as exc:
            return ToolResult(tool_call_id=tool_call.id, success=False, error=str(exc))
    return registry.execute(tool_call.name, arguments, tool_call.id)


class PanelStreamWorker(StreamWorker):
    """Worker thread for streaming AI responses.

    When a ``tool_executor`` is supplied, streamed tool calls are assembled
    (both populated ``tool_calls`` and fragmented OpenAI-style
    ``tool_call_delta`` dicts), dispatched through the executor, and their
    results appended to the conversation context before a continuation
    pass, bounded by ``max_tool_rounds`` provider passes. Without an
    executor the worker keeps the legacy single-pass behaviour.
    """

    def __init__(
        self,
        adapter: BaseAgentAdapter,
        message: str,
        context: ConversationContext,
        tools: list[Any],
        *,
        tool_executor: Callable[[ToolCall], ToolResult] | None = None,
        max_tool_rounds: int = 5,
    ) -> None:
        if tool_executor is not None and not callable(tool_executor):
            raise TypeError("tool_executor must be callable or None")
        if (
            isinstance(max_tool_rounds, bool)
            or not isinstance(max_tool_rounds, int)
            or max_tool_rounds < 1
        ):
            raise ValueError("max_tool_rounds must be a positive int")
        super().__init__(adapter, message, context, tools)
        self._tool_executor = tool_executor
        self._max_tool_rounds = max_tool_rounds

    def run(self) -> None:
        """Execute streaming in background thread."""
        if self._tool_executor is None:
            # Legacy single pass, but catch the full TOOL_ERRORS set (the
            # base worker only catches Runtime/Value/OSError, which drops
            # AIProviderError subclasses on this path).
            try:
                for chunk in self._adapter.stream_response(
                    self._message, self._context, self._tools
                ):
                    if chunk.content:
                        self.chunk_received.emit(chunk.content)
            except TOOL_ERRORS as e:
                logger.exception("Streaming error")
                self.error.emit(str(e))
            finally:
                self.finished.emit()
            return
        try:
            message = self._message
            # Continuation passes pass an empty current message: the tool
            # exchange already lives in the context, and adapters append
            # the current message last, so re-sending the user text would
            # place it after the tool results.
            for _round in range(self._max_tool_rounds):
                content_parts: list[str] = []
                direct_calls: list[ToolCall] = []
                pending: dict[int, dict[str, str]] = {}
                for chunk in self._adapter.stream_response(
                    message,
                    self._context,
                    self._tools,
                ):
                    if chunk.content:
                        self.chunk_received.emit(chunk.content)
                        content_parts.append(chunk.content)
                    for tool_call in getattr(chunk, "tool_calls", None) or []:
                        direct_calls.append(_coerce_tool_call(tool_call))
                    _absorb_tool_call_delta(
                        getattr(chunk, "tool_call_delta", None), pending
                    )
                calls, malformed = _assemble_tool_calls(direct_calls, pending)
                if not calls:
                    break
                self._context.add_assistant_message(
                    "".join(content_parts), tool_calls=calls
                )
                for tool_call in calls:
                    result = self._execute_one(tool_call, malformed)
                    self._context.add_tool_result(
                        tool_call.id, _tool_result_text(result)
                    )
                message = ""
            else:
                self.error.emit(
                    "Tool round limit reached before the assistant answered."
                )
        except TOOL_ERRORS as e:
            logger.exception("Streaming error")
            self.error.emit(str(e))
        finally:
            self.finished.emit()

    def _execute_one(
        self, tool_call: ToolCall, malformed: dict[str, str]
    ) -> ToolResult:
        """Run one tool call, converting every failure into a ToolResult."""
        if tool_call.id in malformed:
            return ToolResult(
                tool_call_id=tool_call.id,
                success=False,
                error=f"malformed tool arguments: {malformed[tool_call.id]}",
            )
        assert self._tool_executor is not None  # noqa: S101 - guarded by run()
        try:
            result = self._tool_executor(tool_call)
        except TOOL_ERRORS as exc:
            logger.exception("Tool execution failed")
            return ToolResult(tool_call_id=tool_call.id, success=False, error=str(exc))
        # The pinned registry and the panel may import distinct ToolResult
        # classes. Validate the response contract and bind it to this call.
        if (
            getattr(result, "tool_call_id", None) != tool_call.id
            or not isinstance(getattr(result, "success", None), bool)
            or not hasattr(result, "result")
            or not hasattr(result, "error")
        ):
            return ToolResult(
                tool_call_id=tool_call.id,
                success=False,
                error="tool executor returned a non-ToolResult",
            )
        return result


def _coerce_tool_call(raw: Any) -> ToolCall:
    """Accept a ToolCall or a duck-typed lookalike from an adapter."""
    if isinstance(raw, ToolCall):
        return raw
    arguments = getattr(raw, "arguments", {})
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be a JSON object")
    return ToolCall(
        id=str(getattr(raw, "id", "") or ""),
        name=str(getattr(raw, "name", "") or ""),
        arguments=dict(arguments),
    )


def _absorb_tool_call_delta(delta: Any, pending: dict[int, dict[str, str]]) -> None:
    """Fold one streamed tool-call delta fragment into ``pending``."""
    if not isinstance(delta, dict):
        return
    for entry in delta.get("tool_calls") or []:
        if not isinstance(entry, dict):
            continue
        index = entry.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            index = len(pending)
        slot = pending.setdefault(index, {"id": "", "name": "", "arguments": ""})
        if entry.get("id"):
            slot["id"] = str(entry["id"])
        function = entry.get("function") or {}
        if isinstance(function, dict):
            if function.get("name"):
                slot["name"] = str(function["name"])
            if function.get("arguments"):
                slot["arguments"] += str(function["arguments"])


def _assemble_tool_calls(
    direct_calls: list[ToolCall], pending: dict[int, dict[str, str]]
) -> tuple[list[ToolCall], dict[str, str]]:
    """Merge direct and delta-assembled calls; report malformed arguments."""
    calls = list(direct_calls)
    malformed: dict[str, str] = {}
    seen_ids = {call.id for call in calls if call.id}
    for index in sorted(pending):
        slot = pending[index]
        if not slot["name"]:
            continue
        call_id = slot["id"] or f"tc_{index}"
        if call_id in seen_ids:
            continue
        seen_ids.add(call_id)
        raw_arguments = slot["arguments"].strip()
        if not raw_arguments:
            arguments: dict[str, Any] = {}
        else:
            try:
                parsed = json.loads(raw_arguments)
            except json.JSONDecodeError as exc:
                malformed[call_id] = str(exc)
                arguments = {}
            else:
                if isinstance(parsed, dict):
                    arguments = parsed
                else:
                    malformed[call_id] = "arguments are not a JSON object"
                    arguments = {}
        calls.append(ToolCall(id=call_id, name=slot["name"], arguments=arguments))
    return calls, malformed


def _tool_result_text(result: ToolResult) -> str:
    """Render a ToolResult as the content of a context tool message."""
    if not result.success:
        return f"error: {result.error or 'tool execution failed'}"
    if isinstance(result.result, str):
        return result.result
    return json.dumps(result.result, default=str)
