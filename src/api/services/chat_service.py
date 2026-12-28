"""Server-side AI chat session manager.

Holds conversation contexts in-memory, delegates AI inference to the
configured adapter (Ollama/OpenAI/Anthropic/Gemini), and persists
sessions to disk for cross-process sharing.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from src.shared.python.app_state import get_state_logger
from src.shared.python.core.contracts import precondition
from src.shared.python.core.error_utils import InvalidRequestError
from src.shared.python.logging_pkg.logging_config import get_logger

if TYPE_CHECKING:
    from src.shared.python.ai.adapters.base import BaseAgentAdapter
    from src.shared.python.ai.types import ConversationContext

logger = get_logger(__name__)

UTC = timezone.utc

#: Decides whether a confirmation-gated tool may run:
#: ``(session_id, tool_name, arguments) -> approved``.
ToolApprover = Callable[[str, str, dict[str, Any]], bool]

#: Tools that spawn external processes but whose Tools-side registrars do not
#: set ``requires_confirmation``; the chat host gates them itself (#17304).
_PROCESS_SPAWNING_TOOLS = frozenset({"start_engine", "claude_ask"})


def _assert_json_serialisable(metadata: dict[str, Any]) -> None:
    """Raise ``ValueError`` naming the first metadata key that is not JSON-safe."""
    for key, value in metadata.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"session metadata key {key!r} is not JSON-serialisable "
                f"({type(value).__name__}); keep runtime-only state out of "
                "persisted metadata"
            ) from exc


class ChatService:
    """Server-side chat session manager.

    Manages conversation contexts in-memory with TTL eviction,
    persists to ~/.golf_modeling_suite/chat_sessions/ on each message,
    and delegates AI inference to the configured adapter.
    """

    MAX_SESSIONS = 50
    SESSION_TTL_SECONDS = 7200  # 2 hours
    PERSIST_DIR = Path.home() / ".golf_modeling_suite" / "chat_sessions"
    #: Adapter turns that may request tools for a single user message (#17304).
    MAX_TOOL_ROUNDS = 10

    def __init__(
        self,
        app_state_provider: Callable[[], dict[str, Any]] | None = None,
        tool_approver: ToolApprover | None = None,
    ) -> None:
        """Create the service.

        Args:
            app_state_provider: Returns the app state injected into each chat.
            tool_approver: Approves tools flagged ``requires_confirmation``.
                Without one, those tools are refused (fail closed). It is
                called on the stream worker thread.

        Raises:
            TypeError: If either argument is neither callable nor ``None``.
        """
        if tool_approver is not None and not callable(tool_approver):
            raise TypeError("tool_approver must be a callable returning a bool")
        self._tool_approver = tool_approver
        if app_state_provider is not None and not callable(app_state_provider):
            raise TypeError(
                "app_state_provider must be a callable returning a dict, or None"
            )
        self._app_state_provider = app_state_provider
        self._sessions: OrderedDict[str, ConversationContext] = OrderedDict()
        self._timestamps: dict[str, float] = {}
        self._adapter: BaseAgentAdapter | None = None
        # Human-readable reason when no chat backend could be loaded.
        self._backend_error: str | None = None
        self._lock = threading.Lock()

        # Pinned Tools registrars type-check against the canonical Tools
        # ``ToolRegistry``; UD's ``src.shared.python.ai`` copy is a distinct
        # class, so build the registry from the canonical spelling (UD #12893).
        from shared.python.ai.sample_tools import register_golf_suite_tools
        from shared.python.ai.tool_registry import ToolRegistry

        from src.sim_run.chat_tools import (
            RETIRED_STUB_TOOLS,
            register_sim_run_chat_tools,
        )

        golf_suite = ToolRegistry()
        register_golf_suite_tools(golf_suite)
        self._tool_registry = ToolRegistry()
        for tool in golf_suite.list_tools():
            if tool.name not in RETIRED_STUB_TOOLS:
                self._tool_registry.register_tool(tool)
        register_sim_run_chat_tools(self._tool_registry)
        self._register_canonical_core_retrieval_tool()
        for tool in self._tool_registry.list_tools():
            if tool.name in _PROCESS_SPAWNING_TOOLS:
                tool.requires_confirmation = True
        self._tool_declarations = self._build_tool_declarations()

        self._load_adapter()

    def _register_canonical_core_retrieval_tool(self) -> None:
        """Register the bounded Canonical Core docs/schema Q&A tool."""
        from shared.python.ai.tool_registry import ToolCategory
        from src.shared.python.canonical_core import answer_canonical_core_question

        self._tool_registry.register(
            name="answer_canonical_core_question",
            description=(
                "Answer Canonical Core setup questions from the bounded local "
                "docs/schema index. Returns deterministic text with source "
                "citations; does not write files or run commands."
            ),
            category=ToolCategory.EDUCATIONAL,
            expertise_level=1,
        )(answer_canonical_core_question)

    def _allowed_tools(self) -> list[Any]:
        """Return the registered tools the persisted access mode exposes.

        Unreadable settings (e.g. no Qt) expose no tools (fail closed).
        """
        from shared.python.ai.access_policy import allowed_tools_for_access_mode
        from src.shared.python.ai._settings_model import AISettings

        try:
            settings = AISettings.load()
        except ImportError as exc:
            logger.warning(
                "ChatService: AI settings unavailable (%s); exposing no tools", exc
            )
            return []
        return list(
            allowed_tools_for_access_mode(
                self._tool_registry,
                settings.access_mode,
                rag_enabled=settings.rag_enabled,
            )
        )

    def _tool_refusal(
        self, session_id: str, name: str, arguments: dict[str, Any]
    ) -> str | None:
        """Return why tool ``name`` must not run, or ``None`` when it may.

        A model can request a tool it was never offered, so the access mode is
        enforced here as well as in the declarations.
        """
        if name not in {declared.name for declared in self._tool_declarations}:
            return f"Tool '{name}' is not available in the current chat access mode."
        lookup = getattr(self._tool_registry, "get_tool", None)
        tool = lookup(name) if lookup is not None else None
        # Only an explicit ``True`` gates the call, so a registry without
        # ``get_tool`` (or a stand-in tool) is never read as gated (#17304).
        if getattr(tool, "requires_confirmation", False) is not True:
            return None
        if self._tool_approver is None:
            return (
                f"Tool '{name}' requires confirmation, but this chat has no way "
                "to approve it; it was not executed."
            )
        if not self._tool_approver(session_id, name, arguments):
            return f"Tool '{name}' requires confirmation and was declined."
        return None

    def _build_tool_declarations(self) -> list[Any]:
        """Build adapter declarations for the tools the access mode exposes."""
        from src.shared.python.ai.adapters.base import ToolDeclaration

        tool_declarations = []
        for t in self._allowed_tools():
            props = {p.name: p.to_json_schema() for p in t.parameters}
            reqs = [p.name for p in t.parameters if p.required]
            tool_declarations.append(
                ToolDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters=props,
                    required=reqs,
                )
            )
        return tool_declarations

    def _load_adapter(self) -> None:
        """Load AI adapter from persisted user settings."""
        try:
            from src.shared.python.ai.gui.settings_dialog import (
                AIProvider,
                AISettings,
                get_api_key,
            )

            settings = AISettings.load()

            if settings.provider == AIProvider.OLLAMA:
                from src.shared.python.ai.adapters.ollama_adapter import OllamaAdapter

                self._adapter = OllamaAdapter(
                    host=settings.ollama_host,
                    model=settings.model,
                )
            elif settings.provider == AIProvider.OPENAI:
                api_key = get_api_key(AIProvider.OPENAI)
                if api_key:
                    from src.shared.python.ai.adapters.openai_adapter import (
                        OpenAIAdapter,
                    )

                    self._adapter = OpenAIAdapter(api_key=api_key, model=settings.model)
            elif settings.provider == AIProvider.ANTHROPIC:
                api_key = get_api_key(AIProvider.ANTHROPIC)
                if api_key:
                    from src.shared.python.ai.adapters.anthropic_adapter import (
                        AnthropicAdapter,
                    )

                    self._adapter = AnthropicAdapter(
                        api_key=api_key, model=settings.model
                    )
            elif settings.provider == AIProvider.GEMINI:
                api_key = get_api_key(AIProvider.GEMINI)
                if api_key:
                    from src.shared.python.ai.adapters.gemini_adapter import (
                        GeminiAdapter,
                    )

                    self._adapter = GeminiAdapter(api_key=api_key, model=settings.model)
            else:
                self._adapter = self._load_subscription_cli_adapter(
                    settings.provider.name, settings.model
                )

            import os as _os

            env_provider = _os.environ.get("UPSTREAMDRIFT_AI_PROVIDER", "").strip()
            if env_provider:
                override = self._load_subscription_cli_adapter(
                    env_provider.lower(), getattr(settings, "model", None)
                )
                if override is not None:
                    self._adapter = override

            if self._adapter:
                logger.info("ChatService loaded adapter: %s", settings.provider.name)
            else:
                logger.warning(
                    "ChatService: no adapter configured, falling back to Ollama"
                )
                self._fallback_to_ollama()
        except ImportError as e:
            logger.warning(
                "ChatService: failed to load settings (%s), falling back to Ollama", e
            )
            self._fallback_to_ollama()

    def _load_subscription_cli_adapter(
        self, provider_key: str, model: str | None = None
    ) -> BaseAgentAdapter | None:
        """Load a subscription-authenticated CLI adapter (zero paid API keys)."""
        key = provider_key.strip().lower()
        if key in {"claude_cli", "claude_code", "claude"}:
            from src.shared.python.ai.adapters.claude_code_adapter import (
                ClaudeCodeAdapter,
            )

            return cast("BaseAgentAdapter", ClaudeCodeAdapter(model=model))
        if key in {"codex_cli", "codex"}:
            from src.shared.python.ai.adapters.codex_cli_adapter import CodexCliAdapter

            return cast("BaseAgentAdapter", CodexCliAdapter(model=model))
        if key in {"agy", "antigravity", "antigravity_cli", "gemini_cli"}:
            if key == "gemini_cli":
                logger.info(
                    "ChatService: provider 'gemini_cli' is deprecated; routing to 'agy'"
                )
            try:
                from src.shared.python.ai.adapters.antigravity_cli_adapter import (
                    AntigravityCliAdapter,
                )

                return cast("BaseAgentAdapter", AntigravityCliAdapter(model=model))
            except ImportError:
                from src.shared.python.ai.adapters.gemini_cli_adapter import (
                    GeminiCliAdapter,
                )

                return cast(
                    "BaseAgentAdapter", GeminiCliAdapter(binary="agy", model=model)
                )
        if key in {"cline_cli", "cline"}:
            from src.shared.python.ai.adapters.cline_adapter import ClineAdapter

            return ClineAdapter()
        return None

    def _fallback_to_ollama(self) -> None:
        """Fall back to default Ollama adapter.

        On failure the service has no usable chat backend; this surfaces a
        clear ``_backend_error`` state (see :attr:`adapter_available` and
        :attr:`backend_error`) rather than degrading silently.
        """
        try:
            from src.shared.python.ai.adapters.ollama_adapter import OllamaAdapter

            self._adapter = OllamaAdapter()
            self._backend_error = None
            logger.info("ChatService using default OllamaAdapter")
        except ImportError:
            self._adapter = None
            self._backend_error = (
                "No chat backend available: failed to import the fallback "
                "Ollama adapter. Configure an AI provider in Settings > AI."
            )
            logger.exception("ChatService: could not create fallback adapter")

    @property
    def adapter_available(self) -> bool:
        """Whether a usable chat backend adapter is loaded."""
        return self._adapter is not None

    @property
    def backend_error(self) -> str | None:
        """Reason no chat backend is available, or ``None`` when one is."""
        return self._backend_error

    def _build_app_state_message(self) -> Any | None:
        """Build a system :class:`Message` containing the current app state.

        Returns ``None`` when no provider is configured or when the provider
        raises an exception (degraded gracefully — chat continues).

        Returns:
            A ``Message(role="system", ...)`` instance, or ``None``.
        """
        if self._app_state_provider is None:
            return None
        try:
            state = self._app_state_provider()
            content = "Current application state:\n" + json.dumps(
                state, indent=2, default=str
            )
            from src.shared.python.ai.types import Message

            return Message(role="system", content=content)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "ChatService: app_state_provider raised %s — skipping state injection",
                exc,
            )
            return None

    def get_or_create_session(self, session_id: str | None) -> ConversationContext:
        """Return existing session or create a new one."""
        from src.shared.python.ai.types import ConversationContext

        with self._lock:
            self._cleanup_expired()

            if session_id and session_id in self._sessions:
                self._timestamps[session_id] = time.monotonic()
                return self._sessions[session_id]

            # Try loading from disk
            if session_id:
                ctx = self._load_session(session_id)
                if ctx:
                    self._sessions[session_id] = ctx
                    self._timestamps[session_id] = time.monotonic()
                    return ctx

            # Create new session
            ctx = ConversationContext()
            self._sessions[ctx.session_id] = ctx
            self._timestamps[ctx.session_id] = time.monotonic()

            # Evict oldest if adding pushed us over max
            while len(self._sessions) > self.MAX_SESSIONS:
                oldest_sid, _ = self._sessions.popitem(last=False)
                self._timestamps.pop(oldest_sid, None)

            logger.info("ChatService: created session %s", ctx.session_id)
            return ctx

    @precondition(
        lambda self, session_id, message, engine_context=None: (
            session_id is not None and len(session_id) > 0
        ),
        "Session ID must be a non-empty string",
    )
    @precondition(
        lambda self, session_id, message, engine_context=None: (
            message is not None and len(message) > 0
        ),
        "Message must be a non-empty string",
    )
    def add_user_message(
        self,
        session_id: str,
        message: str,
        engine_context: str | Mapping[str, Any] | None = None,
    ) -> str:
        """Add a user message to the session and return a message ID."""
        with self._lock:
            ctx = self._sessions.get(session_id)
            if not ctx:
                raise InvalidRequestError(f"Session {session_id} not found")

            # Store engine and typed host context metadata if provided (#17307)
            content = message
            if isinstance(engine_context, Mapping):
                eng = engine_context.get("engine_context")
                if isinstance(eng, str) and eng:
                    ctx.metadata["last_engine"] = eng
                host_ctx = engine_context.get("host_context")
                if isinstance(host_ctx, Mapping) and host_ctx:
                    ctx.metadata["host_context"] = dict(host_ctx)
            elif engine_context:
                ctx.metadata["last_engine"] = engine_context

            ctx.add_user_message(content)
            self._persist_session(session_id)

        get_state_logger().log_event(
            "chat.message_sent",
            {"session_id": session_id, "role": "user"},
        )
        return str(uuid.uuid4().hex[:12])

    @precondition(
        lambda self, session_id: session_id is not None and len(session_id) > 0,
        "Session ID must be a non-empty string",
    )
    async def stream_response(self, session_id: str) -> AsyncIterator[Any]:  # noqa: C901
        """Stream AI response chunks for the latest user message.

        Runs the synchronous adapter in a thread pool executor.
        """
        if not self._adapter:
            if self._backend_error:
                yield self._backend_error
            else:
                yield (
                    "I'm not connected to an AI provider. Please configure "
                    "one in the launcher Settings > AI."
                )
            return

        with self._lock:
            ctx = self._sessions.get(session_id)
            if not ctx:
                yield "Session not found."
                return

        temp_ctx = self._build_adapter_context(ctx)

        import queue

        chunk_queue: queue.Queue[Any] = queue.Queue()

        # Cancellation token (#6981): set by the async consumer's ``finally``
        # on client disconnect / generator close. The worker checks it in its
        # loops and exits promptly instead of pulling from the adapter and
        # persisting messages for an abandoned session, which previously left
        # the daemon thread orphaned and contending for ``self._lock``.
        stop_event = threading.Event()
        temp_ctx.metadata["stop_event"] = stop_event

        worker = _StreamWorker(
            service=self,
            ctx=ctx,
            temp_ctx=temp_ctx,
            session_id=session_id,
            chunk_queue=chunk_queue,
            stop_event=stop_event,
        )

        thread = threading.Thread(
            target=worker.run,
            name=f"ChatService-StreamWorker-{session_id}",
            daemon=True,
        )
        thread.start()

        # The ``finally`` below runs on normal completion, on consumer error,
        # and crucially when the client disconnects -- closing this async
        # generator (``aclose``) raises ``GeneratorExit`` at the ``yield``.
        # In every case we set the stop flag so the worker exits and then
        # join it (bounded), so no orphaned daemon thread is left behind
        # (#6981).
        try:
            while True:
                try:
                    item = await asyncio.to_thread(chunk_queue.get, timeout=60.0)
                except queue.Empty:
                    yield {
                        "type": "error",
                        "detail": "AI provider connection timed out. Please check that your AI backend (e.g. Ollama or API key configuration) is running and reachable.",
                    }
                    break
                except (FileNotFoundError, OSError):
                    break
                if item is None:
                    break
                yield item
        finally:
            stop_event.set()
            # ``stop_event`` is only observed between adapter chunks. A
            # provider parked inside a socket read (Ollama's
            # ``iter_lines()``, the OpenAI SDK stream iterator) never gets
            # there, so escalate by closing the provider stream itself --
            # otherwise the join below expires and the worker leaks (#9509).
            self._cancel_adapter_stream()
            thread.join(timeout=5.0)
            if thread.is_alive():
                logger.warning(
                    "ChatService stream worker for session %s did not exit "
                    "within 5s of cancellation; provider stream may not be "
                    "interruptible",
                    session_id,
                )

    def _build_adapter_context(self, ctx: ConversationContext) -> ConversationContext:
        """Copy ``ctx`` for the adapter, prepending engine/app-state system hints."""
        from src.shared.python.ai.types import ConversationContext, Message

        temp_messages = list(ctx.messages)
        engine = ctx.metadata.get("last_engine")
        if engine:
            system_hint = (
                f"The user is currently working in the {engine} physics engine. "
                "Tailor your responses to that context when relevant."
            )
            temp_messages.insert(0, Message(role="system", content=system_hint))

        host_ctx = ctx.metadata.get("host_context")
        if isinstance(host_ctx, Mapping) and host_ctx:
            pairs = ", ".join(f"{k}={v}" for k, v in host_ctx.items())
            temp_messages.insert(
                0,
                Message(role="system", content=f"Active host context: {pairs}."),
            )

        # Inject app state context if a provider is configured
        app_state_msg = self._build_app_state_message()
        if app_state_msg is not None:
            temp_messages.insert(0, app_state_msg)

        return ConversationContext(
            session_id=ctx.session_id,
            messages=temp_messages,
            user_expertise=ctx.user_expertise,
            # Shallow copy: runtime-only keys (the cancel ``stop_event``) are
            # injected into this copy and must never reach the live, persisted
            # session metadata (#12872).
            metadata=dict(ctx.metadata),
        )

    def _cancel_adapter_stream(self) -> None:
        """Force-close the adapter's in-flight stream, if it supports it.

        Adapters opt in via ``BaseAgentAdapter.cancel_stream``. Providers
        without an interruptible transport (CLI-backed adapters, test
        stubs) simply report that there was nothing to cancel.

        Postcondition: never raises -- this runs on the teardown path of an
        already-failing or already-abandoned stream.
        """
        adapter = self._adapter
        if adapter is None:
            return
        cancel = getattr(adapter, "cancel_stream", None)
        if not callable(cancel):
            return
        try:
            cancel()
        except (OSError, RuntimeError, ValueError, AttributeError) as exc:
            logger.debug("ChatService: adapter cancel_stream failed: %s", exc)

    def refresh_models(self) -> dict[str, Any]:
        """Poll the configured provider for available chat models.

        Returns a payload matching the ``ChatModelListResponse`` contract
        (Tools issue #2547 / PR #2566): a list of ``{"name", "provider",
        "display_name"}`` entries plus an ISO-8601 ``refreshed_at``
        timestamp. Failure to reach the provider is logged and yields an
        empty list — the chat session itself stays alive.
        """
        models: list[dict[str, Any]] = []
        provider_id = "unknown"
        adapter = self._adapter
        if adapter is not None:
            provider_id = type(adapter).__name__.replace("Adapter", "").lower()
            list_models = getattr(adapter, "list_available_models", None)
            if callable(list_models):
                try:
                    raw_models = list_models()
                except Exception as exc:  # noqa: BLE001
                    # Adapter may raise transport errors (AIConnectionError,
                    # OSError, httpx errors). Degrade gracefully so the chat
                    # session doesn't drop.
                    logger.warning(
                        "ChatService.refresh_models: %s.list_available_models "
                        "failed: %s",
                        type(adapter).__name__,
                        exc,
                    )
                    raw_models = []
                for entry in raw_models:
                    if isinstance(entry, str):
                        models.append(
                            {
                                "name": entry,
                                "provider": provider_id,
                                "display_name": None,
                            }
                        )
                    elif isinstance(entry, dict):
                        name = str(entry.get("name", ""))
                        if name:
                            models.append(
                                {
                                    "name": name,
                                    "provider": str(entry.get("provider", provider_id)),
                                    "display_name": entry.get("display_name"),
                                }
                            )
        return {
            "models": models,
            "refreshed_at": datetime.now(UTC).isoformat(),
        }

    async def run_codemap_rebuild(self) -> dict[str, Any]:
        """Run the in-tree codemap rebuild and return a status payload.

        Tools issue #2549 / PR #2567: handler for the chat ``index_codebase``
        WebSocket action. Wraps the existing
        ``src.shared.python.codemap.indexer.rebuild`` pathway and returns
        a dict shaped like ``ChatIndexStatusResponse``. Runs in a worker
        thread so the WebSocket loop stays responsive.
        """

        def _rebuild_in_thread() -> dict[str, Any]:
            try:
                from src.shared.python.codemap import discover_repo_root
                from src.shared.python.codemap.indexer import rebuild

                repo_root = discover_repo_root()
                stats = rebuild(repo_root)
                return {
                    "state": "complete",
                    "files_parsed": stats.files_parsed,
                    "symbols_inserted": stats.symbols_inserted,
                    "duration_seconds": float(stats.elapsed_s),
                    "error": None,
                }
            except Exception as exc:  # noqa: BLE001
                # Indexer can raise from import failures, sqlite errors, or
                # filesystem permission issues — treat all as soft errors
                # so the chat session stays alive.
                logger.warning(
                    "ChatService.run_codemap_rebuild failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                return {
                    "state": "error",
                    "files_parsed": 0,
                    "symbols_inserted": 0,
                    "duration_seconds": None,
                    "error": str(exc),
                }

        return await asyncio.to_thread(_rebuild_in_thread)

    def get_session_history(self, session_id: str) -> list[dict[str, Any]]:
        """Return message history for a session."""
        with self._lock:
            ctx = self._sessions.get(session_id)
            if not ctx:
                return []
            return [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.timestamp.isoformat(),
                }
                for msg in ctx.messages
            ]

    def list_sessions(self) -> list[dict[str, Any]]:
        """List all active sessions."""
        with self._lock:
            result = []
            for sid, ctx in self._sessions.items():
                engines = []
                if ctx.metadata.get("last_engine"):
                    engines.append(ctx.metadata["last_engine"])
                result.append(
                    {
                        "session_id": sid,
                        "message_count": len(ctx.messages),
                        "created_at": (
                            ctx.messages[0].timestamp.isoformat()
                            if ctx.messages
                            else ""
                        ),
                        "last_active": (
                            ctx.messages[-1].timestamp.isoformat()
                            if ctx.messages
                            else ""
                        ),
                        "engine_contexts": engines,
                    }
                )
            return result

    def _persist_session(self, session_id: str) -> None:
        """Save session to disk."""
        ctx = self._sessions.get(session_id)
        if not ctx:
            return
        try:
            # Postcondition guard (#12872): fail clearly, naming the key,
            # before any file is opened or truncated.
            _assert_json_serialisable(ctx.metadata)
            self.PERSIST_DIR.mkdir(parents=True, exist_ok=True)
            path = self.PERSIST_DIR / f"{session_id}.json"
            ctx.save_to_file(path)
        except (RuntimeError, ValueError, OSError) as e:
            logger.warning("Failed to persist session %s: %s", session_id, e)

    def _load_session(self, session_id: str) -> ConversationContext | None:
        """Load session from disk if it exists."""
        from src.shared.python.ai.types import ConversationContext

        path = self.PERSIST_DIR / f"{session_id}.json"
        if path.exists():
            try:
                return ConversationContext.load_from_file(path)
            except (RuntimeError, ValueError, OSError) as e:
                logger.warning("Failed to load session %s: %s", session_id, e)
        return None

    def _cleanup_expired(self) -> None:
        """Evict sessions exceeding TTL or max count."""
        now = time.monotonic()
        expired = [
            sid
            for sid, ts in self._timestamps.items()
            if now - ts > self.SESSION_TTL_SECONDS
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
            self._timestamps.pop(sid, None)

        # Evict oldest if over max
        while len(self._sessions) > self.MAX_SESSIONS:
            oldest_sid, _ = self._sessions.popitem(last=False)
            self._timestamps.pop(oldest_sid, None)


# Adapters that flatten each turn into a single CLI prompt.
_CLI_PROVIDER_NAMES = frozenset({"agy", "claude_code", "codex_cli", "gemini_cli"})
_CLI_CONTINUATION_PROMPT = (
    "Continue answering my last request using the tool results above."
)


class _StreamWorker:
    """Thread body that pumps adapter output (and tool calls) into a queue.

    Lifted out of the former ``ChatService.stream_response`` closure; all
    collaborators are passed explicitly. ``service`` is read lazily (adapter,
    tool registry, lock, persistence) so late rebinding by callers/tests keeps
    working exactly as it did with the closure.
    """

    def __init__(
        self,
        *,
        service: ChatService,
        ctx: ConversationContext,
        temp_ctx: ConversationContext,
        session_id: str,
        chunk_queue: Any,
        stop_event: threading.Event,
    ) -> None:
        if not session_id:
            raise ValueError("session_id must be a non-empty string")
        self._service = service
        self._ctx = ctx
        self._temp_ctx = temp_ctx
        self._session_id = session_id
        self._queue = chunk_queue
        self._stop = stop_event

    def run(self) -> None:
        """Thread target: stream turns until done, always emit the sentinel."""
        try:
            for _ in range(self._service.MAX_TOOL_ROUNDS):
                if self._stop.is_set() or not self._run_turn():
                    break
            else:
                self._finish_at_tool_limit()
        # Worker thread must survive any error to send the sentinel and avoid
        # hanging the queue consumer.
        except Exception as e:  # noqa: BLE001
            self._queue.put(f"\n[Error: {e}]")
            get_state_logger().log_exception(e, context="ChatService.stream_response")
        finally:
            self._queue.put(None)  # Sentinel

    def _finish_at_tool_limit(self) -> None:
        """End a turn that kept requesting tools with a visible final message."""
        if self._stop.is_set():
            return
        limit = self._service.MAX_TOOL_ROUNDS
        logger.warning("ChatService: stopped a chat turn after %d tool rounds", limit)
        message = (
            f"[Stopped: reached the tool-call limit of {limit} rounds for one "
            "message. Send another message to continue.]"
        )
        self._queue.put(f"\n{message}")
        with self._service._lock:
            self._ctx.add_assistant_message(message)
            self._service._persist_session(self._session_id)

    def _run_turn(self) -> bool:
        """Run one adapter turn; return True if another turn should follow."""
        current_response, tool_calls_accumulator = self._pull_adapter_chunks()

        if self._stop.is_set():
            # Abandoned mid-stream: do not take the lock to persist
            # messages for a session whose client has gone away.
            return False

        complete_response = "".join(current_response)
        tool_calls = self._build_tool_calls(tool_calls_accumulator)

        if complete_response or tool_calls:
            with self._service._lock:
                self._ctx.add_assistant_message(
                    complete_response, tool_calls=tool_calls
                )
                self._temp_ctx.add_assistant_message(
                    complete_response, tool_calls=tool_calls
                )
                self._service._persist_session(self._session_id)

        get_state_logger().log_event(
            "chat.response_received",
            {"session_id": self._session_id, "chars": len(complete_response)},
        )

        if not tool_calls:
            return False

        self._run_tool_calls(tool_calls)
        return True

    def _pull_adapter_chunks(self) -> tuple[list[str], dict[int, dict[str, Any]]]:
        """Stream one adapter turn into the queue; collect text and tool deltas."""
        current_response: list[str] = []
        tool_calls_accumulator: dict[int, dict[str, Any]] = {}

        adapter = self._service._adapter
        message, context = _adapter_turn_input(adapter, self._temp_ctx)
        for chunk in adapter.stream_response(  # type: ignore[union-attr]
            message,
            context,
            self._service._tool_declarations,
        ):
            if self._stop.is_set():
                # Consumer disconnected: stop pulling and let the
                # adapter generator close via its own ``finally``.
                break
            if chunk.content:
                self._queue.put(chunk.content)
                current_response.append(chunk.content)
            if chunk.tool_call_delta:
                _accumulate_tool_call_delta(
                    tool_calls_accumulator, chunk.tool_call_delta
                )
        return current_response, tool_calls_accumulator

    @staticmethod
    def _build_tool_calls(accumulator: dict[int, dict[str, Any]]) -> list[Any]:
        """Convert accumulated tool-call deltas into ``ToolCall`` objects."""
        from src.shared.python.ai.types import ToolCall

        tool_calls = []
        for tc_data in accumulator.values():
            try:
                args = json.loads(tc_data["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {"raw": tc_data["arguments"]}
            tool_calls.append(
                ToolCall(id=tc_data["id"], name=tc_data["name"], arguments=args)
            )
        return tool_calls

    def _record_tool_result(self, tool_call_id: str, result_str: str) -> None:
        with self._service._lock:
            self._ctx.add_tool_result(tool_call_id, result_str)
            self._temp_ctx.add_tool_result(tool_call_id, result_str)
            self._service._persist_session(self._session_id)

    def _run_tool_calls(self, tool_calls: list[Any]) -> None:
        """Execute each requested tool, emitting progress events to the queue."""
        for tc in tool_calls:
            if self._stop.is_set():
                self._record_tool_result(
                    tc.id,
                    "Tool execution canceled because the stream client disconnected.",
                )
                continue
            self._queue.put({"type": "tool_call_started", "tool": tc.name})
            result_str, success, run = self._execute_tool(tc)
            event: dict[str, Any] = {
                "type": "tool_call_result" if success else "tool_error",
                "tool": tc.name,
                "detail": result_str,
            }
            if run is not None:
                event["run"] = run
            self._queue.put(event)
            self._record_tool_result(tc.id, result_str)

    def _execute_tool(self, tc: Any) -> tuple[str, bool, dict[str, Any] | None]:
        """Run one permitted tool with the timeout; return (text, success, run).

        ``run`` is the simulation run state when the result names a run.
        """
        import concurrent.futures

        from src.shared.python.ai.config import get_tool_timeout
        from src.sim_run.chat_tools import run_state

        try:
            refusal = self._service._tool_refusal(
                self._session_id, tc.name, tc.arguments
            )
            if refusal is not None:
                logger.warning("ChatService: %s", refusal)
                return refusal, False, None
            timeout_sec = get_tool_timeout()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                registry = self._service._tool_registry
                future = executor.submit(registry.execute, tc.name, tc.arguments)
                tool_result = future.result(timeout=timeout_sec)
            result_str = (
                str(tool_result.result)
                if tool_result.success
                else str(tool_result.error)
            )
            return result_str, tool_result.success, run_state(tool_result.result)
        except concurrent.futures.TimeoutError:
            return f"Tool execution timed out after {timeout_sec}s", False, None
        # Tool execution may raise arbitrary exceptions from user-defined
        # tools; catch-all prevents a single tool from crashing the session.
        except Exception as e:  # noqa: BLE001
            return str(e), False, None


def _adapter_turn_input(
    adapter: Any, context: ConversationContext
) -> tuple[str, ConversationContext]:
    """Return the ``(message, context)`` pair for one adapter turn.

    API adapters read the whole turn from ``context`` and take a blank message.
    CLI adapters render one prompt and reject a blank message, so the pending
    user message moves out of the history, or a continuation prompt follows the
    tool results (#17303). ``context`` itself is never mutated.
    """
    if getattr(adapter, "PROVIDER_NAME", None) not in _CLI_PROVIDER_NAMES:
        return "", context
    last = context.messages[-1] if context.messages else None
    if last is None or last.role != "user" or not last.content.strip():
        return _CLI_CONTINUATION_PROMPT, context
    return last.content, replace(context, messages=context.messages[:-1])


def _accumulate_tool_call_delta(
    accumulator: dict[int, dict[str, Any]], delta: dict[str, Any]
) -> None:
    """Merge one ``tool_call_delta`` payload into ``accumulator``.

    API adapters stream OpenAI-style ``tool_calls`` fragments (where fields not
    present on a given chunk may be ``None``). CLI adapters emit one complete
    ``ToolCall.to_dict()`` per chunk, with parsed arguments.
    """
    if "tool_calls" not in delta and delta.get("name"):
        accumulator[len(accumulator)] = {
            "id": delta.get("id"),
            "name": delta["name"],
            "arguments": json.dumps(delta.get("arguments") or {}),
        }
        return
    for tc in delta.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        raw_function = tc.get("function")
        function = raw_function if isinstance(raw_function, dict) else {}
        call_id = tc.get("id")
        name = function.get("name")
        arguments = function.get("arguments")
        raw_idx = tc.get("index", 0)
        if isinstance(raw_idx, bool) or not isinstance(raw_idx, int) or raw_idx < 0:
            if not accumulator:
                idx = 0
            else:
                # Index-less fragments of one call append to the most recent
                # slot; only a new id/name opens a new slot (#17780 review A).
                last_idx = next(reversed(accumulator))
                last = accumulator[last_idx]
                new_identity = (
                    isinstance(call_id, str)
                    and call_id
                    and last.get("id")
                    and call_id != last.get("id")
                ) or (
                    isinstance(name, str)
                    and name
                    and last.get("name")
                    and name != last.get("name")
                )
                idx = max(accumulator) + 1 if new_identity else last_idx
        else:
            idx = raw_idx
        if idx not in accumulator:
            accumulator[idx] = {
                "id": call_id,
                "name": name if isinstance(name, str) else "",
                "arguments": arguments if isinstance(arguments, str) else "",
            }
        else:
            if call_id and not accumulator[idx].get("id"):
                accumulator[idx]["id"] = call_id
            if isinstance(name, str) and name and not accumulator[idx].get("name"):
                accumulator[idx]["name"] = name
            if isinstance(arguments, str) and arguments:
                accumulator[idx]["arguments"] += arguments
