"""#17304: the chat tool loop is bounded and honours ``requires_confirmation``.

Merged onto current main (#17313), which owns the loop cap, access-mode
declarations and the approver callback. These tests keep the cases that
predate that merge: a registry without ``get_tool`` must not crash the
worker, and only an explicit ``True`` confirmation flag gates a call.
"""

from __future__ import annotations

import queue
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from src.api.services import chat_service
from src.api.services.chat_service import ChatService, _StreamWorker

pytestmark = pytest.mark.unit


class _Context:
    def __init__(self) -> None:
        self.tool_results: list[tuple[str, str]] = []

    def add_assistant_message(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def add_tool_result(self, tool_call_id: str, result: str) -> None:
        self.tool_results.append((tool_call_id, result))


class _Registry:
    """One freely runnable tool and one that needs confirmation."""

    def __init__(self, flag: Any = None) -> None:
        self.executed: list[str] = []
        self._flag = flag

    def get_tool(self, name: str) -> Any:
        if name == "unknown":
            return None
        if self._flag is not None:
            return SimpleNamespace(name=name, requires_confirmation=self._flag)
        return SimpleNamespace(name=name, requires_confirmation=name == "guarded")

    def execute(self, name: str, _arguments: dict[str, Any]) -> Any:
        self.executed.append(name)
        return SimpleNamespace(success=True, result=f"{name} ran", error=None)


class _LoopingAdapter:
    """Asks for the same tool on every turn and never answers."""

    def __init__(self, tool: str) -> None:
        self.turns = 0
        self._tool = tool

    def stream_response(self, *_args: Any, **_kwargs: Any) -> Any:
        self.turns += 1
        delta = {
            "tool_calls": [
                {
                    "index": 0,
                    "id": f"call-{self.turns}",
                    "function": {"name": self._tool, "arguments": "{}"},
                }
            ]
        }
        yield SimpleNamespace(content="", tool_call_delta=delta)


def _worker(
    tool: str, registry: _Registry | None = None
) -> tuple[_StreamWorker, Any, _Registry, _LoopingAdapter, _Context]:
    registry = registry if registry is not None else _Registry()
    adapter = _LoopingAdapter(tool)
    service: Any = SimpleNamespace(
        _adapter=adapter,
        _tool_registry=registry,
        _tool_declarations=[SimpleNamespace(name=tool)],
        _tool_approver=None,
        MAX_TOOL_ROUNDS=ChatService.MAX_TOOL_ROUNDS,
        _lock=threading.RLock(),
        _persist_session=lambda _session_id: None,
    )
    service._tool_refusal = lambda sid, name, args: ChatService._tool_refusal(
        service, sid, name, args
    )
    ctx = _Context()
    chunk_queue: Any = queue.Queue()
    worker = _StreamWorker(
        service=service,
        ctx=ctx,  # type: ignore[arg-type]
        temp_ctx=_Context(),  # type: ignore[arg-type]
        session_id="s1",
        chunk_queue=chunk_queue,
        stop_event=threading.Event(),
    )
    return worker, chunk_queue, registry, adapter, ctx


def _drain(chunk_queue: Any) -> list[Any]:
    items: list[Any] = []
    while True:
        item = chunk_queue.get_nowait()
        if item is None:
            return items
        items.append(item)


@pytest.fixture(autouse=True)
def _quiet_state_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = SimpleNamespace(
        log_event=lambda *_a, **_k: None, log_exception=lambda *_a, **_k: None
    )
    monkeypatch.setattr(chat_service, "get_state_logger", lambda: logger)


def test_a_model_that_never_answers_is_stopped_at_the_round_limit() -> None:
    worker, chunk_queue, registry, adapter, _ctx = _worker("free")

    worker.run()

    items = _drain(chunk_queue)
    assert adapter.turns == ChatService.MAX_TOOL_ROUNDS
    assert len(registry.executed) == ChatService.MAX_TOOL_ROUNDS
    assert "tool-call limit" in items[-1]


def test_a_tool_that_requires_confirmation_is_not_executed() -> None:
    worker, chunk_queue, registry, _adapter, ctx = _worker("guarded")

    worker.run()

    events = [event for event in _drain(chunk_queue) if isinstance(event, dict)]
    assert registry.executed == []
    refusals = [event for event in events if event["type"] == "tool_error"]
    assert refusals and "confirmation" in refusals[0]["detail"].lower()
    assert "confirmation" in ctx.tool_results[0][1].lower()


def test_an_unconfirmed_tool_still_runs_normally_when_not_flagged() -> None:
    worker, chunk_queue, registry, _adapter, _ctx = _worker("free")

    worker.run()

    kinds = [e["type"] for e in _drain(chunk_queue) if isinstance(e, dict)]
    assert registry.executed[0] == "free"
    assert "tool_call_result" in kinds


def test_a_registry_without_get_tool_runs_its_tools() -> None:
    worker, chunk_queue, registry, _adapter, _ctx = _worker("free")
    bare = SimpleNamespace(execute=registry.execute)
    worker._service._tool_registry = bare  # type: ignore[attr-defined]

    worker.run()

    kinds = [e["type"] for e in _drain(chunk_queue) if isinstance(e, dict)]
    assert registry.executed[0] == "free"
    assert "tool_call_result" in kinds


def test_a_truthy_non_true_flag_does_not_gate_the_call() -> None:
    registry = _Registry(flag="yes")
    worker, chunk_queue, _reg, _adapter, _ctx = _worker("free", registry)

    worker.run()

    kinds = [e["type"] for e in _drain(chunk_queue) if isinstance(e, dict)]
    assert registry.executed[0] == "free"
    assert "tool_call_result" in kinds
