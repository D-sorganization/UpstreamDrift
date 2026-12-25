"""Backend session-resume and typed host-context tests for issue #17307."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from starlette.websockets import WebSocketDisconnect

import src.api.routes.chat_ws as chat_ws
from src.api.services.chat_app_context import ChatHostContext, parse_host_context
from src.api.services.chat_service import ChatService

pytestmark = [pytest.mark.anyio, pytest.mark.unit]


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


class _StubChatService:
    """In-memory service distinguishing existing vs expired session ids."""

    def __init__(self, existing_ids: set[str] | None = None) -> None:
        self.existing_ids = set(existing_ids or set())
        self.created_count = 0
        self.added: list[tuple[str, str, Any]] = []

    def get_or_create_session(self, session_id: str | None) -> SimpleNamespace:
        if session_id and session_id in self.existing_ids:
            return SimpleNamespace(session_id=session_id, metadata={})
        self.created_count += 1
        return SimpleNamespace(
            session_id=f"fresh-{self.created_count}",
            metadata={},
        )

    def add_user_message(self, session_id: str, message: str, context: Any) -> None:
        self.added.append((session_id, message, context))

    async def stream_response(self, _session_id: str):
        yield "ok"


class _FakeWebSocket:
    def __init__(self, messages: list[dict[str, Any]], service: Any) -> None:
        self._messages = list(messages)
        self.sent: list[dict[str, Any]] = []
        self.app = SimpleNamespace(state=SimpleNamespace(chat_service=service))

    async def accept(self) -> None:
        return None

    async def receive_json(self) -> dict[str, Any]:
        if not self._messages:
            raise WebSocketDisconnect(code=1000)
        return self._messages.pop(0)

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)


async def _run_stream(
    monkeypatch: pytest.MonkeyPatch,
    requested_session_id: str,
    messages: list[dict[str, Any]],
    service: Any,
) -> list[dict[str, Any]]:
    async def _authorize(_websocket: Any) -> bool:
        return True

    monkeypatch.setenv("UPSTREAMDRIFT_SIDEKICK_CONTEXT", "0")
    monkeypatch.setattr(chat_ws, "_authorize_chat_websocket", _authorize)
    ws = _FakeWebSocket(messages, service)
    await chat_ws.chat_stream(ws, requested_session_id)
    return ws.sent


async def test_session_info_reports_resumed_true_for_existing_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _StubChatService(existing_ids={"sess-existing"})
    events = await _run_stream(monkeypatch, "sess-existing", [], service)

    assert events[0]["type"] == "session_info"
    assert events[0]["session_id"] == "sess-existing"
    assert events[0]["resumed"] is True


async def test_session_info_reports_resumed_false_for_new_and_expired(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = _StubChatService(existing_ids={"sess-alive"})

    new_events = await _run_stream(monkeypatch, "new", [], service)
    assert new_events[0] == {
        "type": "session_info",
        "session_id": "fresh-1",
        "resumed": False,
    }

    expired_events = await _run_stream(monkeypatch, "sess-expired", [], service)
    assert expired_events[0] == {
        "type": "session_info",
        "session_id": "fresh-2",
        "resumed": False,
    }


async def test_host_context_persists_typed_fields_without_fabricating_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat_service = ChatService()
    session = chat_service.get_or_create_session(None)
    events = await _run_stream(
        monkeypatch,
        session.session_id,
        [
            {
                "action": "send",
                "message": "check swing",
                "engine_context": "mujoco",
                "host_context": {
                    "active_tile_id": "sim_run",
                    "selected_run_id": "run-42",
                },
            }
        ],
        chat_service,
    )

    assert events[0]["resumed"] is True
    assert any(ev["type"] == "complete" for ev in events)
    assert session.metadata["last_engine"] == "mujoco"
    assert session.metadata["host_context"] == {
        "active_tile_id": "sim_run",
        "selected_run_id": "run-42",
    }
    assert "current_pose_ref" not in session.metadata["host_context"]

    adapter_ctx = chat_service._build_adapter_context(session)
    system_texts = [m.content for m in adapter_ctx.messages if m.role == "system"]
    assert any("sim_run" in txt and "run-42" in txt for txt in system_texts)


@pytest.mark.parametrize(
    "bad_host_context",
    [
        True,
        123,
        float("nan"),
        float("inf"),
        "free-text-not-typed",
        ["sim_run"],
        {"active_tile_id": True},
        {"selected_run_id": 42},
        {"current_pose_ref": float("nan")},
        {"unknown_field": "x"},
    ],
)
async def test_invalid_host_context_rejected_visibly_with_error_frame(
    monkeypatch: pytest.MonkeyPatch,
    bad_host_context: Any,
) -> None:
    service = _StubChatService(existing_ids={"s1"})
    events = await _run_stream(
        monkeypatch,
        "s1",
        [
            {
                "action": "send",
                "message": "hi",
                "host_context": bad_host_context,
            }
        ],
        service,
    )

    assert [ev["type"] for ev in events[1:]] == ["error"]
    assert "host_context" in events[1]["detail"].lower()
    assert service.added == []


def test_parse_host_context_omits_empty_and_returns_none_when_all_absent() -> None:
    assert parse_host_context(None) is None
    assert parse_host_context({}) is None
    assert (
        parse_host_context({"active_tile_id": "   ", "selected_run_id": None}) is None
    )

    parsed = parse_host_context({"active_tile_id": "  pose_studio  "})
    assert isinstance(parsed, ChatHostContext)
    assert parsed.to_compact_dict() == {"active_tile_id": "pose_studio"}


@pytest.mark.parametrize("bad_attachments", [True, 123, "file.txt", {"name": "a"}])
async def test_non_list_attachments_rejected_visibly(
    monkeypatch: pytest.MonkeyPatch,
    bad_attachments: Any,
) -> None:
    service = _StubChatService(existing_ids={"s1"})
    events = await _run_stream(
        monkeypatch,
        "s1",
        [{"action": "send", "message": "hi", "attachments": bad_attachments}],
        service,
    )

    assert [ev["type"] for ev in events[1:]] == ["error"]
    assert "attachments" in events[1]["detail"].lower()
    assert service.added == []
