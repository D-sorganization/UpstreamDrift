"""The chat route refuses attachments visibly instead of dropping them (#17307)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from starlette.websockets import WebSocketDisconnect

import src.api.routes.chat_ws as chat_ws

pytestmark = [pytest.mark.anyio, pytest.mark.unit]


@pytest.fixture(scope="module")
def anyio_backend() -> str:
    return "asyncio"


class _ChatService:
    def __init__(self) -> None:
        self.added: list[tuple[str, Any]] = []

    def get_or_create_session(self, _session_id: str | None) -> SimpleNamespace:
        return SimpleNamespace(session_id="session-1")

    def add_user_message(self, _session_id: str, message: str, context: Any) -> None:
        self.added.append((message, context))

    async def stream_response(self, _session_id: str):
        yield "reply"


class _WebSocket:
    def __init__(self, message: dict[str, Any], service: _ChatService) -> None:
        self._messages = [message]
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


async def _send(
    monkeypatch: pytest.MonkeyPatch, **extra: Any
) -> tuple[_ChatService, list[dict[str, Any]]]:
    async def authorize(_websocket: Any) -> bool:
        return True

    monkeypatch.setattr(chat_ws, "_authorize_chat_websocket", authorize)
    service = _ChatService()
    websocket = _WebSocket({"action": "send", "message": "hi", **extra}, service)
    await chat_ws.chat_stream(websocket, "new")
    return service, websocket.sent[1:]


async def test_attachments_are_refused_with_an_error_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attachment = {"name": "note.txt", "mime": "text/plain", "data": "aGk="}

    service, events = await _send(monkeypatch, attachments=[attachment])

    assert [event["type"] for event in events] == ["error"]
    assert "attachments are not supported" in events[0]["detail"].lower()
    assert service.added == []


@pytest.mark.parametrize("extra", [{}, {"attachments": []}])
async def test_messages_without_attachments_keep_their_context(
    monkeypatch: pytest.MonkeyPatch, extra: dict[str, Any]
) -> None:
    service, events = await _send(monkeypatch, engine_context="mujoco", **extra)

    assert service.added == [("hi", "mujoco")]
    assert [event["type"] for event in events] == ["chunk", "complete"]
