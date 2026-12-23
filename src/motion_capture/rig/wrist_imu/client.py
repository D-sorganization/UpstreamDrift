"""HTTP and WebSocket client for the local wrist-IMU sidecar API v1 (#16853).

The rig talks to the sidecar only over its localhost API; it never imports
``wrist_imu_sidecar``. Failures surface as :class:`SidecarError` with a plain
message the operator can read.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from typing import Any
from uuid import UUID

import httpx
from websockets.exceptions import WebSocketException
from websockets.sync.client import ClientConnection, connect

from .settings import WristImuSettings

EventHandler = Callable[[Mapping[str, Any]], None]
LostHandler = Callable[[str], None]
# The sidecar's own wire schema id, carried by its responses and events. It is
# the internal record's identity, pinned by the sidecar contract, and is never
# written into the scrubbed export (the manifest block has its own schema).
SIDECAR_PROTOCOL_SCHEMA = "hm.v1"
# Export-safe reason code reported when the event stream is lost.
EVENT_STREAM_LOST = "event_stream_lost"

_EVENT_FIELDS: dict[str, frozenset[str]] = {
    "tap": frozenset({"schema", "type", "alias", "rx_host_ns"}),
    "tick": frozenset({"schema", "type", "records"}),
}
_RECORD_FIELDS = frozenset({"session_id", "swing_id", "alias"})


class SidecarError(RuntimeError):
    """The wrist app could not be started or stopped answering."""


def protocol_document(value: object, what: str) -> Mapping[str, Any]:
    """The sidecar's internal record document: an object with its protocol id.

    This is not the scrubbed export. A different or missing schema id is
    refused, and neither the id nor the document is echoed, since both are wire
    text the rig does not own.
    """
    if not isinstance(value, dict):
        raise SidecarError(f"The wrist app sent an unreadable {what}.")
    if value.get("schema") != SIDECAR_PROTOCOL_SCHEMA:
        raise SidecarError(f"The wrist app sent an unexpected {what} schema.")
    return value


def _require_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def event_document(value: object) -> Mapping[str, Any]:
    """One validated ``/v1/events`` message, or :class:`SidecarError`.

    Only a known event type with exactly its contracted fields passes. An
    unexpected field, type or shape fails closed, and no wire value is echoed
    into the message (the local diagnostics sink is where raw text may go).
    """
    event = protocol_document(value, "event")
    kind = event.get("type")
    fields = _EVENT_FIELDS.get(kind) if isinstance(kind, str) else None
    if fields is None:
        raise SidecarError("The wrist app sent an unknown event type.")
    if set(event) != fields:
        raise SidecarError("The wrist app sent an unreadable event.")
    if kind == "tap":
        if not isinstance(event.get("alias"), str) or not _require_int(
            event.get("rx_host_ns")
        ):
            raise SidecarError("The wrist app sent an unreadable event.")
        return event
    records = event.get("records")
    if not isinstance(records, list):
        raise SidecarError("The wrist app sent an unreadable event.")
    for record in records:
        if (
            not isinstance(record, dict)
            or set(record) != _RECORD_FIELDS
            or not isinstance(record.get("alias"), str)
        ):
            raise SidecarError("The wrist app sent an unreadable event.")
    return event


def _require_uuid(value: object, name: str) -> str:
    if not isinstance(value, UUID):
        raise TypeError(f"{name} must be a UUID, got {type(value).__name__}")
    return str(value)


class WristImuClient:
    """Token-authenticated calls to one running sidecar."""

    def __init__(self, settings: WristImuSettings, token: str) -> None:
        if len(token) < settings.min_token_chars:
            raise ValueError(f"token must be at least {settings.min_token_chars} chars")
        self._settings = settings
        self._token = token
        self._http = httpx.Client(
            base_url=settings.base_url,
            timeout=settings.http_timeout_s,
            headers={"Authorization": f"Bearer {token}"},
        )

    def _call(self, method: str, path: str, body: Mapping[str, str] | None) -> Any:
        try:
            response = self._http.request(method, path, json=body)
        except httpx.HTTPError as exc:
            raise SidecarError(f"The wrist app is not answering ({path}).") from exc
        if response.status_code != httpx.codes.OK:
            raise SidecarError(
                f"The wrist app refused {path} (HTTP {response.status_code})."
            )
        try:
            document = response.json()
        except ValueError as exc:
            raise SidecarError(
                f"The wrist app sent an unreadable response to {path}."
            ) from exc
        return protocol_document(document, f"response to {path}")

    def health(self) -> Mapping[str, Any]:
        """``GET /v1/health``: one light per wrist sensor."""
        result: Mapping[str, Any] = self._call("GET", "/v1/health", None)
        return result

    def start(self, session_id: UUID) -> None:
        """``POST /v1/start`` with the rig's session UUID."""
        self._call(
            "POST", "/v1/start", {"session_id": _require_uuid(session_id, "session_id")}
        )

    def stop(self, session_id: UUID) -> None:
        """``POST /v1/stop`` for the active session."""
        self._call(
            "POST", "/v1/stop", {"session_id": _require_uuid(session_id, "session_id")}
        )

    def mark_swing(self, session_id: UUID, swing_id: UUID) -> None:
        """``POST /v1/mark-swing`` with the rig's swing UUID."""
        body = {
            "session_id": _require_uuid(session_id, "session_id"),
            "swing_id": _require_uuid(swing_id, "swing_id"),
        }
        self._call("POST", "/v1/mark-swing", body)

    def follow(
        self,
        on_event: EventHandler,
        on_lost: LostHandler,
        on_detail: Callable[[str], None] | None = None,
    ) -> EventFollower:
        """Start following ``WS /v1/events`` on a daemon thread.

        ``on_detail`` receives raw wire text for the local diagnostics sink
        only; the lost reason is always a fixed code.
        """
        follower = EventFollower(
            self._settings, self._token, on_event, on_lost, on_detail
        )
        follower.start()
        return follower

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._http.close()


class EventFollower(threading.Thread):
    """Reads ``/v1/events`` until stopped; reports a lost stream exactly once."""

    def __init__(
        self,
        settings: WristImuSettings,
        token: str,
        on_event: EventHandler,
        on_lost: LostHandler,
        on_detail: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(name="wrist-imu-events", daemon=True)
        self._settings = settings
        self._token = token
        self._on_event = on_event
        self._on_lost = on_lost
        self._on_detail = on_detail
        self._stopping = threading.Event()
        self._ws: ClientConnection | None = None

    def _detail(self, text: str) -> None:
        if self._on_detail is not None:
            self._on_detail(text)

    def run(self) -> None:
        """Follow the event stream until it closes; report a loss unless stopped."""
        try:
            ws = connect(
                self._settings.events_url, open_timeout=self._settings.http_timeout_s
            )
            self._ws = ws
            with ws:
                if self._stopping.is_set():  # stop() raced the connect
                    return
                ws.send(json.dumps({"token": self._token}))
                for message in ws:
                    try:
                        event = event_document(json.loads(message))
                    except (json.JSONDecodeError, SidecarError):
                        # Raw wire text is local-diagnostics only; the reason
                        # reported outward is a fixed code.
                        self._detail(f"event stream document rejected: {message!r}")
                        break
                    self._on_event(event)
        except (OSError, WebSocketException) as exc:
            self._detail(f"event stream error: {type(exc).__name__}: {exc}")
        if not self._stopping.is_set():
            self._on_lost(EVENT_STREAM_LOST)

    def stop(self) -> None:
        """Close the stream without reporting it as lost."""
        self._stopping.set()
        if self._ws is not None:
            self._ws.close()
        self.join(self._settings.shutdown_grace_s)
