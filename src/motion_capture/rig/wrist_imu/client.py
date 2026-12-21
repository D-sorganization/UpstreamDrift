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


class SidecarError(RuntimeError):
    """The wrist app could not be started or stopped answering."""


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
        return response.json()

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

    def follow(self, on_event: EventHandler, on_lost: LostHandler) -> EventFollower:
        """Start following ``WS /v1/events`` on a daemon thread."""
        follower = EventFollower(self._settings, self._token, on_event, on_lost)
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
    ) -> None:
        super().__init__(name="wrist-imu-events", daemon=True)
        self._settings = settings
        self._token = token
        self._on_event = on_event
        self._on_lost = on_lost
        self._stopping = threading.Event()
        self._ws: ClientConnection | None = None

    def run(self) -> None:
        """Follow the event stream until it closes; report a loss unless stopped."""
        reason = "the wrist app closed its event stream"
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
                    event = json.loads(message)
                    if isinstance(event, dict):
                        self._on_event(event)
        except (OSError, WebSocketException, json.JSONDecodeError) as exc:
            reason = f"the wrist app's event stream was lost ({type(exc).__name__})"
        if not self._stopping.is_set():
            self._on_lost(reason)

    def stop(self) -> None:
        """Close the stream without reporting it as lost."""
        self._stopping.set()
        if self._ws is not None:
            self._ws.close()
        self.join(self._settings.shutdown_grace_s)
