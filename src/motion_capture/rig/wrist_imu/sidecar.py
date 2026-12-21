"""Launch and supervise ``python -m wrist_imu_sidecar.app`` for ``record --wrist-imu``.

* The port is fixed by settings. A port already in use fails loudly before
  anything is spawned; the rig never moves to another port.
* A fresh random token is written to the sidecar's inherited stdin pipe. It
  never appears in argv, a URL or a log line, and the operator never sees it.
* The sidecar runs under :mod:`.guard`, so a crashed GUI cannot orphan it.
* Once the API answers, the read-only diagnostics page opens for the operator.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import socket
import subprocess
import sys
import time
import webbrowser
from collections.abc import Callable, Sequence
from typing import IO, Any

from src.shared.python.core.process_safety import managed_popen

from .client import SidecarError, WristImuClient
from .guard import (
    assign_kill_on_close_job,
    close_job,
    guard_cwd,
    guarded_command,
)
from .settings import WristImuSettings

__all__ = [
    "PortCollisionError",
    "Sidecar",
    "SidecarError",
    "ensure_port_free",
    "new_token",
    "sidecar_command",
]


class PortCollisionError(SidecarError):
    """The sidecar's fixed port is already taken."""


def ensure_port_free(host: str, port: int) -> None:
    """Raise :class:`PortCollisionError` if ``host:port`` cannot be bound."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if exclusive is not None:
            probe.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        else:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise PortCollisionError(
                f"Port {port} on {host} is already in use, so the wrist app cannot "
                "start. Close the program using it (often an earlier wrist app) and "
                "launch again; the rig will not move to another port."
            ) from exc


def new_token(settings: WristImuSettings) -> str:
    """A fresh URL-safe token at least ``min_token_chars`` long."""
    token = secrets.token_urlsafe(settings.token_bytes)
    if len(token) < settings.min_token_chars:
        raise ValueError("token_bytes is too small for min_token_chars")
    return token


def sidecar_command(settings: WristImuSettings) -> list[str]:
    """``python -m wrist_imu_sidecar.app`` on this interpreter."""
    return [sys.executable, "-m", settings.sidecar_module]


class Sidecar:
    """One supervised sidecar process; :meth:`stop` is always safe to call."""

    def __init__(
        self,
        settings: WristImuSettings,
        *,
        command: Sequence[str] | None = None,
        open_page: Callable[[str], Any] = webbrowser.open,
        platform: str = os.name,
    ) -> None:
        self._settings = settings
        self._platform = platform
        self._open_page = open_page
        self._argv = guarded_command(
            command or sidecar_command(settings), settings, platform=platform
        )
        self._token = new_token(settings)
        self._stack = contextlib.ExitStack()
        self._proc: subprocess.Popen[Any] | None = None
        self._client: WristImuClient | None = None

    @property
    def token(self) -> str:
        """The session token handed to the sidecar over stdin."""
        return self._token

    @property
    def argv(self) -> tuple[str, ...]:
        """The guarded command line (it never contains the token)."""
        return tuple(self._argv)

    def alive(self) -> bool:
        """Whether the guarded sidecar process is still running."""
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> WristImuClient:
        """Spawn, guard, hand over the token, wait for the API, open the page.

        Raises:
            PortCollisionError: The fixed port is in use (nothing is spawned).
            SidecarError: The sidecar exited, could not be guarded or never answered.
        """
        ensure_port_free(self._settings.host, self._settings.port)
        grace = self._settings.shutdown_grace_s
        proc = self._stack.enter_context(
            managed_popen(
                self._argv,
                timeout=grace,
                kill_timeout=grace,
                stdin=subprocess.PIPE,
                cwd=guard_cwd(self._platform),
            )
        )
        self._proc = proc
        try:
            self._attach_job(proc.pid)
            self._send_token(proc.stdin)
            self._client = WristImuClient(self._settings, self._token)
            self._wait_ready(self._client)
        except (SidecarError, OSError):
            self.stop()
            raise
        self._open_page(self._settings.diagnostics_url)
        return self._client

    def _attach_job(self, pid: int) -> None:
        if self._platform != "nt":
            return
        try:
            job = assign_kill_on_close_job(pid)
        except OSError as exc:
            raise SidecarError("The wrist app could not be tied to the rig.") from exc
        self._stack.callback(close_job, job)

    def _send_token(self, stdin: IO[bytes] | None) -> None:
        if stdin is None:
            raise SidecarError("The wrist app has no input pipe for its token.")
        with stdin:
            stdin.write(f"{self._token}\n".encode())

    def _wait_ready(self, client: WristImuClient) -> None:
        deadline = time.monotonic() + self._settings.startup_timeout_s
        while True:
            proc = self._proc
            code = None if proc is None else proc.poll()
            if code is not None:
                raise SidecarError(
                    f"The wrist app exited during start-up (code {code})."
                )
            try:
                client.health()
            except SidecarError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(self._settings.ready_poll_s)
            else:
                return

    def stop(self) -> None:
        """Stop the sidecar (terminate, then kill after the grace period)."""
        if self._client is not None:
            self._client.close()
            self._client = None
        if self.alive() and self._proc is not None:
            self._proc.terminate()
        self._stack.close()
