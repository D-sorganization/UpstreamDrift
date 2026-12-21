"""Fake local wrist-IMU sidecar for the --wrist-imu tests (#16853).

It speaks the API v1 wire contract (Bearer token from the first stdin line,
``/v1/health``, ``/v1/start``, ``/v1/stop``, ``/v1/mark-swing`` and the
``/v1/events`` WebSocket with a token hello) without any hardware and without
importing ``wrist_imu_sidecar``. ``/test/*`` routes are test hooks only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

ALIASES = ("wrist_lead", "wrist_trail")
TICK_S = 0.05
MIN_TOKEN_CHARS = 32


def build_app(
    token: str, silent: set[str], log: Path | None, aliases: tuple[str, ...] = ALIASES
) -> Starlette:
    state: dict[str, Any] = {"session": None, "swing": None, "taps": []}

    def authed(request: Request) -> bool:
        return request.headers.get("authorization") == f"Bearer {token}"

    def record(kind: str, body: dict[str, Any]) -> None:
        if log is not None:
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": kind, **body}) + "\n")

    async def health(request: Request) -> JSONResponse:
        if not authed(request):
            return JSONResponse({"detail": "missing or invalid token"}, 401)
        sensors = [
            {"alias": a, "light": "red" if a in silent else "green", "message": a}
            for a in aliases
        ]
        return JSONResponse({"schema": "hm.v1", "sensors": sensors})

    async def command(request: Request) -> JSONResponse:
        if not authed(request):
            return JSONResponse({"detail": "missing or invalid token"}, 401)
        kind = request.path_params["kind"]
        body = await request.json()
        record(kind, body)
        if kind == "start":
            state["session"] = body["session_id"]
        elif kind == "stop":
            state["session"] = state["swing"] = None
        else:
            state["swing"] = body["swing_id"]
        return JSONResponse({"schema": "hm.v1", "session_id": state["session"]})

    async def tap(request: Request) -> JSONResponse:
        body = await request.json()
        now = time.perf_counter_ns()
        for alias in aliases:
            skew = int(body.get("skew_ns", {}).get(alias, 0))
            state["taps"].append(
                {
                    "schema": "hm.v1",
                    "type": "tap",
                    "alias": alias,
                    "rx_host_ns": now + skew,
                }
            )
        return JSONResponse({"queued": len(aliases)})

    async def events(ws: WebSocket) -> None:
        await ws.accept()
        hello = await ws.receive_json()
        if not isinstance(hello, dict) or hello.get("token") != token:
            await ws.close(code=4401)
            return
        try:
            while True:
                while state["taps"]:
                    await ws.send_json(state["taps"].pop(0))
                records = [
                    {
                        "session_id": state["session"],
                        "swing_id": state["swing"],
                        "alias": a,
                    }
                    for a in aliases
                    if a not in silent and state["session"] is not None
                ]
                await ws.send_json(
                    {"schema": "hm.v1", "type": "tick", "records": records}
                )
                await asyncio.sleep(TICK_S)
        except WebSocketDisconnect:
            return

    return Starlette(
        routes=[
            Route("/v1/health", health),
            Route("/v1/{kind:str}", command, methods=["POST"]),
            Route("/test/tap", tap, methods=["POST"]),
            WebSocketRoute("/v1/events", events),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pidfile", type=Path, required=True)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--silent", action="append", default=[])
    parser.add_argument("--alias", action="append", default=[])
    args = parser.parse_args()
    token = sys.stdin.readline().strip()
    if len(token) < MIN_TOKEN_CHARS:
        sys.stderr.write("stdin token must be at least 32 characters\n")
        return 2
    args.pidfile.write_text(str(os.getpid()), encoding="utf-8")
    app = build_app(token, set(args.silent), args.log, tuple(args.alias) or ALIASES)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
