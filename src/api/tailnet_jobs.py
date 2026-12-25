"""Owner-scoped job operations for the private tailnet application (#17259).

Only bounded workbench evaluations are registered. Each authenticated login
has a separate task namespace. Existing task expiry and worker limits apply.
The public desktop API, local files and arbitrary routes are never mounted.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.responses import JSONResponse, StreamingResponse
from starlette.types import Message, Receive, Scope, Send

from src.api.routes import bunker_workbench_jobs as jobs
from src.api.routes.bunker_workbench import BunkerWorkbenchRequestV1
from src.api.tailnet_access import (
    WhoIs,
    create_backend,
    run_profile,
    verified_login_matches,
    whois_login,
)
from src.api.task_manager import TaskManager


def _progress(view: dict[str, Any]) -> dict[str, Any]:
    """Never inline a result or worker exception into a status or event."""
    return {
        key: view[key]
        for key in ("job_id", "input_digest", "status", "progress_percent")
    }


def _still_authorized(whois: WhoIs, peer: tuple[str, int], owner: str) -> bool:
    """Confirm the original principal again after an asynchronous wait."""
    try:
        return verified_login_matches(whois(*peer), owner)
    except (OSError, httpx.HTTPError):
        return False


async def _events(
    manager: TaskManager, job_id: str, whois: WhoIs, peer: tuple[str, int], owner: str
) -> AsyncIterator[str]:
    while True:
        if not await run_in_threadpool(_still_authorized, whois, peer, owner):
            return
        try:
            view = _progress(jobs.get_job(job_id, manager))
        except HTTPException:
            # The job expired while the stream was open.
            return
        yield f"data: {json.dumps(view)}\n\n"
        if view["status"] not in {"pending", "running"}:
            return
        await asyncio.sleep(1)


def _require_current_login(request: Request, whois: WhoIs) -> None:
    """Recheck the connection before a mutation or result delivery."""
    peer = request.client
    if peer is None or not _still_authorized(
        whois, (peer.host, peer.port), request.state.tailnet_login
    ):
        raise HTTPException(403)


def create_job_backend(*, whois: WhoIs = whois_login) -> Starlette:
    """Create an isolated API that trusts only the A2 in-process channel."""
    app = create_backend()
    api = FastAPI(
        openapi_url=None, docs_url=None, redoc_url=None, redirect_slashes=False
    )
    stores: dict[str, TaskManager] = {}

    async def owned_tasks(request: Request) -> TaskManager:
        # No await during lookup/creation. Only an ingress-verified allowlist
        # member can allocate a store, never a submitted owner or path value.
        owner = getattr(request.state, "tailnet_login", None)
        if not isinstance(owner, str) or not owner:
            raise HTTPException(403)
        if owner not in stores:
            stores[owner] = TaskManager()
        return stores[owner]

    @api.post("/evaluate")
    def submit(
        request: Request,
        payload: BunkerWorkbenchRequestV1,
        store: TaskManager = Depends(owned_tasks),
    ) -> JSONResponse:
        """Start a solve only if the login survived request body delivery."""
        _require_current_login(request, whois)
        view = jobs.submit_evaluate_job(payload, store)
        return JSONResponse(_progress(view), status_code=202)

    @api.get("/{job_id}")
    def status(
        request: Request, job_id: str, store: TaskManager = Depends(owned_tasks)
    ) -> JSONResponse:
        """Release progress only to the still-authorized submitting login."""
        snapshot = JSONResponse(_progress(jobs.get_job(job_id, store)))
        _require_current_login(request, whois)
        return snapshot

    @api.post("/{job_id}/cancel")
    def cancel(
        request: Request, job_id: str, store: TaskManager = Depends(owned_tasks)
    ) -> JSONResponse:
        """Cancel only if the login is still current when the worker runs."""
        _require_current_login(request, whois)
        return JSONResponse(_progress(jobs.cancel_job(job_id, store)))

    @api.get("/{job_id}/artifact")
    def artifact(
        request: Request, job_id: str, store: TaskManager = Depends(owned_tasks)
    ) -> JSONResponse:
        """Return exactly the completed record for this owner's job."""
        result = jobs.get_job(job_id, store)["result"]
        if result is None:
            raise HTTPException(404)
        download = JSONResponse(
            result,
            headers={
                "Content-Disposition": 'attachment; filename="result.json"',
                "X-Content-Type-Options": "nosniff",
            },
        )
        _require_current_login(request, whois)
        return download

    @api.get("/{job_id}/events")
    async def events(
        request: Request, job_id: str, store: TaskManager = Depends(owned_tasks)
    ) -> StreamingResponse:
        """Check ownership before opening, including on every reconnect."""
        jobs.get_job(job_id, store)
        peer = request.client
        if peer is None:
            raise HTTPException(403)
        return StreamingResponse(
            _events(
                store,
                job_id,
                whois,
                (peer.host, peer.port),
                request.state.tailnet_login,
            ),
            media_type="text/event-stream",
        )

    async def private_jobs(scope: Scope, receive: Receive, send: Send) -> None:
        # A 404 can mean "not ready" or "not yours". Never reuse it across
        # polls or logins. Set headers without buffering the event stream.
        async def send_private(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        await api(scope, receive, send_private)

    app.mount("/api/v1/jobs", private_jobs)
    return app


if __name__ == "__main__":
    run_profile(create_job_backend(), env=os.environ)
