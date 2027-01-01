"""Opt-in Tailscale Serve entry point for a private ASGI application.

Run with python -m src.api.tailnet_access. This implements the transport
contract of Runner_Dashboard's backend/tailnet_identity.py (#3011) using
the same tailscaled LocalAPI, without importing a sibling repository.
The raw loopback socket and the forwarded tailnet address are distinct.
Only the daemon can corroborate the login for the former's source port.

The authenticated channel is a direct call into a dedicated backend.
No second listener, forwarded token or HTTP identity header is trusted.
"""

from __future__ import annotations

import os
import platform
import re
from collections.abc import Callable, Mapping
from ipaddress import ip_address, ip_network
from urllib.parse import urlsplit

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

_NETWORKS = (ip_network("100.64.0.0/10"), ip_network("fd7a:115c:a1e0::/48"))
_WHOIS_SOCKET = "/var/run/tailscale/tailscaled.sock"
_LOGIN = "tailscale-user-login"
_FORWARD = "x-forwarded-for"
WhoIs = Callable[[str, int], str | None]


def whois_login(host: str, port: int) -> str | None:
    """Return only a login confirmed for this connection by local tailscaled."""
    address = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    try:
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=_WHOIS_SOCKET),
            timeout=2.0,
            trust_env=False,
        ) as client:
            response = client.get(
                "http://local-tailscaled.sock/localapi/v0/whois",
                params={"addr": address},
            )
            if response.status_code != 200:
                return None
            data = response.json()
    except (OSError, ValueError, httpx.HTTPError):
        return None
    profile = data.get("UserProfile") if isinstance(data, dict) else None
    login = profile.get("LoginName") if isinstance(profile, dict) else None
    if not isinstance(login, str) or not login.isascii():
        return None
    return login.strip() or None


def verified_login_matches(verified: str | None, login: str) -> bool:
    """Compare the daemon login with a canonical ASCII principal."""
    return (
        bool(login)
        and isinstance(verified, str)
        and verified.isascii()
        and verified.lower() == login
    )


def _authority(origin: str) -> str:
    parsed = urlsplit(origin)
    host = parsed.hostname or ""
    label = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    if len(host) > 253 or not all(
        re.fullmatch(label, part) for part in host.split(".")
    ):
        raise ValueError("A single HTTPS host is required")
    port = parsed.port
    authority = host if port in (None, 443) else f"{host}:{port}"
    if port == 0 or origin != f"https://{authority}":
        raise ValueError("A canonical HTTPS origin is required")
    return authority


def _candidate(scope: Scope, origin: str, authority: str) -> str | None:
    headers = Headers(scope=scope)
    if headers.getlist("host") != [authority]:
        return None
    origins = headers.getlist("origin")
    if origins or scope["method"] not in {"GET", "HEAD"}:
        if origins != [origin]:
            return None
    logins = headers.getlist(_LOGIN)
    forwarded = headers.getlist(_FORWARD)
    if len(logins) != 1 or len(forwarded) != 1:
        return None
    peer = scope.get("client")
    if not peer or not isinstance(peer[1], int) or not 0 < peer[1] <= 65535:
        return None
    try:
        if not ip_address(peer[0]).is_loopback:
            return None
        device = ip_address(forwarded[0])
    except ValueError:
        return None
    if not any(device in network for network in _NETWORKS):
        return None
    return logins[0].strip().lower() if logins[0].isascii() else None


def build_ingress(
    backend: ASGIApp, *, origin: str, logins: frozenset[str], whois: WhoIs
) -> ASGIApp:
    """Require one allowlisted, daemon-confirmed principal per HTTP request."""
    authority = _authority(origin)
    if not all(login.isascii() for login in logins):
        raise ValueError("Tailnet logins must be ASCII")
    allowed = frozenset(s.strip().lower() for s in logins if s.strip())
    if not allowed:
        raise ValueError("At least one tailnet login is required")

    async def ingress(scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await backend(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            raise ValueError("Unsupported ASGI scope")
        login = _candidate(scope, origin, authority)
        if login and login in allowed:
            try:
                verified = await run_in_threadpool(whois, *scope["client"])
            except (OSError, httpx.HTTPError):
                verified = None
            if verified_login_matches(verified, login):
                await backend(_authenticated(scope, login), receive, send)
                return
        await Response(status_code=403)(scope, receive, send)

    return ingress


def _authenticated(scope: Scope, login: str) -> Scope:
    # No proxy or client-supplied authority reaches the private application.
    headers = [
        (key, value)
        for key, value in scope["headers"]
        if not key.lower().startswith(
            (
                b"tailscale-",
                b"x-forwarded-",
                b"forwarded",
                b"authorization",
                b"cookie",
                b"x-real-ip",
            )
        )
    ]
    return {
        **scope,
        "scheme": "https",
        "headers": headers,
        "state": {**scope.get("state", {}), "tailnet_login": login},
    }


async def _session(request: Request) -> Response:
    login = getattr(request.state, "tailnet_login", None)
    if not login:
        return Response(status_code=403)
    return JSONResponse({"login": login}, headers={"Cache-Control": "no-store"})


def create_backend() -> Starlette:
    """Expose only the session operation, never the local desktop route tree."""
    return Starlette(routes=[Route("/api/v1/session", _session)])


def require_supported_host(system_name: str | None = None) -> None:
    """Refuse to start the profile on a host without the tailscaled socket.

    The profile proves every login through tailscaled's LocalAPI, which this
    module addresses only over the Unix domain socket at ``_WHOIS_SOCKET``.
    A host that cannot reach that socket would open the listener and then
    refuse every request, so the unsupported host is reported once at startup
    instead (#17251).

    Preconditions:
        ``system_name`` is a ``platform.system()`` value or ``None`` to read
        the running host.

    Postconditions:
        Returns ``None`` only on Linux, where the default tailscaled Unix
        socket path exists.

    Raises:
        RuntimeError: the host cannot run this profile as written; the message
            names the host, the required Linux host and the socket path.
    """
    host = platform.system() if system_name is None else system_name
    if host != "Linux":
        raise RuntimeError(
            "Refusing to start the tailnet access profile: it needs a Linux "
            f"host with the tailscaled LocalAPI Unix socket at {_WHOIS_SOCKET}, "
            f"and {host or 'this host'} cannot reach it. Run the profile on a "
            "supported host instead of opening a listener that could not "
            "verify any login."
        )


def run_profile(backend: ASGIApp, *, env: Mapping[str, str]) -> None:
    """Start one loopback listener on opt-in, valid settings and a supported host.

    Raises:
        ValueError: the configured origin or allowlist is malformed.
        RuntimeError: the host cannot reach the tailscaled Unix socket, so no
            listener is opened.
    """
    if env.get("UPSTREAMDRIFT_TAILNET") != "1":
        return
    app = build_ingress(
        backend,
        origin=env.get("UPSTREAMDRIFT_TAILNET_ORIGIN", ""),
        logins=frozenset(env.get("UPSTREAMDRIFT_TAILNET_LOGINS", "").split(",")),
        whois=whois_login,
    )
    require_supported_host()
    uvicorn.run(app, host="127.0.0.1", port=8766, proxy_headers=False, access_log=False)


if __name__ == "__main__":
    run_profile(create_backend(), env=os.environ)
