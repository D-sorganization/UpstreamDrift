"""A1 acceptance contract for the opt-in tailnet listener (#17257).

All traffic is in-process. The test addresses denote protocol roles only.
No daemon, network connection, credentials or desktop session are needed.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from importlib import import_module
from ipaddress import ip_address, ip_network
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
from starlette.datastructures import Headers
from starlette.responses import Response
from starlette.testclient import TestClient
from starlette.types import Receive, Scope, Send

from src.api.local_bind import resolve_local_bind_host

pytestmark = pytest.mark.unit

ORIGIN = "https://192.0.2.1"
LOGIN = "reader"
PEER = ("127.0.0.1", 49190)
FORWARDED = str(ip_network("100.64.0.0/10")[1])
IDENTITY = "Tailscale-User-Login"
FORWARD = "X-Forwarded-For"
VALID = {IDENTITY: LOGIN, FORWARD: FORWARDED, "Origin": ORIGIN}


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_desktop_listener_stays_private(
    monkeypatch: pytest.MonkeyPatch, flag: str | None
) -> None:
    """The new opt-in must never become the desktop remote-bind opt-in."""
    monkeypatch.delenv("UPSTREAMDRIFT_TAILNET", raising=False)
    if flag is not None:
        monkeypatch.setenv("UPSTREAMDRIFT_TAILNET", flag)
    host = resolve_local_bind_host(None, opt_in=False, token_configured=True)
    assert ip_address(host).is_loopback
    for wildcard in ("0.0.0.0", "::"):
        with pytest.raises(RuntimeError):
            resolve_local_bind_host(wildcard, opt_in=False, token_configured=True)


@pytest.fixture
def profile() -> ModuleType:
    """Load the boundary under test without starting either API server."""
    try:
        return import_module("src.api.tailnet_access")
    except ModuleNotFoundError as exc:
        if exc.name != "src.api.tailnet_access":
            raise
        # Remove this narrow allowance in A2. Never mask an import failure
        # inside the module, a handler error or a failed security assertion.
        if datetime.now(UTC).date() < date(2027, 1, 7):
            pytest.xfail("#17257 A1 precedes A2, expires: 2027-01-07")
        raise


class Probe:
    """Record every request that crosses the authenticated ASGI channel."""

    def __init__(self) -> None:
        self.calls: list[Scope] = []

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        self.calls.append(scope)
        await Response(status_code=204)(scope, receive, send)


@pytest.fixture
def backend() -> Probe:
    """A permissive sink makes any unintended admission observable."""
    return Probe()


@pytest.fixture
def whois() -> Mock:
    """Only the daemon's response can confirm the claimed login."""
    return Mock(return_value=LOGIN)


def _client(
    profile: ModuleType, backend: Probe, whois: Mock, peer: tuple[str, int] = PEER
) -> TestClient:
    app = profile.build_ingress(
        backend, origin=ORIGIN, logins=frozenset({LOGIN}), whois=whois
    )
    return TestClient(app, base_url=ORIGIN, client=peer)


def test_confirmed_login_reaches_only_the_in_process_channel(
    profile: ModuleType, backend: Probe, whois: Mock
) -> None:
    """Bind WhoIs to the socket, never to the forwarded address."""
    client = _client(profile, backend, whois)
    response = client.post("/api/jobs", headers=VALID)
    assert response.status_code == 204
    whois.assert_called_once_with(*PEER)
    (scope,) = backend.calls
    assert scope["state"]["tailnet_login"] == LOGIN
    assert IDENTITY not in Headers(scope=scope)
    assert FORWARD not in Headers(scope=scope)


@pytest.mark.parametrize("answer", [None, "", "other", OSError(), TimeoutError()])
def test_forged_identity_or_daemon_failure_never_reaches_backend(
    profile: ModuleType, backend: Probe, whois: Mock, answer: object
) -> None:
    """Matching headers alone provide no proof, even on loopback."""
    whois.side_effect = [answer]
    response = _client(profile, backend, whois).get("/api/jobs", headers=VALID)
    assert response.status_code in {401, 403, 503}
    assert not backend.calls


def test_revocation_takes_effect_on_the_next_request(
    profile: ModuleType, backend: Probe, whois: Mock
) -> None:
    """Do not reuse an earlier successful lookup on a persistent connection."""
    client = _client(profile, backend, whois)
    assert client.get("/api/jobs", headers=VALID).status_code == 204
    whois.return_value = None
    assert client.get("/api/jobs", headers=VALID).status_code in {401, 403}
    assert len(backend.calls) == 1


@pytest.mark.parametrize(
    "headers",
    [
        {FORWARD: FORWARDED},
        {IDENTITY: LOGIN},
        {**VALID, FORWARD: "192.0.2.2"},
        {**VALID, FORWARD: FORWARDED + ", " + FORWARDED},
        [*VALID.items(), (IDENTITY, "other")],
        [*VALID.items(), (FORWARD, FORWARDED)],
    ],
)
def test_missing_ambiguous_or_non_tailnet_identity_is_denied(
    profile: ModuleType,
    backend: Probe,
    whois: Mock,
    headers: dict[str, str] | list[tuple[str, str]],
) -> None:
    """Reject an ambiguous proxy chain even if the first value is valid."""
    response = _client(profile, backend, whois).get("/api/jobs", headers=headers)
    assert response.status_code in {400, 401, 403}
    assert not backend.calls


def test_daemon_match_outside_the_allowlist_is_denied(
    profile: ModuleType, backend: Probe, whois: Mock
) -> None:
    """An authenticated device alone does not confer access."""
    whois.return_value = "removed"
    headers = {**VALID, IDENTITY: "removed"}
    response = _client(profile, backend, whois).get("/api/jobs", headers=headers)
    assert response.status_code == 403
    assert not backend.calls


def test_non_loopback_connection_cannot_supply_proxy_identity(
    profile: ModuleType, backend: Probe, whois: Mock
) -> None:
    """Even a tailnet client must come through the trusted ingress."""
    client = _client(profile, backend, whois, (FORWARDED, PEER[1]))
    assert client.get("/api/jobs", headers=VALID).status_code == 403
    assert not backend.calls


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.parametrize("origin", [None, "null", "https://192.0.2.2", ORIGIN + ":444"])
def test_mutations_require_the_configured_origin(
    profile: ModuleType, backend: Probe, whois: Mock, method: str, origin: str | None
) -> None:
    """Matching identity cannot authorize a cross-origin write."""
    headers = {IDENTITY: LOGIN, FORWARD: FORWARDED}
    if origin is not None:
        headers["Origin"] = origin
    response = _client(profile, backend, whois).request(
        method, "/api/jobs", headers=headers
    )
    assert response.status_code == 403
    assert not backend.calls


@pytest.mark.parametrize("flag", [None, "", "0", "true", "unexpected"])
def test_no_implicit_listener(
    profile: ModuleType, backend: Probe, flag: str | None
) -> None:
    """Starting the default profile must not open another socket."""
    env = {} if flag is None else {"UPSTREAMDRIFT_TAILNET": flag}
    with patch("uvicorn.run") as run:
        profile.run_profile(backend, env=env)
        run.assert_not_called()


def test_opt_in_never_widens_the_bind(profile: ModuleType, backend: Probe) -> None:
    """The server must see the original transport address before any rewrite."""
    env = {
        "UPSTREAMDRIFT_TAILNET": "1",
        "UPSTREAMDRIFT_TAILNET_ORIGIN": ORIGIN,
        "UPSTREAMDRIFT_TAILNET_LOGINS": LOGIN,
        "API_HOST": "0.0.0.0",
        "UPSTREAMDRIFT_LOCAL_ALLOW_REMOTE_BIND": "1",
    }
    with patch("uvicorn.run") as run:
        profile.run_profile(backend, env=env)
        run.assert_called_once()
        assert ip_address(run.call_args.kwargs["host"]).is_loopback
        assert run.call_args.kwargs["proxy_headers"] is False
        assert run.call_args.args[0] is not backend
