"""Transport and startup contracts for A2 (#17258)."""

from __future__ import annotations

from ipaddress import ip_network
from unittest.mock import patch

import httpx
import pytest
from starlette.testclient import TestClient

from src.api import tailnet_access as ingress

pytestmark = pytest.mark.unit
ORIGIN = "https://192.0.2.1"
FORWARDED = str(ip_network("100.64.0.0/10")[1])
ENV = {
    "UPSTREAMDRIFT_TAILNET": "1",
    "UPSTREAMDRIFT_TAILNET_ORIGIN": ORIGIN,
    "UPSTREAMDRIFT_TAILNET_LOGINS": "reader",
}


@pytest.mark.parametrize(
    ("status", "payload", "login"),
    [
        (200, {"UserProfile": {"LoginName": "Reader"}}, "Reader"),
        (403, {"UserProfile": {"LoginName": "reader"}}, None),
        (200, {"UserProfile": {"LoginName": 1}}, None),
        (200, {"UserProfile": {"LoginName": "\u00a0reader"}}, None),
        (200, {"UserProfile": []}, None),
        (200, [], None),
    ],
)
def test_whois_uses_the_daemon_socket_and_exact_port(
    status: int, payload: object, login: str | None
) -> None:
    """The identity source is independent of all request headers."""

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/localapi/v0/whois"
        assert request.url.params["addr"] == "127.0.0.1:45210"
        return httpx.Response(status, json=payload)

    with patch.object(
        httpx, "HTTPTransport", return_value=httpx.MockTransport(reply)
    ) as transport:
        assert ingress.whois_login("127.0.0.1", 45210) == login
        transport.assert_called_once_with(uds="/var/run/tailscale/tailscaled.sock")


@pytest.mark.parametrize(
    "origin",
    ["", "http://192.0.2.1", ORIGIN + "/x", ORIGIN + "?a=b", "https://a@192.0.2.1"],
)
def test_invalid_config_opens_nothing(origin: str) -> None:
    """Reject a missing or malformed canonical HTTPS origin at startup."""
    with patch("uvicorn.run") as run, pytest.raises(ValueError):
        ingress.run_profile(
            ingress.create_backend(),
            env={**ENV, "UPSTREAMDRIFT_TAILNET_ORIGIN": origin},
        )
    run.assert_not_called()


@pytest.mark.parametrize("logins", [" , ", "reader,\u212aate", "\u00a0reader"])
def test_invalid_allowlist_opens_nothing(logins: str) -> None:
    """Reject empty or non-ASCII settings before opening the listener."""
    with patch("uvicorn.run") as run, pytest.raises(ValueError):
        ingress.run_profile(
            ingress.create_backend(),
            env={**ENV, "UPSTREAMDRIFT_TAILNET_LOGINS": logins},
        )
    run.assert_not_called()


def test_identity_headers_are_not_a_backend_credential() -> None:
    """A local client cannot forge the private ASGI state."""
    client = TestClient(ingress.create_backend())
    response = client.get("/api/v1/session", headers={"Tailscale-User-Login": "reader"})
    assert response.status_code == 403


@pytest.mark.parametrize("system", ["Windows", "Darwin", "FreeBSD"])
def test_unsupported_host_refuses_to_start_with_a_clear_error(system: str) -> None:
    """A host without the tailscaled Unix socket fails once at startup."""
    with (
        patch("uvicorn.run") as run,
        patch("platform.system", return_value=system),
        pytest.raises(RuntimeError) as error,
    ):
        ingress.run_profile(ingress.create_backend(), env=ENV)
    run.assert_not_called()
    message = str(error.value)
    assert system in message
    assert "Linux" in message
    assert "/var/run/tailscale/tailscaled.sock" in message


def test_entry_point_installs_only_the_authenticated_surface() -> None:
    """Exercise the same ASGI object the dedicated listener serves."""
    with (
        patch("uvicorn.run") as run,
        patch("platform.system", return_value="Linux"),
        patch.object(ingress, "whois_login", return_value="reader"),
    ):
        ingress.run_profile(ingress.create_backend(), env=ENV)
        app = run.call_args.args[0]
        client = TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 45210))
        headers = {"Tailscale-User-Login": "reader", "X-Forwarded-For": FORWARDED}
        result = client.get("/api/v1/session", headers=headers)
        assert result.json() == {"login": "reader"}
        assert client.get("/api/launcher/manifest", headers=headers).status_code == 404
        assert (
            client.get(
                "/api/v1/session", headers={**headers, "Host": "192.0.2.2"}
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/v1/session",
                headers=[*headers.items(), ("Origin", ORIGIN), ("Origin", ORIGIN)],
            ).status_code
            == 403
        )


@pytest.mark.parametrize("origin", ["https://*", ORIGIN + ":", "https://-bad"])
def test_origin_must_identify_one_canonical_authority(origin: str) -> None:
    """Do not accept a wildcard, empty port or invalid label."""
    with pytest.raises(ValueError):
        ingress.build_ingress(
            ingress.create_backend(),
            origin=origin,
            logins=frozenset({"reader"}),
            whois=ingress.whois_login,
        )


def test_websocket_is_closed_before_backend_dispatch() -> None:
    """HTTP access does not implicitly authorize an upgrade."""
    from starlette.websockets import WebSocketDisconnect

    app = ingress.build_ingress(
        ingress.create_backend(),
        origin=ORIGIN,
        logins=frozenset({"reader"}),
        whois=ingress.whois_login,
    )
    with pytest.raises(WebSocketDisconnect) as error:
        with TestClient(app, base_url=ORIGIN).websocket_connect("/api/v1/session"):
            pytest.fail("unexpected WebSocket acceptance")
    assert error.value.code == 1008


@pytest.mark.parametrize(
    ("allowed", "verified", "status"),
    [("gross", "groß", 403), ("kate", "\u212aate", 403), ("kate", "Kate", 200)],
)
def test_daemon_login_matches_only_ascii_case_variants(
    allowed: str, verified: str, status: int
) -> None:
    """Preserve ordinary case differences without aliasing distinct logins."""
    app = ingress.build_ingress(
        ingress.create_backend(),
        origin=ORIGIN,
        logins=frozenset({allowed}),
        whois=lambda host, port: verified,
    )
    client = TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 45210))
    headers = {"Tailscale-User-Login": allowed, "X-Forwarded-For": FORWARDED}
    assert client.get("/api/v1/session", headers=headers).status_code == status


def test_non_ascii_header_is_invalid_before_trimming() -> None:
    """Raw header bytes must not disappear during normalization."""
    scope = {
        "method": "GET",
        "client": ("127.0.0.1", 45210),
        "headers": [
            (b"host", b"192.0.2.1"),
            (b"tailscale-user-login", b"\xa0reader"),
            (b"x-forwarded-for", FORWARDED.encode()),
        ],
    }
    assert ingress._candidate(scope, ORIGIN, "192.0.2.1") is None
