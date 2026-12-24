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


def test_no_grants_without_an_allowlist() -> None:
    """Empty configuration never implies every tailnet user."""
    with patch("uvicorn.run") as run, pytest.raises(ValueError):
        ingress.run_profile(
            ingress.create_backend(), env={**ENV, "UPSTREAMDRIFT_TAILNET_LOGINS": " , "}
        )
    run.assert_not_called()


def test_identity_headers_are_not_a_backend_credential() -> None:
    """A local client cannot forge the private ASGI state."""
    client = TestClient(ingress.create_backend())
    response = client.get("/api/v1/session", headers={"Tailscale-User-Login": "reader"})
    assert response.status_code == 403


def test_entry_point_installs_only_the_authenticated_surface() -> None:
    """Exercise the same ASGI object the dedicated listener serves."""
    with (
        patch("uvicorn.run") as run,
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


def test_distinct_daemon_login_cannot_alias_an_allowed_account() -> None:
    """Use Runner Dashboard's lowercase comparison without folding ß to ss."""
    app = ingress.build_ingress(
        ingress.create_backend(),
        origin=ORIGIN,
        logins=frozenset({"gross"}),
        whois=lambda host, port: "groß",
    )
    client = TestClient(app, base_url=ORIGIN, client=("127.0.0.1", 45210))
    headers = {"Tailscale-User-Login": "gross", "X-Forwarded-For": FORWARDED}
    assert client.get("/api/v1/session", headers=headers).status_code == 403
