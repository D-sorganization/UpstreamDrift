"""Unit security tests for the #17251 Slice A1 tailnet access boundary.

Covers all five mandatory boundary guarantees with strictly public-safe
example values (RFC 6598 CGNAT, ``example.ts.net``, ``example.com``):
forged headers, missing/revoked identity, ``tailscaled`` unavailable,
cross-origin mutations, and unintended non-loopback/public listeners.
"""

from __future__ import annotations

import pytest

from src.api.tailnet_boundary import (
    INGRESS_SECRET_HEADER,
    TailnetAuthError,
    TailnetIdentity,
    TailnetListenerError,
    TailnetOriginError,
    TailnetProfileConfig,
    TailnetUnavailableError,
    is_tailnet_ip,
    validate_tailnet_bind_host,
    verify_ingress_request,
    verify_tailnet_origin,
)

pytestmark = pytest.mark.unit

_SECRET = "test-ingress-secret-value-012345"
_ORIGIN = "https://app.example.ts.net"
_TAILNET_PEER = "100.64.0.10"
_OWNER_LOGIN = "owner@example.com"


def _enabled_config(**overrides: object) -> TailnetProfileConfig:
    defaults: dict[str, object] = {
        "enabled": True,
        "allowed_identities": frozenset({_OWNER_LOGIN}),
        "revoked_identities": frozenset(),
        "allowed_origins": frozenset({_ORIGIN}),
        "ingress_channel_secret": _SECRET,
    }
    defaults.update(overrides)
    return TailnetProfileConfig(**defaults)  # type: ignore[arg-type]


def _whois(login: str = _OWNER_LOGIN, *, revoked: bool = False):
    return lambda peer: TailnetIdentity(login=login, peer_ip=peer, revoked=revoked)


def _valid_headers(**overrides: str) -> dict[str, str]:
    headers = {
        INGRESS_SECRET_HEADER: _SECRET,
        "Tailscale-User-Login": _OWNER_LOGIN,
        "Origin": _ORIGIN,
    }
    headers.update(overrides)
    return headers


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("100.64.0.1", True),
        ("100.127.255.254", True),
        ("fd7a:115c:a1e0::1", True),
        ("127.0.0.1", False),
        ("0.0.0.0", False),
        ("192.168.1.10", False),
        ("8.8.8.8", False),
        ("not-an-ip", False),
    ],
)
def test_is_tailnet_ip(host: str, expected: bool) -> None:
    assert is_tailnet_ip(host) is expected


def test_config_rejects_wildcard_origin_and_missing_secret_or_allowlist() -> None:
    with pytest.raises(TailnetOriginError, match="wildcard"):
        _enabled_config(allowed_origins=frozenset({"*"}))
    with pytest.raises(TailnetAuthError, match="allowed_identities"):
        _enabled_config(allowed_identities=frozenset())
    with pytest.raises(TailnetAuthError, match="secret"):
        _enabled_config(ingress_channel_secret="short")
    with pytest.raises(TypeError, match="enabled"):
        TailnetProfileConfig(enabled="true")  # type: ignore[arg-type]


@pytest.mark.parametrize("loopback", [None, "", "127.0.0.1", "::1", "localhost"])
def test_loopback_bind_allowed_when_profile_disabled(loopback: str | None) -> None:
    host = validate_tailnet_bind_host(loopback, TailnetProfileConfig())
    assert host == (loopback or "127.0.0.1")


@pytest.mark.parametrize("forbidden", ["0.0.0.0", "::", "192.168.1.5", "8.8.8.8"])
def test_public_or_unspecified_bind_always_refused(forbidden: str) -> None:
    with pytest.raises(TailnetListenerError):
        validate_tailnet_bind_host(forbidden, TailnetProfileConfig())
    with pytest.raises(TailnetListenerError):
        validate_tailnet_bind_host(forbidden, _enabled_config())


def test_tailnet_bind_requires_opt_in_profile() -> None:
    with pytest.raises(TailnetListenerError):
        validate_tailnet_bind_host(_TAILNET_PEER, TailnetProfileConfig(enabled=False))
    assert validate_tailnet_bind_host(_TAILNET_PEER, _enabled_config()) == _TAILNET_PEER


def test_forged_headers_refused_including_local_process_impersonation() -> None:
    # Disabled profile refuses identity headers.
    with pytest.raises(TailnetAuthError):
        verify_ingress_request(
            {"Tailscale-User-Login": _OWNER_LOGIN},
            peer_ip="127.0.0.1",
            method="GET",
            config=TailnetProfileConfig(enabled=False),
            whois_lookup=_whois(),
        )
    # Missing secret even from 127.0.0.1 refuses impersonation.
    with pytest.raises(TailnetAuthError):
        verify_ingress_request(
            {"Tailscale-User-Login": _OWNER_LOGIN},
            peer_ip="127.0.0.1",
            method="GET",
            config=_enabled_config(),
            whois_lookup=_whois(),
        )
    # Wrong secret refuses.
    with pytest.raises(TailnetAuthError):
        verify_ingress_request(
            _valid_headers(**{INGRESS_SECRET_HEADER: "wrong-secret-0123456789"}),
            peer_ip=_TAILNET_PEER,
            method="GET",
            config=_enabled_config(),
            whois_lookup=_whois(),
        )
    # Spoofed login header disagreeing with whois refuses.
    with pytest.raises(TailnetAuthError):
        verify_ingress_request(
            _valid_headers(**{"Tailscale-User-Login": "impostor@example.com"}),
            peer_ip=_TAILNET_PEER,
            method="GET",
            config=_enabled_config(),
            whois_lookup=_whois(_OWNER_LOGIN),
        )


@pytest.mark.parametrize(
    ("whois_login", "revoked_flag", "revoked_set"),
    [
        (_OWNER_LOGIN, True, frozenset()),
        (_OWNER_LOGIN, False, frozenset({_OWNER_LOGIN})),
        ("stranger@example.com", False, frozenset()),
    ],
)
def test_missing_revoked_or_unlisted_identity_refused(
    whois_login: str, revoked_flag: bool, revoked_set: frozenset[str]
) -> None:
    with pytest.raises(TailnetAuthError):
        verify_ingress_request(
            _valid_headers(**{"Tailscale-User-Login": whois_login}),
            peer_ip=_TAILNET_PEER,
            method="GET",
            config=_enabled_config(revoked_identities=revoked_set),
            whois_lookup=_whois(whois_login, revoked=revoked_flag),
        )


def test_tailscaled_unavailable_fails_closed_without_header_fallback() -> None:
    def _boom(_peer: str) -> TailnetIdentity | None:
        raise ConnectionRefusedError("tailscaled socket unavailable")

    with pytest.raises(TailnetUnavailableError):
        verify_ingress_request(
            _valid_headers(),
            peer_ip=_TAILNET_PEER,
            method="GET",
            config=_enabled_config(),
            whois_lookup=_boom,
        )
    with pytest.raises(TailnetUnavailableError):
        verify_ingress_request(
            _valid_headers(),
            peer_ip=_TAILNET_PEER,
            method="GET",
            config=_enabled_config(),
            whois_lookup=lambda _peer: None,
        )


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.parametrize(
    "bad_origin",
    [None, "", "null", "https://evil.example", "http://app.example.ts.net"],
)
def test_cross_origin_mutations_refused(method: str, bad_origin: str | None) -> None:
    with pytest.raises(TailnetOriginError):
        verify_tailnet_origin(method, bad_origin, _enabled_config())


def test_authorized_request_and_safe_get_succeed() -> None:
    verify_tailnet_origin("GET", None, _enabled_config())
    identity = verify_ingress_request(
        _valid_headers(),
        peer_ip=_TAILNET_PEER,
        method="POST",
        config=_enabled_config(),
        whois_lookup=_whois(),
    )
    assert identity.login == _OWNER_LOGIN
    assert identity.peer_ip == _TAILNET_PEER
    assert identity.revoked is False
