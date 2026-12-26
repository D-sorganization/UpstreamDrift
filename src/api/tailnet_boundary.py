"""Fail-closed tailnet access boundary contract (#17251 Slice A1).

Defines the pure security boundary checks enforced by the opt-in tailnet
profile (Slice A2): listener bind confinement to loopback or RFC 6598 /
Tailscale ULA ranges, authenticated ingress-to-backend channel verification,
``tailscaled`` whois lookup fail-closed semantics, identity allowlist and
revocation checks, and strict origin checks for mutating HTTP methods.
"""

from __future__ import annotations

import hmac
import ipaddress
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from src.api.auth.middleware import is_loopback_bind_host

INGRESS_SECRET_HEADER = "X-UpstreamDrift-Ingress-Secret"  # noqa: S105 - header name
IDENTITY_HEADERS = ("Tailscale-User-Login", "X-Tailscale-User", "X-Forwarded-User")
MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
MIN_INGRESS_SECRET_LEN = 16
DEFAULT_LOOPBACK_HOST = "127.0.0.1"

_TAILSCALE_IPV4 = ipaddress.ip_network("100.64.0.0/10")
_TAILSCALE_IPV6 = ipaddress.ip_network("fd7a:115c:a1e0::/48")


class TailnetBoundaryError(RuntimeError):
    """Base error for every fail-closed tailnet boundary violation."""


class TailnetListenerError(TailnetBoundaryError):
    """Raised when a requested bind address violates loopback/tailnet confinement."""


class TailnetAuthError(TailnetBoundaryError):
    """Raised on forged headers, missing/revoked identities, or bad ingress config."""


class TailnetUnavailableError(TailnetBoundaryError):
    """Raised when ``tailscaled`` identity lookup is unavailable (HTTP 503 contract)."""


class TailnetOriginError(TailnetBoundaryError):
    """Raised on cross-origin mutations or wildcard origin misconfiguration."""


def _normalize_origin(origin: str) -> str:
    """Return a canonical ``scheme://host[:port]`` origin string or fail closed."""
    stripped = origin.strip()
    if not stripped or stripped == "*" or stripped.lower() == "null":
        raise TailnetOriginError(f"Disallowed or wildcard origin {origin!r}.")
    parsed = urlsplit(stripped)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise TailnetOriginError(f"Malformed origin {origin!r}.")
    if "*" in parsed.hostname:
        raise TailnetOriginError(f"Wildcard origin host is forbidden: {origin!r}.")
    port = f":{parsed.port}" if parsed.port is not None else ""
    return f"{parsed.scheme.lower()}://{parsed.hostname.lower()}{port}"


@dataclass(frozen=True)
class TailnetIdentity:
    """Verified identity returned by a ``tailscaled`` whois lookup."""

    login: str
    peer_ip: str
    revoked: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.login, str) or not self.login.strip():
            raise TailnetAuthError("TailnetIdentity.login must be a non-blank string.")
        if not isinstance(self.peer_ip, str) or not self.peer_ip.strip():
            raise TailnetAuthError(
                "TailnetIdentity.peer_ip must be a non-blank string."
            )
        if not isinstance(self.revoked, bool):
            raise TailnetAuthError("TailnetIdentity.revoked must be a bool.")


@dataclass(frozen=True)
class TailnetProfileConfig:
    """Configuration contract for the opt-in tailnet access profile."""

    enabled: bool = False
    allowed_identities: frozenset[str] = frozenset()
    revoked_identities: frozenset[str] = frozenset()
    allowed_origins: frozenset[str] = frozenset()
    ingress_channel_secret: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError(
                f"TailnetProfileConfig.enabled must be a bool, got {type(self.enabled).__name__}."
            )
        for origin in self.allowed_origins:
            if not isinstance(origin, str):
                raise TailnetOriginError("allowed_origins entries must be strings.")
            _normalize_origin(origin)
        if not self.enabled:
            return
        if not self.allowed_identities or not all(
            isinstance(x, str) and bool(x.strip()) for x in self.allowed_identities
        ):
            raise TailnetAuthError(
                "Enabled tailnet profile requires non-empty allowed_identities."
            )
        if (
            not isinstance(self.ingress_channel_secret, str)
            or len(self.ingress_channel_secret.strip()) < MIN_INGRESS_SECRET_LEN
        ):
            raise TailnetAuthError(
                "Enabled tailnet profile requires an ingress_channel_secret "
                f"of at least {MIN_INGRESS_SECRET_LEN} characters."
            )


def is_tailnet_ip(host: str) -> bool:
    """Return True iff *host* is an IPv4 in ``100.64.0.0/10`` or IPv6 in ``fd7a:115c:a1e0::/48``."""
    if not isinstance(host, str):
        return False
    try:
        addr = ipaddress.ip_address(host.strip())
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv4Address):
        return addr in _TAILSCALE_IPV4
    return addr in _TAILSCALE_IPV6


def validate_tailnet_bind_host(
    requested: str | None, config: TailnetProfileConfig
) -> str:
    """Validate that a listener bind address stays on loopback or opt-in tailnet only."""
    if requested is not None and not isinstance(requested, str):
        raise TypeError("requested must be a string bind address or None.")
    host = (requested or "").strip().lower()
    if not host or is_loopback_bind_host(host):
        return host or DEFAULT_LOOPBACK_HOST
    if not is_tailnet_ip(host):
        raise TailnetListenerError(
            f"Refusing non-tailnet/public listener bind address {host!r}."
        )
    if not config.enabled:
        raise TailnetListenerError(
            f"Refusing tailnet bind {host!r}: tailnet profile is disabled by default."
        )
    return host


def verify_tailnet_origin(
    method: str, origin: str | None, config: TailnetProfileConfig
) -> None:
    """Reject cross-origin or origin-less mutating requests under the tailnet profile."""
    if method.upper() not in MUTATING_METHODS:
        return
    if not origin or not origin.strip():
        raise TailnetOriginError(
            f"Mutating method {method!r} requires an Origin header."
        )
    normalized = _normalize_origin(origin)
    allowed = {_normalize_origin(o) for o in config.allowed_origins}
    if normalized not in allowed:
        raise TailnetOriginError(
            f"Origin {normalized!r} is not allowed for mutating method {method!r}."
        )


def _header_value(headers: Mapping[str, str], name: str) -> str | None:
    """Case-insensitive header lookup."""
    target = name.lower()
    for key, value in headers.items():
        if key.lower() == target:
            return value
    return None


def verify_ingress_request(
    headers: Mapping[str, str],
    *,
    peer_ip: str,
    method: str,
    config: TailnetProfileConfig,
    whois_lookup: Callable[[str], TailnetIdentity | None],
) -> TailnetIdentity:
    """Authenticate and authorize an incoming tailnet ingress request (fail closed)."""
    verify_tailnet_origin(method, _header_value(headers, "Origin"), config)

    present_identity_headers = [
        value
        for name in IDENTITY_HEADERS
        if (value := _header_value(headers, name)) is not None and value.strip()
    ]
    if not config.enabled:
        if present_identity_headers:
            raise TailnetAuthError(
                "Identity headers are rejected while the tailnet profile is disabled."
            )
        raise TailnetAuthError("Tailnet ingress is disabled by default.")

    presented_secret = _header_value(headers, INGRESS_SECRET_HEADER) or ""
    expected_secret = config.ingress_channel_secret or ""
    if not presented_secret or not hmac.compare_digest(
        presented_secret.encode("utf-8"), expected_secret.encode("utf-8")
    ):
        raise TailnetAuthError(
            "Missing or invalid authenticated ingress channel secret."
        )

    try:
        identity = whois_lookup(peer_ip)
    except (OSError, TimeoutError, RuntimeError) as exc:
        raise TailnetUnavailableError(
            "tailscaled identity lookup is unavailable; refusing request."
        ) from exc
    if identity is None:
        raise TailnetUnavailableError(
            "tailscaled returned no identity for peer; refusing request."
        )

    login_norm = identity.login.strip().lower()
    for header_login in present_identity_headers:
        if header_login.strip().lower() != login_norm:
            raise TailnetAuthError(
                "Forged identity header does not match tailscaled whois identity."
            )

    allowed_norm = {item.strip().lower() for item in config.allowed_identities}
    revoked_norm = {item.strip().lower() for item in config.revoked_identities}
    if identity.revoked or login_norm in revoked_norm or login_norm not in allowed_norm:
        raise TailnetAuthError(
            f"Tailnet identity {identity.login!r} is missing, revoked, or not authorized."
        )
    return identity
