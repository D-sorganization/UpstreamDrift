"""Bind-address policy for the local desktop listener."""

from __future__ import annotations

from src.api.auth.middleware import is_loopback_bind_host
from src.shared.python.logging_pkg.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_LOCAL_BIND_HOST = "127.0.0.1"
# Explicit, documented opt-in for serving the local listener off-host.
REMOTE_BIND_ENV = "UPSTREAMDRIFT_LOCAL_ALLOW_REMOTE_BIND"


def resolve_local_bind_host(
    requested: str | None, *, opt_in: bool, token_configured: bool
) -> str:
    """Return the address the local listener may bind, refusing exposure.

    The local desktop listener exists to serve the machine it runs on, so a
    loopback bind is the default and anything else has to be asked for twice:
    once through :data:`REMOTE_BIND_ENV`, and once with an agent token that
    authenticates the callers who can then reach it.

    Preconditions:
        ``requested`` is a bind address or ``None``. ``opt_in`` and
        ``token_configured`` state what the environment actually holds.

    Postconditions:
        Returns a loopback host when ``requested`` is missing, blank or
        loopback, and the requested host when a non-loopback bind is allowed.
        A blank or missing host never widens the bind.

    Raises:
        TypeError: ``requested`` is neither a string nor ``None``.
        RuntimeError: a non-loopback bind lacks the opt-in, or has the opt-in
            without an agent token. The listener refuses to start rather than
            serve an unauthenticated API on a reachable interface.
    """
    if requested is not None and not isinstance(requested, str):
        raise TypeError("requested must be a string bind address or None")
    host = (requested or "").strip().lower()
    if not host or is_loopback_bind_host(host):
        return host or DEFAULT_LOCAL_BIND_HOST
    if not opt_in:
        raise RuntimeError(
            f"Refusing to bind the local listener to {host!r}. It is the "
            "desktop backend and serves loopback only. Set "
            f"{REMOTE_BIND_ENV}=1 to override."
        )
    if not token_configured:
        raise RuntimeError(
            f"Refusing to bind the local listener to {host!r} without an agent "
            "token: a reachable interface needs authenticated callers. Set "
            "UPSTREAMDRIFT_AGENT_API_TOKEN (legacy UD_SIM_AUTH_TOKEN)."
        )
    logger.warning(
        "%s is set: the local listener is reachable beyond this machine on "
        "%r. Every /api/ route except the health probes now needs the agent "
        "bearer token, and Host/Origin checks still apply.",
        REMOTE_BIND_ENV,
        host,
    )
    return host
