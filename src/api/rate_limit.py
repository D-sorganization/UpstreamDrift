"""Shared rate limiting primitives for the API.

Centralises the slowapi ``Limiter`` instance and a small env-driven helper so
route modules can apply the typed ``@limit(...)`` decorator without importing
``server.py`` (which would create a circular import).

Limits are sourced from environment variables with sensible defaults so
operators can tune behaviour without code changes. The default policy targets
expensive endpoints (simulation, optimisation, training, inverse dynamics)
that should not be hit at high frequency by a single client.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import ParamSpec, TypeVar, cast

from slowapi import Limiter
from slowapi.util import get_remote_address

P = ParamSpec("P")
R = TypeVar("R")


class _TypedLimiter(Limiter):
    """Limiter whose decorators preserve the wrapped handler signature.

    ``Limiter.limit`` is annotated as returning a bare ``Callable``, which
    erases handler parameters to ``Any`` for mypy. Re-declaring it with
    ``P``/``R`` keeps the handler signature visible at ``@limiter.limit(...)``
    call sites as well as through the module-level ``limit`` alias.
    """

    def limit(
        self,
        limit_value: str | Callable[..., str],
        key_func: Callable[..., str] | None = None,
        per_method: bool = False,
        methods: list[str] | None = None,
        error_message: str | None = None,
        exempt_when: Callable[..., bool] | None = None,
        cost: int | Callable[..., int] = 1,
        override_defaults: bool = True,
    ) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """Return a rate-limit decorator preserving the wrapped signature.

        Preconditions:
            ``limit_value`` is a slowapi-compatible limit string (or callable
            returning one); the wrapped callable must accept a ``request`` or
            ``websocket`` argument (slowapi raises otherwise);
            ``exempt_when``/``cost`` callables must be safe to invoke with the
            handler's arguments by slowapi.
        Postconditions:
            The returned decorator wraps a callable ``Callable[P, R]`` and
            returns a ``Callable[P, R]`` with the same signature; enforcement
            is delegated unchanged to ``Limiter.limit``.
        """
        decorator = super().limit(
            limit_value,
            key_func=key_func,
            per_method=per_method,
            methods=methods,
            error_message=error_message,
            exempt_when=exempt_when,
            cost=cost,
            override_defaults=override_defaults,
        )
        return cast(Callable[[Callable[P, R]], Callable[P, R]], decorator)


# Single shared limiter. ``key_func`` falls back to the remote address which is
# correct for the lightweight protections we want here. Operators running the
# API behind a proxy should configure ``X-Forwarded-For`` handling at the
# proxy/middleware layer rather than overriding the key function.
limiter = _TypedLimiter(key_func=get_remote_address)

# Typed entry point for route modules: identical to ``@limiter.limit(...)``.
limit = limiter.limit


def get_limit(env_var: str, default: str) -> str:
    """Return the rate limit string for ``env_var`` falling back to ``default``.

    The value is read at import time when used as a decorator argument so
    operators must restart the process to pick up changes; tests can call this
    helper directly when they need to read the live value.

    Args:
        env_var: Name of the environment variable holding a slowapi-compatible
            limit string (e.g. ``"5/minute"``).
        default: Fallback limit string used when the variable is unset or
            blank.

    Returns:
        The configured limit string.
    """
    value = os.environ.get(env_var, "").strip()
    return value or default
