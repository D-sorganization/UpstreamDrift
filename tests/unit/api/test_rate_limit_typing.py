"""Tests for the ParamSpec/TypeVar-typed ``limit`` decorator (#16613)."""

from __future__ import annotations

import asyncio
import inspect
import typing

import pytest

pytestmark = pytest.mark.unit


def test_limit_preserves_sync_signature_and_hints() -> None:
    from src.api.rate_limit import limit

    @limit("100/minute", exempt_when=lambda: True)
    def handler(request: object, user_id: int, retry: bool = False) -> str:
        return f"{user_id}:{retry}"

    hints = typing.get_type_hints(handler)
    assert hints == {
        "request": object,
        "user_id": int,
        "retry": bool,
        "return": str,
    }
    assert list(inspect.signature(handler).parameters) == [
        "request",
        "user_id",
        "retry",
    ]
    assert handler(object(), 7, retry=True) == "7:True"


def test_limit_preserves_async_signature_and_hints() -> None:
    from src.api.rate_limit import limit

    @limit("100/minute", exempt_when=lambda: True)
    async def handler(request: object, name: str) -> int:
        return len(name)

    hints = typing.get_type_hints(handler)
    assert hints == {"request": object, "name": str, "return": int}
    assert asyncio.run(handler(object(), "abcd")) == 4


def test_limit_rejects_handler_without_request_argument() -> None:
    from src.api.rate_limit import limit

    with pytest.raises(Exception, match="request"):

        @limit("100/minute")
        def handler(user_id: int) -> str:  # noqa: ARG001
            return str(user_id)


def test_rate_limit_module_uses_paramspec_and_typevar() -> None:
    import src.api.rate_limit as rate_limit

    source = inspect.getsource(rate_limit)
    assert "ParamSpec" in source
    assert "TypeVar" in source
    assert callable(rate_limit.limit)
    assert callable(rate_limit.limiter.limit)
