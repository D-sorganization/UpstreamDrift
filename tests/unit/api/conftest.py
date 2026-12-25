"""Fixtures for unit tests in tests/unit/api."""

from __future__ import annotations

from typing import Iterator
import pytest


@pytest.fixture(autouse=True)
def _reset_api_rate_limiter(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Disable SlowAPI rate limiter and clear storage between unit tests to prevent spurious 429s."""
    try:
        from src.api.rate_limit import limiter

        monkeypatch.setattr(limiter, "enabled", False)
        storage = getattr(limiter, "_storage", None)
        if storage is not None:
            if hasattr(storage, "storage") and hasattr(storage.storage, "clear"):
                storage.storage.clear()
            if hasattr(storage, "events") and hasattr(storage.events, "clear"):
                storage.events.clear()
            if hasattr(storage, "reset"):
                storage.reset()
        if hasattr(limiter, "reset"):
            limiter.reset()
    except (ImportError, AttributeError, RuntimeError):
        pass
    yield


@pytest.fixture(autouse=True)
def _stub_claude_cli_for_tool_gates(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Register ``claude_ask`` for the tool-gate tests on hosts without the CLI.

    The registrar offers ``claude_ask`` only when ``claude`` is on ``PATH``, so
    the host gate would otherwise go untested on CI runners (#17304).
    """
    if request.module.__name__.endswith("test_chat_service_tool_gates"):
        from src.shared.python.ai.tools.cli_tools import ClaudeCodeTool

        monkeypatch.setattr(ClaudeCodeTool, "is_available", lambda _self: True)
