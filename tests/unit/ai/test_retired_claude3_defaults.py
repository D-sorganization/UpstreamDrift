"""Retired ``claude-3-*`` defaults must not ship (issue #16491).

Mirrors the Tools-first cleanup: the shared Anthropic default, the
provider registry, the adapter static catalogue, and ``.env.example``
must all use the current ``claude-*-4-5`` model ids.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit]

REPO_ROOT = Path(__file__).resolve().parents[3]
CURRENT_MODELS = ("claude-sonnet-4-5", "claude-opus-4-5", "claude-haiku-4-5")


def test_default_anthropic_model_is_current() -> None:
    """The shared Anthropic default is the current Sonnet model."""
    from src.shared.python.ai.config import DEFAULT_ANTHROPIC_MODEL, get_anthropic_model

    assert DEFAULT_ANTHROPIC_MODEL == "claude-sonnet-4-5"
    assert not DEFAULT_ANTHROPIC_MODEL.startswith("claude-3")


def test_get_anthropic_model_defaults_to_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no env override, ``get_anthropic_model()`` returns the current default."""
    from src.shared.python.ai.config import get_anthropic_model

    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert get_anthropic_model() == "claude-sonnet-4-5"


def test_anthropic_adapter_static_catalogue_has_no_retired_models() -> None:
    """The offline fallback catalogue contains only current model ids."""
    from src.shared.python.ai.adapters.anthropic_adapter import AnthropicAdapter

    models = AnthropicAdapter._STATIC_MODELS
    assert models == CURRENT_MODELS
    assert all(not name.startswith("claude-3") for name in models)


def test_env_example_anthropic_model_is_current() -> None:
    """``.env.example`` documents the current Anthropic default."""
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")

    assert "claude-3" not in text
    assert "ANTHROPIC_MODEL=claude-sonnet-4-5" in text


def test_provider_registry_has_no_retired_claude3_defaults() -> None:
    """Provider registry defaults/models carry no retired ``claude-3-*`` id."""
    try:
        from src.shared.python.ai.gui._provider_registry_data import (
            AIProvider,
            PROVIDER_INFO,
            provider_default_model,
        )
    except (ImportError, OSError) as exc:  # PyQt6 unavailable in this env
        pytest.skip(f"provider registry not importable: {exc}")

    for provider in (AIProvider.ANTHROPIC, AIProvider.CLAUDE_CLI, AIProvider.CLINE_CLI):
        assert provider_default_model(provider) == "claude-sonnet-4-5"
        models = [str(m) for m in PROVIDER_INFO[provider].get("models", [])]  # type: ignore[attr-defined]
        claude_models = [m for m in models if m.startswith("claude-")]
        assert claude_models
        assert all(not m.startswith("claude-3") for m in claude_models)

    assert tuple(PROVIDER_INFO[AIProvider.ANTHROPIC]["models"]) == CURRENT_MODELS  # type: ignore[arg-type]
