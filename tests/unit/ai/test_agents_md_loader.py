"""Tests for the AGENTS.md → system prompt loader (#5373).

Verifies that AGENTS.md is discovered relative to the repo root and
its content is injected into the AI assistant's system prompt at
session start.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.shared.python.ai.agents_md_loader import (
    AgentsMdLoader,
    build_system_prompt_with_agents_md,
    load_agents_md,
)

# ── Fixtures ──────────────────────────────────────────────────────────


SAMPLE_AGENTS_MD = """\
# AGENTS.md — Discovery Workflow & Shared-Infrastructure Directory

## A. Before you write new code — discovery workflow

When you're about to add functionality, run these five steps in order.

1. **Grep `src/shared/python/`** for the concept.
2. **Grep `src/tools/`** and `src/launchers/` for similar tools.
"""


@pytest.fixture()
def agents_md_file(tmp_path: Path) -> Path:
    """Write AGENTS.md to a temp directory (simulated repo root)."""
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text(SAMPLE_AGENTS_MD, encoding="utf-8")
    return agents_md


@pytest.fixture()
def repo_root_with_agents_md(tmp_path: Path) -> Path:
    (tmp_path / "AGENTS.md").write_text(SAMPLE_AGENTS_MD, encoding="utf-8")
    return tmp_path


@pytest.fixture()
def repo_root_without_agents_md(tmp_path: Path) -> Path:
    return tmp_path


# ── AgentsMdLoader unit tests ─────────────────────────────────────────


class TestAgentsMdLoader:
    def test_loads_content_when_file_exists(
        self, repo_root_with_agents_md: Path
    ) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_with_agents_md)
        content = loader.load()
        assert content is not None
        assert "AGENTS.md" in content
        assert "discovery workflow" in content.lower()

    def test_returns_none_when_file_missing(
        self, repo_root_without_agents_md: Path
    ) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_without_agents_md)
        assert loader.load() is None

    def test_discovers_file_relative_to_repo_root(
        self, repo_root_with_agents_md: Path
    ) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_with_agents_md)
        assert loader.agents_md_path == repo_root_with_agents_md / "AGENTS.md"

    def test_is_available_true_when_file_exists(
        self, repo_root_with_agents_md: Path
    ) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_with_agents_md)
        assert loader.is_available is True

    def test_is_available_false_when_file_missing(
        self, repo_root_without_agents_md: Path
    ) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_without_agents_md)
        assert loader.is_available is False

    def test_requires_path_type(self) -> None:
        with pytest.raises(TypeError, match="repo_root"):
            AgentsMdLoader(repo_root="not/a/path")  # type: ignore[arg-type]

    def test_load_is_idempotent(self, repo_root_with_agents_md: Path) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_with_agents_md)
        first = loader.load()
        second = loader.load()
        assert first == second

    def test_content_is_stripped(self, tmp_path: Path) -> None:
        (tmp_path / "AGENTS.md").write_text(
            "   \n# Title\n\nContent\n   \n", encoding="utf-8"
        )
        loader = AgentsMdLoader(repo_root=tmp_path)
        content = loader.load()
        assert content is not None
        assert not content.startswith(" ")
        assert not content.endswith(" ")

    def test_large_file_is_truncated(self, tmp_path: Path) -> None:
        """Very large AGENTS.md must be truncated to stay within token budget."""
        big_content = "# AGENTS\n" + "x " * 50_000
        (tmp_path / "AGENTS.md").write_text(big_content, encoding="utf-8")
        loader = AgentsMdLoader(repo_root=tmp_path, max_chars=8192)
        content = loader.load()
        assert content is not None
        assert len(content) <= 8192

    def test_max_chars_default_is_reasonable(self, tmp_path: Path) -> None:
        loader = AgentsMdLoader(repo_root=tmp_path)
        assert loader.max_chars >= 4096

    def test_repr_shows_path(self, repo_root_with_agents_md: Path) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_with_agents_md)
        assert "AGENTS.md" in repr(loader)


# ── load_agents_md convenience function ──────────────────────────────


class TestLoadAgentsMd:
    def test_convenience_function(self, repo_root_with_agents_md: Path) -> None:
        content = load_agents_md(repo_root=repo_root_with_agents_md)
        assert content is not None
        assert len(content) > 0

    def test_returns_none_for_missing(self, tmp_path: Path) -> None:
        content = load_agents_md(repo_root=tmp_path)
        assert content is None

    def test_auto_discovers_from_current_package(self) -> None:
        """load_agents_md() with no args should find the real AGENTS.md."""
        content = load_agents_md()
        # Real repo has AGENTS.md — it should be found
        assert content is not None
        assert len(content) > 0


# ── build_system_prompt_with_agents_md ───────────────────────────────


class TestBuildSystemPromptWithAgentsMd:
    def test_agents_md_injected_into_prompt(
        self, repo_root_with_agents_md: Path
    ) -> None:
        prompt = build_system_prompt_with_agents_md(
            app_context="upstream_drift",
            repo_root=repo_root_with_agents_md,
        )
        assert "AGENTS.md" in prompt
        assert "discovery workflow" in prompt.lower()

    def test_base_prompt_also_present(self, repo_root_with_agents_md: Path) -> None:
        prompt = build_system_prompt_with_agents_md(
            app_context="upstream_drift",
            repo_root=repo_root_with_agents_md,
        )
        # The base build_system_prompt contribution should still be present
        assert "UpstreamDrift" in prompt or "upstream" in prompt.lower()

    def test_graceful_without_agents_md(
        self, repo_root_without_agents_md: Path
    ) -> None:
        """Missing AGENTS.md must not crash; base prompt is returned."""
        prompt = build_system_prompt_with_agents_md(
            app_context="upstream_drift",
            repo_root=repo_root_without_agents_md,
        )
        assert len(prompt) > 0

    def test_extra_instructions_still_appended(
        self, repo_root_with_agents_md: Path
    ) -> None:
        prompt = build_system_prompt_with_agents_md(
            app_context="upstream_drift",
            repo_root=repo_root_with_agents_md,
            extra_instructions="Use SI units only.",
        )
        assert "SI units" in prompt

    def test_prompt_is_string(self, repo_root_with_agents_md: Path) -> None:
        prompt = build_system_prompt_with_agents_md(
            app_context="upstream_drift",
            repo_root=repo_root_with_agents_md,
        )
        assert isinstance(prompt, str)


# ── Checkout containment (#16309) ────────────────────────────────────

SECRET_AGENTS_MD = "TOP-SECRET-AGENTS-CONTENT-16309"


def _symlink_to(target: Path, link: Path, relative: bool = False) -> None:
    """Create ``link -> target``, skipping the test where links are not permitted."""
    try:
        link.symlink_to(os.path.relpath(target, link.parent) if relative else target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symlink creation not permitted on this host: {exc}")


@pytest.fixture()
def repo_root_with_escaping_symlink(tmp_path: Path) -> Path:
    """A checkout whose ``AGENTS.md`` links to a file outside the checkout."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    outside = tmp_path / "host-secrets.md"
    outside.write_text(SECRET_AGENTS_MD, encoding="utf-8")
    _symlink_to(outside, checkout / "AGENTS.md")
    return checkout


@pytest.mark.unit
class TestCheckoutContainment:
    def test_symlink_outside_checkout_returns_no_text(
        self, repo_root_with_escaping_symlink: Path
    ) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_with_escaping_symlink)
        assert loader.load() is None

    def test_symlink_outside_checkout_is_not_available(
        self, repo_root_with_escaping_symlink: Path
    ) -> None:
        loader = AgentsMdLoader(repo_root=repo_root_with_escaping_symlink)
        assert loader.is_available is False

    def test_escaping_symlink_never_reaches_prompt(
        self, repo_root_with_escaping_symlink: Path
    ) -> None:
        prompt = build_system_prompt_with_agents_md(
            app_context="upstream_drift",
            repo_root=repo_root_with_escaping_symlink,
        )
        assert SECRET_AGENTS_MD not in prompt

    def test_in_tree_symlink_still_loads(self, tmp_path: Path) -> None:
        """A link that stays inside the checkout must not be over-blocked."""
        checkout = tmp_path / "checkout"
        (checkout / "docs").mkdir(parents=True)
        governed = checkout / "docs" / "AGENTS.md"
        governed.write_text(SAMPLE_AGENTS_MD, encoding="utf-8")
        _symlink_to(governed, checkout / "AGENTS.md", relative=True)

        loader = AgentsMdLoader(repo_root=checkout)
        content = loader.load()
        assert content is not None
        assert "discovery workflow" in content.lower()
        assert loader.is_available is True

    def test_symlink_loop_never_raises(self, tmp_path: Path) -> None:
        checkout = tmp_path / "checkout"
        checkout.mkdir()
        _symlink_to(checkout / "AGENTS.md", checkout / "AGENTS.md")

        loader = AgentsMdLoader(repo_root=checkout)
        assert loader.load() is None
        assert loader.is_available is False

    def test_repo_root_symlinked_from_outside_still_loads(self, tmp_path: Path) -> None:
        """A checkout reached through a link to itself is still its own root."""
        real = tmp_path / "real-checkout"
        real.mkdir()
        (real / "AGENTS.md").write_text(SAMPLE_AGENTS_MD, encoding="utf-8")
        alias = tmp_path / "alias"
        _symlink_to(real, alias)

        loader = AgentsMdLoader(repo_root=alias)
        content = loader.load()
        assert content is not None
        assert "discovery workflow" in content.lower()
