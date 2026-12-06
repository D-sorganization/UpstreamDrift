"""#15249: fleet agent hooks must lint only paths inside the change set.

A ruff failure in a file the PR never touched (e.g. pre-existing drift on
``main``) must not influence the hook report that gates an agent handoff,
and must never be able to drop a SHA-bound review verdict. These tests pin
the repository-scoped resolver in ``scripts/fleet_agent_hook_scope.py`` and
the ``scripts/agent-check`` entrypoint contract.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from scripts.fleet_agent_hook_scope import (
    FROM_REF_ENV,
    TO_REF_ENV,
    install_change_resolver,
    resolve_change_set,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

pytestmark = pytest.mark.unit

_MANIFEST = """\
schema_version: 1

defaults:
  timeout_seconds: 120

checks:
  - id: ruff-check
    tool: ruff
    kind: ruff-check
    globs:
      - "**/*.py"

  - id: ruff-format
    tool: ruff
    kind: ruff-format
    globs:
      - "**/*.py"
"""


def _git(cwd: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "lane",
        "GIT_AUTHOR_EMAIL": "lane@example.invalid",
        "GIT_COMMITTER_NAME": "lane",
        "GIT_COMMITTER_EMAIL": "lane@example.invalid",
        "GIT_TERMINAL_PROMPT": "0",
    }
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    return repo


def _commit_all(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


class TestResolveChangeSet:
    def test_range_mode_returns_only_in_range_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _init_repo(tmp_path)
        (repo / "untouched_bad.py").write_text("import os\n", encoding="utf-8")
        (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        base = _commit_all(repo, "base")
        (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
        head = _commit_all(repo, "touch only app.py")
        monkeypatch.setenv(FROM_REF_ENV, base)
        monkeypatch.setenv(TO_REF_ENV, head)

        files = resolve_change_set(cwd=repo)

        assert files == ["app.py"]

    def test_range_mode_excludes_files_deleted_in_range(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _init_repo(tmp_path)
        (repo / "retired.py").write_text("VALUE = 1\n", encoding="utf-8")
        (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        base = _commit_all(repo, "base")
        (repo / "retired.py").unlink()
        (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
        head = _commit_all(repo, "delete retired.py, touch app.py")
        monkeypatch.setenv(FROM_REF_ENV, base)
        monkeypatch.setenv(TO_REF_ENV, head)

        files = resolve_change_set(cwd=repo)

        assert files == ["app.py"]

    def test_working_tree_mode_includes_modified_and_untracked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(FROM_REF_ENV, raising=False)
        monkeypatch.delenv(TO_REF_ENV, raising=False)
        repo = _init_repo(tmp_path)
        (repo / "kept.py").write_text("VALUE = 1\n", encoding="utf-8")
        (repo / "dropped.py").write_text("VALUE = 1\n", encoding="utf-8")
        _commit_all(repo, "base")
        (repo / "kept.py").write_text("VALUE = 2\n", encoding="utf-8")
        (repo / "pkg").mkdir()
        (repo / "pkg" / "new.py").write_text("VALUE = 3\n", encoding="utf-8")
        (repo / "dropped.py").unlink()

        files = resolve_change_set(cwd=repo)

        assert "kept.py" in files
        assert "pkg/new.py" in files
        assert "dropped.py" not in files

    def test_clean_tree_resolves_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(FROM_REF_ENV, raising=False)
        monkeypatch.delenv(TO_REF_ENV, raising=False)
        repo = _init_repo(tmp_path)
        (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        _commit_all(repo, "base")

        assert resolve_change_set(cwd=repo) == []

    def test_non_repository_directory_resolves_empty(self, tmp_path: Path) -> None:
        assert resolve_change_set(cwd=tmp_path) == []

    def test_partial_range_env_falls_back_to_working_tree(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = _init_repo(tmp_path)
        (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        base = _commit_all(repo, "base")
        (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
        monkeypatch.setenv(FROM_REF_ENV, base)
        monkeypatch.delenv(TO_REF_ENV, raising=False)

        files = resolve_change_set(cwd=repo)

        assert files == ["app.py"]


class TestInstallChangeResolver:
    def test_installs_repo_resolver_when_fleet_resolver_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from shared_scripts import agent_check

        monkeypatch.setitem(sys.modules, "shared_scripts.run_mypy_diff", None)
        monkeypatch.setattr(
            agent_check, "resolve_changed_files", agent_check.resolve_changed_files
        )

        assert install_change_resolver() is True
        assert agent_check.resolve_changed_files is resolve_change_set

    def test_keeps_fleet_resolver_when_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from shared_scripts import agent_check

        fake = types.ModuleType("shared_scripts.run_mypy_diff")
        fake.resolve_changed_files = lambda **_kwargs: []
        monkeypatch.setitem(sys.modules, "shared_scripts.run_mypy_diff", fake)
        monkeypatch.setattr(
            agent_check, "resolve_changed_files", agent_check.resolve_changed_files
        )
        original = agent_check.resolve_changed_files

        assert install_change_resolver() is False
        assert agent_check.resolve_changed_files is original


class TestAgentCheckChangeScope:
    def test_run_all_never_lints_paths_outside_change_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from shared_scripts import agent_check

        repo = _init_repo(tmp_path)
        hooks = repo / "fleet-hooks"
        hooks.mkdir()
        (hooks / "manifest.yml").write_text(_MANIFEST, encoding="utf-8")
        # "untouched_bad.py" stands in for pre-existing lint drift on main:
        # it is not part of the push range below.
        (repo / "untouched_bad.py").write_text("import os\n", encoding="utf-8")
        (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
        base = _commit_all(repo, "base")
        (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
        head = _commit_all(repo, "touch only app.py")
        monkeypatch.setenv(FROM_REF_ENV, base)
        monkeypatch.setenv(TO_REF_ENV, head)

        commands: list[list[str]] = []

        def fake_run(
            cmd: list[str],
            root: Path,
            timeout: int,
            *,
            ruff_module: bool = False,
        ) -> subprocess.CompletedProcess[str]:
            del root, timeout, ruff_module
            commands.append(list(cmd))
            # Any attempt to lint the untouched file would fail the report.
            failed = "untouched_bad.py" in cmd
            return subprocess.CompletedProcess(
                cmd, 1 if failed else 0, stdout="", stderr=""
            )

        monkeypatch.setattr(agent_check, "resolve_changed_files", resolve_change_set)
        monkeypatch.setattr(agent_check, "_ruff_exe", lambda: sys.executable)
        monkeypatch.setattr(agent_check, "_run", fake_run)

        report = agent_check.run_all(repo)

        linted: list[str] = []
        for cmd in commands:
            tail = cmd[cmd.index("ruff") + 1 :]
            linted.extend(
                tok
                for tok in tail
                if not tok.startswith("-") and tok not in ("check", "format")
            )
        assert linted == ["app.py", "app.py"]
        assert "untouched_bad.py" not in linted
        assert "." not in linted
        assert report.changed_files == ["app.py"]
        assert report.exit_code == 0


class TestAgentCheckEntrypoint:
    def test_entrypoint_reports_json_on_current_checkout(self) -> None:
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "agent-check")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        payload = json.loads(result.stdout)
        assert payload["schema_version"] == 1
        assert payload["enabled"] is True
