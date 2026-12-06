#!/usr/bin/env python3
"""Repository-scoped change resolution for the fleet agent hooks (#15249).

``shared_scripts/agent_check.py`` derives its lint scope from
``shared_scripts.run_mypy_diff.resolve_changed_files``, which is not part of
this repository's fleet sync. Its ``ImportError`` fallback returns an empty
change set, so every hook check silently skips, and the push range that
``scripts/pre_push_agent_check.py`` publishes through the
``FLEET_HOOK_FROM_REF``/``FLEET_HOOK_TO_REF`` environment contract has no
reader at all.

This module is the repository-owned reader of that contract. It resolves
exactly the paths inside the active change set — the push range when the
contract is present, otherwise working-tree modifications and additions —
and never falls back to a whole-tree scan. A file outside the change set
(e.g. pre-existing ruff drift on ``main``) therefore cannot reach the lint
commands that gate an agent handoff and cannot drop a review verdict.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

FROM_REF_ENV = "FLEET_HOOK_FROM_REF"
TO_REF_ENV = "FLEET_HOOK_TO_REF"

_GIT_TIMEOUT_SECONDS = 20
_STATUS_FIELD_LENGTH = 2
_PATH_OFFSET = 3  # "XY " prefix in ``git status --porcelain=v1 -z`` entries
_RENAME_STATUSES = frozenset("RC")
_RELEVANT_STATUSES = frozenset("ACMRTU")
_UNTRACKED_STATUS = "??"


def _git_text(args: list[str], cwd: Path) -> str | None:
    """Return git stdout, or None when the invocation is unusable."""
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout or ""


def _nul_entries(stdout: str) -> list[str]:
    return [entry for entry in stdout.split("\0") if entry]


def _range_change_set(cwd: Path, from_ref: str, to_ref: str) -> list[str]:
    stdout = _git_text(
        ["diff", "--name-only", "-z", "--diff-filter=ACMRT", from_ref, to_ref],
        cwd,
    )
    if stdout is None:
        return []
    return _nul_entries(stdout)


def _entry_is_relevant(status: str) -> bool:
    if status == _UNTRACKED_STATUS:
        return True
    return any(char in _RELEVANT_STATUSES for char in status)


def _working_tree_change_set(cwd: Path) -> list[str]:
    stdout = _git_text(["status", "--porcelain=v1", "-z", "--untracked-files=all"], cwd)
    if stdout is None:
        return []
    files: list[str] = []
    pending_rename_source = False
    for entry in _nul_entries(stdout):
        if pending_rename_source:
            # In -z mode the pre-rename path follows the entry as its own
            # NUL-separated token; the destination path is the lintable one.
            pending_rename_source = False
            continue
        status = entry[:_STATUS_FIELD_LENGTH]
        path = entry[_PATH_OFFSET:]
        if len(status) < _STATUS_FIELD_LENGTH or not path:
            continue
        if any(char in _RENAME_STATUSES for char in status):
            pending_rename_source = True
        if _entry_is_relevant(status):
            files.append(path)
    return files


def resolve_change_set(
    from_ref: str | None = None,
    to_ref: str | None = None,
    base_ref: str | None = None,
    cwd: Path | None = None,
) -> list[str]:
    """Return repository-relative, POSIX-separated paths in the change set.

    Precondition: ``cwd`` (default: process working directory) is the
    repository root. Resolution order:

    1. explicit ``from_ref``/``to_ref``, else the ``FLEET_HOOK_FROM_REF`` /
       ``FLEET_HOOK_TO_REF`` environment contract published by
       ``scripts/pre_push_agent_check.py`` — the push-range diff;
    2. otherwise the working tree: modified, added, renamed and untracked
       files (the agent Stop-hook session shape).

    Postcondition: the result contains only paths the change set touches.
    When no git state can be resolved the result is empty (checks skip);
    this function never falls back to a whole-tree scan.
    """
    _ = base_ref  # signature parity with the fleet resolver; unused here
    base = (cwd or Path.cwd()).resolve()
    left = (from_ref or os.environ.get(FROM_REF_ENV) or "").strip()
    right = (to_ref or os.environ.get(TO_REF_ENV) or "").strip()
    if left and right:
        files = _range_change_set(base, left, right)
    else:
        files = _working_tree_change_set(base)
    return sorted(set(files))


def install_change_resolver() -> bool:
    """Bind ``resolve_change_set`` into the fleet hook runner.

    Returns True only when ``shared_scripts.run_mypy_diff`` is absent from
    this tree — the fail-open case this module exists for. When the fleet
    resolver is available it wins and nothing is overwritten.
    """
    from shared_scripts import agent_check

    try:
        import shared_scripts.run_mypy_diff
    except ImportError:
        agent_check.resolve_changed_files = resolve_change_set
        return True
    return False
