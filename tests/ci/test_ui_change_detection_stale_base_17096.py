"""Contract: the UI audit judges only what a pull request adds to ``ui/`` (#17096).

A ``pull_request`` run checks out GitHub's synthetic merge commit, whose parents
are current ``main`` and the PR head. The base SHA in the event payload is an
ancestor of that commit, so it is also their merge base: diffing from either one
attributes every later main-side ``ui/`` commit to the PR. These tests execute
the production shell against real merge histories.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest

from tests.ci.test_ci_standard_ui_audit_gate import _steps
from tests.ci.test_pr_tier_audit_severity_gate import BASH

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(BASH is None, reason="bash required"),
]

LOCK = "ui/package-lock.json"


class _PullRequest(NamedTuple):
    recorded_base: str
    head: str


def _git(repo: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid")
    return subprocess.run(
        ["git", *identity, *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def _commit(repo: Path, path: str, text: str) -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", path)
    return _git(repo, "rev-parse", "HEAD")


def _merge_ref(
    repo: Path, *, pr_path: str, main_paths: tuple[str, ...]
) -> _PullRequest:
    """Check out a merge of advanced ``main`` and a PR opened before it moved."""
    _git(repo, "init", "-q", "-b", "main")
    base = _commit(repo, LOCK, "vulnerable\n")
    _git(repo, "checkout", "-q", "-b", "pr")
    head = _commit(repo, pr_path, "from the pull request\n")
    _git(repo, "checkout", "-q", "main")
    for path in main_paths:
        _commit(repo, path, "from main\n")
    _git(repo, "checkout", "-q", "--detach")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge ref", head)
    return _PullRequest(base, head)


def _detect(repo: Path, **env: str) -> str:
    """Run the production step and return its ``changed`` output."""
    assert BASH is not None
    output = repo / ".git" / "github_output"
    output.write_text("", encoding="utf-8")
    subprocess.run(
        [BASH, "-e", "-o", "pipefail", "-c", _steps()["Check for UI changes"]["run"]],
        cwd=repo,
        env=os.environ
        | {"PR_BASE_SHA": "", "PR_HEAD_SHA": "", "MG_BASE_SHA": ""}
        | env
        | {"GITHUB_OUTPUT": output.as_posix()},
        check=True,
        capture_output=True,
        timeout=60,
    )
    return output.read_text(encoding="utf-8").strip()


def _detect_pr(repo: Path, base: str, head: str) -> str:
    return _detect(repo, EVENT_NAME="pull_request", PR_BASE_SHA=base, PR_HEAD_SHA=head)


def test_stale_base_pr_without_ui_files_skips_the_audit(tmp_path: Path) -> None:
    pr = _merge_ref(tmp_path, pr_path="src/a.py", main_paths=(LOCK, "src/b.py"))
    # The recorded base is its own merge base with the checkout, so resolving
    # the merge base from it cannot exclude main's commits.
    assert _git(tmp_path, "merge-base", pr.recorded_base, "HEAD") == pr.recorded_base
    assert _detect_pr(tmp_path, pr.recorded_base, pr.head) == "changed=false"


@pytest.mark.parametrize("path", ["ui/package.json", LOCK])
@pytest.mark.parametrize("main_paths", [(), ("ui/src/other.ts", "src/b.py")])
def test_pr_changing_ui_still_runs_the_audit(
    tmp_path: Path, path: str, main_paths: tuple[str, ...]
) -> None:
    pr = _merge_ref(tmp_path, pr_path=path, main_paths=main_paths)
    assert _detect_pr(tmp_path, pr.recorded_base, pr.head) == "changed=true"


def test_non_merge_checkout_falls_back_to_the_recorded_base(tmp_path: Path) -> None:
    pr = _merge_ref(tmp_path, pr_path=LOCK, main_paths=("src/b.py",))
    _commit(tmp_path, "src/c.py", "HEAD^1 already holds the ui/ change\n")
    assert _detect_pr(tmp_path, pr.recorded_base, "") == "changed=true"


def test_forged_merge_commit_cannot_hide_ui_changes(tmp_path: Path) -> None:
    """HEAD^1 is trusted only when HEAD^2 is this PR's head."""
    pr = _merge_ref(tmp_path, pr_path=LOCK, main_paths=("src/b.py",))
    _git(tmp_path, "checkout", "-q", "-b", "outer")
    _git(tmp_path, "checkout", "-q", "-b", "side")
    side = _commit(tmp_path, "src/c.py", "unrelated\n")
    _git(tmp_path, "checkout", "-q", "outer")
    _git(tmp_path, "merge", "-q", "--no-ff", "-m", "forged", side)
    assert _git(tmp_path, "diff", "--name-only", "HEAD^1", "HEAD", "--", "ui") == ""
    assert _detect_pr(tmp_path, pr.recorded_base, pr.head) == "changed=true"


def test_unusable_recorded_base_runs_the_audit(tmp_path: Path) -> None:
    _merge_ref(tmp_path, pr_path="src/a.py", main_paths=())
    assert _detect_pr(tmp_path, "0" * 40, "") == "changed=true"


@pytest.mark.parametrize("path,changed", [("src/a.py", "false"), (LOCK, "true")])
def test_merge_group_still_diffs_from_its_base(
    tmp_path: Path, path: str, changed: str
) -> None:
    pr = _merge_ref(tmp_path, pr_path=path, main_paths=())
    detected = _detect(tmp_path, EVENT_NAME="merge_group", MG_BASE_SHA=pr.recorded_base)
    assert detected == f"changed={changed}"


def test_push_never_forces_the_audit(tmp_path: Path) -> None:
    _merge_ref(tmp_path, pr_path=LOCK, main_paths=())
    assert _detect(tmp_path, EVENT_NAME="push") == "changed=false"


def test_head_sha_comes_from_the_event_payload() -> None:
    env = _steps()["Check for UI changes"]["env"]
    assert env["PR_HEAD_SHA"] == "${{ github.event.pull_request.head.sha }}"
