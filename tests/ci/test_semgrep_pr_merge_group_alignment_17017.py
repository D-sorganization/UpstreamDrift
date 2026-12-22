"""Semgrep must fail the PR, not surface only in the merge queue (#17017).

Grounding on ``origin/main``: Semgrep runs in the local (non-reusable)
``security-scans`` job of ``.github/workflows/ci-standard.yml``. That job was
gated to the full tier or ``push``; ``pull_request`` is the fast tier
(``scripts/ci/classify_event_tier.py``) while ``merge_group`` is full, so the
job — including its already PR-delta-scoped Semgrep step — was skipped on
every PR and only evaluated in the merge queue.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github/workflows/ci-standard.yml"

pytestmark = pytest.mark.unit

EXPECTED_SEMGREP_CONFIGS = ["p/python", "p/security-audit", "p/owasp-top-ten"]


def _loaded() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return loaded


def _triggers() -> dict[str, Any]:
    loaded: Any = _loaded()
    triggers: dict[str, Any] = loaded.get(True, loaded.get("on"))
    return triggers


def _semgrep_step_run() -> str:
    job = _loaded()["jobs"]["security-scans"]
    step = next(s for s in job["steps"] if s.get("name") == "Semgrep SAST Scan")
    return str(step["run"])


def _semgrep_invocations() -> list[str]:
    return [
        line.strip()
        for line in _semgrep_step_run().splitlines()
        if line.strip().startswith("semgrep ")
    ]


def _diff_path_lists() -> list[tuple[str, ...]]:
    """Pathspec tuple of every ``git diff`` block in the Semgrep step."""
    lists: list[tuple[str, ...]] = []
    for block in re.findall(
        r"git diff --name-only[^\n]*\\\n((?:[^\n]*\\\n)*[^\n]*)", _semgrep_step_run()
    ):
        lists.append(tuple(re.findall(r"'([^']+)'", block)))
    return lists


def test_semgrep_workflow_is_local_and_triggers_on_pr_and_merge_group() -> None:
    """The Semgrep workflow is this repo's CI Standard, not a reusable call."""
    triggers = _triggers()
    for event in ("pull_request", "merge_group", "push"):
        assert event in triggers, f"ci-standard.yml must trigger on {event}"
    # No pull_request path filter may exclude files merge_group evaluates:
    # the workflow always runs and changed-paths decides scope downstream.
    assert "paths" not in (triggers.get("pull_request") or {})


def test_security_scans_job_runs_on_pull_request_like_merge_group() -> None:
    """PR (fast tier) must not skip the job that merge_group (full) runs."""
    condition = str(_loaded()["jobs"]["security-scans"]["if"])
    assert "needs.changed-paths.outputs.code == 'true'" in condition
    assert "needs.changed-paths.outputs.tier == 'full'" in condition
    assert "github.event_name == 'push'" in condition
    assert "github.event_name == 'pull_request'" in condition
    assert "github.event_name == 'merge_group'" in condition


def test_quality_gate_requires_security_scans_success_on_pull_request() -> None:
    """The aggregate must expect ``security-scans`` success on a PR, not skip."""
    workflow_text = WORKFLOW.read_text(encoding="utf-8")
    gate = workflow_text.split("expected_for_gate() {", 1)[1].split("gates=", 1)[0]
    assert '"$EVENT_NAME" = "push"' in gate
    assert '"$EVENT_NAME" = "pull_request"' in gate


def test_semgrep_rule_scope_is_identical_on_every_path() -> None:
    """Every Semgrep invocation uses the same configs and fails on findings."""
    invocations = _semgrep_invocations()
    assert invocations, "expected Semgrep invocations in the security-scans job"
    for invocation in invocations:
        configs = re.findall(r"--config\s+(\S+)", invocation)
        assert configs == EXPECTED_SEMGREP_CONFIGS, invocation
        assert "--error" in invocation, invocation


def test_semgrep_file_coverage_is_identical_on_every_path() -> None:
    """PR, push and merge_group diff blocks scan the same pathspec list."""
    lists = _diff_path_lists()
    assert len(lists) >= 3, f"expected PR/push/merge_group blocks, got {lists}"
    first = lists[0]
    assert first, "Semgrep diff blocks must name scanned paths"
    assert "tests/**/*.py" in first
    for other in lists[1:]:
        assert other == first
