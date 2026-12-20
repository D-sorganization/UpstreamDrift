"""Contracts for the report-only PR body lint reusable caller (RM #2427, #16925)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pr-body-lint.yml"
# A public action pin, not a credential. Do not add `pragma: allowlist
# secret`: `detect-secrets scan --only-allowlisted` disables the allowlist
# filter to verify pragma'd lines, so a pragma here turns the public SHA
# into a reported finding and fails the whole-tree merge_group step.
PINNED_SHA = "4124237d25c8e16b8a92f1a6243400769b5337fe"


def test_pr_body_lint_is_a_report_only_pull_request_target_caller() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    on = workflow.get("on", workflow.get(True, {}))
    assert isinstance(on, dict)
    target = on["pull_request_target"]
    assert set(target["types"]) == {"opened", "edited"}
    assert workflow["permissions"] == {
        "contents": "read",
        "issues": "read",
        "pull-requests": "read",
    }
    job = workflow["jobs"]["lint"]
    assert "runs-on" not in job
    uses = str(job["uses"])
    assert PINNED_SHA in uses
    assert set(job["with"]) == {
        "pr_number",
        "repo_owner",
        "repo_name",
        "enforce_closes",
    }
    # Closes-link check (#16925) stays report-only until the baseline is
    # measured; flipping to required is a separate owner-gated step.
    enforce = job["with"]["enforce_closes"]
    assert enforce is False
    assert type(enforce) is bool
    assert "checkout" not in WORKFLOW.read_text(encoding="utf-8").lower()


def test_pr_body_lint_never_runs_on_merge_group() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    on = workflow.get("on", workflow.get(True, {}))
    assert isinstance(on, dict)
    # merge_group payloads carry no PR body; the check must be a no-op
    # there (handled inside the reusable), never a trigger here.
    assert "merge_group" not in on
    assert set(on) == {"pull_request_target"}
