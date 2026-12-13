"""Least-privilege contract for Bot CI Trigger (issue #15766)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "Bot-CI-Trigger.yml"
APP_TOKEN_ACTION = (
    "actions/create-github-app-token@64ab729a6294000f5aa4a4bc0b73d1f32bc45510"
)
APP_TOKEN = "${{ steps.app-token.outputs.token }}"


def _workflow_text() -> str:
    return WORKFLOW_PATH.read_text(encoding="utf-8")


def _workflow() -> dict[str, object]:
    loaded = yaml.safe_load(_workflow_text())
    if not isinstance(loaded, dict):
        raise AssertionError("Bot-CI-Trigger.yml must be a mapping")
    return loaded


def test_bot_ci_trigger_mints_least_privilege_app_token() -> None:
    """The trigger job mints a pinned App token and grants no default permissions.

    Postcondition: the workflow GITHUB_TOKEN starts with an empty permission
    set, the trigger job holds only actions write and pull-request read, and
    the token step requests those same two App permissions.
    """
    workflow = _workflow()
    text = _workflow_text()
    jobs = workflow["jobs"]
    if not isinstance(jobs, dict):
        raise AssertionError("jobs must be a mapping")
    job = jobs["check-and-trigger"]
    if not isinstance(job, dict):
        raise AssertionError("check-and-trigger must be a mapping")

    assert workflow["permissions"] == {}
    assert job["permissions"] == {
        "actions": "write",
        "pull-requests": "read",
    }

    steps = job["steps"]
    if not isinstance(steps, list):
        raise AssertionError("steps must be a list")
    token_step = next(step for step in steps if step.get("id") == "app-token")
    assert token_step["uses"] == APP_TOKEN_ACTION
    inputs = token_step["with"]
    assert inputs["app-id"] == "${{ secrets.JULES_APP_ID }}"
    assert inputs["private-key"] == "${{ secrets.JULES_APP_PRIVATE_KEY }}"
    assert inputs["owner"] == "${{ github.repository_owner }}"
    assert inputs["repositories"] == "${{ github.event.repository.name }}"
    assert inputs["permission-actions"] == "write"
    assert inputs["permission-pull-requests"] == "read"
    permission_keys = sorted(
        key for key in inputs if str(key).startswith("permission-")
    )
    assert permission_keys == [
        "permission-actions",
        "permission-pull-requests",
    ]

    trigger = next(step for step in steps if step.get("name") == "Trigger CI for PRs")
    assert trigger["env"]["GH_TOKEN"] == APP_TOKEN

    assert "BOT_PAT" not in text
    assert "RUNNER_CHECK_TOKEN" not in text
    assert "--allow-empty" not in text
    assert "git commit" not in text
    assert "git push" not in text


def test_bot_ci_trigger_job_routes_via_pick_runner() -> None:
    """The trigger job must run on the runner selected by pick-runner.

    Regression guard for the review on PR #16599: routing this job to
    ``ubuntu-latest`` (commit ``ae8b60af``) violates the local-only
    workflow routing policy, so the dropped commit must not return.
    A self-hosted runner losing server communication is transient
    infrastructure failure, not grounds to move the job to a hosted
    runner.
    """
    workflow = _workflow()
    jobs = workflow["jobs"]
    if not isinstance(jobs, dict):
        raise AssertionError("jobs must be a mapping")
    job = jobs["check-and-trigger"]
    if not isinstance(job, dict):
        raise AssertionError("check-and-trigger must be a mapping")

    assert job["runs-on"] == "${{ needs.pick-runner.outputs.runner }}"


def test_bot_ci_trigger_dispatches_only_same_repo_heads() -> None:
    """A missing approve falls through to same-repo workflow_dispatch only.

    ci-standard.yml is not dispatched: that event selects its full-audit lane.
    """
    text = _workflow_text()
    guard = '[ "$head_repo" != "$GITHUB_REPOSITORY" ]'
    dispatch = 'gh workflow run quality-gate.yml --ref "$branch"'

    assert guard in text
    assert dispatch in text
    assert text.index(guard) < text.index(dispatch)
    assert "gh workflow run ci-standard.yml" not in text
    assert "status=action_required" in text
    assert "/approve" in text
