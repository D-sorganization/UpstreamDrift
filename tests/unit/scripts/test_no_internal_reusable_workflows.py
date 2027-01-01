"""Public UD must not call internal Repository_Management reusable workflows (#14206).

GitHub refuses a public repository's call to an internal repository's
reusable workflow before any job is created, so such a workflow fails every
run with 0 jobs. Conflict Disarm did exactly that; it now calls the public
fleet-workflows provider instead (fleet-workflows#1). PR Body Lint (#16960) hit
the same wall against a private target and now runs vendored modules from the
PR base commit, so the same rule covers it without an exemption.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
CONFLICT_DISARM = WORKFLOWS / "conflict-disarm.yml"
PR_BODY_LINT = WORKFLOWS / "pr-body-lint.yml"
INTERNAL_PREFIX = "D-sorganization/Repository_Management/.github/workflows/"
FLEET_WORKFLOWS_CONFLICT_DISARM = (
    "D-sorganization/fleet-workflows/.github/workflows/reusable-conflict-disarm.yml"
)
# fleet-workflows commit that scopes the App token to the swept repo (#8).
FLEET_WORKFLOWS_PIN = "367b182c24ae3b01488fc1266130969e775023de"
# ``workflow_call.secrets`` of the provider at that pin. Re-read them on a pin bump.
FLEET_WORKFLOWS_PIN_SECRETS = {
    "JULES_APP_ID": "${{ secrets.FLEET_GENERAL_AGENT_APP_ID }}",
    "JULES_APP_PRIVATE_KEY": "${{ secrets.FLEET_GENERAL_AGENT_APP_PRIVATE_KEY }}",
}

pytestmark = pytest.mark.unit


def _jobs(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")).get("jobs") or {}


def _require(condition: bool, message: str) -> None:
    """Fail explicitly; bare asserts vanish under ``python -O``."""
    if not condition:
        pytest.fail(message)


def _workflows() -> list[Path]:
    return sorted(path for path in WORKFLOWS.glob("*.y*ml") if path.is_file())


@pytest.mark.parametrize("path", _workflows(), ids=lambda path: path.name)
def test_no_job_calls_an_internal_reusable_workflow(path: Path) -> None:
    for name, job in _jobs(path).items():
        assert not str(job.get("uses", "")).startswith(INTERNAL_PREFIX), name


def test_pr_body_lint_carries_no_exemption_and_no_reusable_call() -> None:
    """#16960: the caller used to be exempted because it *was* the violation."""
    names = [path.name for path in _workflows()]
    _require(PR_BODY_LINT.name in names, "pr-body-lint.yml must not be exempted")
    jobs = _jobs(PR_BODY_LINT)
    _require(bool(jobs), "pr-body-lint.yml must still define a job")
    for name, job in jobs.items():
        _require("uses" not in job, f"{name} must run steps, not call a reusable")


def _conflict_disarm_job() -> dict[str, Any]:
    (job,) = _jobs(CONFLICT_DISARM).values()
    return job


def test_conflict_disarm_calls_the_sha_pinned_public_provider() -> None:
    """fleet-workflows#1: one public implementation, pinned to a reviewed commit."""
    job = _conflict_disarm_job()
    workflow, _, ref = str(job.get("uses", "")).partition("@")

    assert workflow == FLEET_WORKFLOWS_CONFLICT_DISARM
    assert ref == FLEET_WORKFLOWS_PIN
    assert re.fullmatch(r"[0-9a-f]{40}", ref)
    assert "steps" not in job, "the inlined sweep must be gone"


def test_conflict_disarm_keeps_dry_run_and_the_12634_exclusion() -> None:
    job = _conflict_disarm_job()

    assert job["with"]["dry_run"] == "${{ inputs.dry_run || 'true' }}"
    assert job["with"]["exclude_prs"] == "${{ inputs.exclude_prs || '12634' }}"


def test_conflict_disarm_passes_only_secrets_the_pinned_provider_declares() -> None:
    """#15246: a key the called workflow does not declare fails every run at startup.

    The provider still names its two optional secrets after the retired Jules App,
    so the caller keeps those key names and feeds them the rotated credentials.
    """
    assert _conflict_disarm_job()["secrets"] == FLEET_WORKFLOWS_PIN_SECRETS
