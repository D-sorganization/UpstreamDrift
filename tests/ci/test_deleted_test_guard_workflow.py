"""Reviewed test retirements must fail early and remain enforced in the queue."""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def test_deleted_test_guard_precedes_dependency_install_at_pr_time() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci-standard.yml").read_text())
    job = workflow["jobs"]["code-quality"]
    steps = job["steps"]
    guard = next(
        s for s in steps if s.get("name") == "Validate Reviewed Test Retirements"
    )
    assert guard["if"] == "github.event_name == 'pull_request'"
    assert guard["env"]["BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    assert (
        'check_deleted_test_files.py --base-ref "$BASE_SHA" --head HEAD' in guard["run"]
    )
    assert "continue-on-error" not in guard
    assert "fallback-to-base" not in guard["run"]
    install = next(s for s in steps if s.get("name") == "Install Quality Tools")
    assert steps.index(guard) < steps.index(install)
    checkout = next(s for s in steps if "actions/checkout@" in s.get("uses", ""))
    assert checkout["with"]["fetch-depth"] == 0
    assert "code-quality" in workflow["jobs"]["quality-gate"]["needs"]


def test_merged_result_retirement_enforcement_is_retained() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci-standard.yml").read_text())
    core = workflow["jobs"]["tests"]
    script = "\n".join(s.get("run", "") for s in core["steps"])
    assert "check_deleted_test_files.py" in script
    assert "github.event.merge_group.base_sha" in script
    assert "--output" in script
