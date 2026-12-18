"""Contract: live-network `npm audit` must never block merge_group runs.

Outage history: UD#11594, UD#16130, and a third time when the
"Check for UI changes" step forced ``changed=true`` on every non-PR event, so
a registry advisory published at any moment failed every merge_group run.

Contract:
  * merge_group diffs against ``merge_group.base_sha`` (real ui/ changes only).
  * The blocking ``npm audit`` runs on pull_request events only.
  * A scheduled advisory workflow reports advisories without blocking merges.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
CI_STANDARD = ROOT / ".github/workflows/ci-standard.yml"
ADVISORY = ROOT / ".github/workflows/ui-npm-audit-advisory.yml"


def _steps() -> dict[str, dict]:
    wf = yaml.safe_load(CI_STANDARD.read_text(encoding="utf-8"))
    return {s["name"]: s for s in wf["jobs"]["code-quality"]["steps"] if "name" in s}


def test_ui_change_detection_diffs_merge_group_against_base_sha() -> None:
    step = _steps()["Check for UI changes"]
    assert "github.event.merge_group.base_sha" in step["env"]["MG_BASE_SHA"]
    assert "merge_group)" in step["run"]
    # Unknown/empty base must resolve to changed=false, never force true.
    assert 'if [ -z "$base" ]' in step["run"]


def test_blocking_npm_audit_is_pull_request_only() -> None:
    cond = _steps()["UI Security Audit"]["if"]
    assert "steps.ui_changes.outputs.changed == 'true'" in cond
    assert "github.event_name == 'pull_request'" in cond


def test_advisory_workflow_is_scheduled_and_non_blocking() -> None:
    assert ADVISORY.exists(), "scheduled advisory npm audit workflow is missing"
    wf = yaml.safe_load(ADVISORY.read_text(encoding="utf-8"))
    triggers = wf.get("on") or wf.get(True)
    assert "schedule" in triggers
    assert "pull_request" not in triggers and "merge_group" not in triggers
    assert "npm audit" in ADVISORY.read_text(encoding="utf-8")
