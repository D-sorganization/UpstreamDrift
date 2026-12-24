"""Anti-phantom-merge never uses PR-head code and re-evaluates on every event.

The workflow runs on ``pull_request`` only (including ``labeled`` /
``unlabeled``). It must check out trusted base code only and read the PR's
files and commits from the REST API, and the checks step must not be limited
to one event (RM#1989).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github/workflows/anti-phantom-merge.yml"
)
HEAD_REF = re.compile(
    r"pull_request\.head\.(sha|ref)|github\.head_ref|refs/pull/|gh\s+pr\s+checkout"
)


def _steps() -> list[dict[str, Any]]:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    return data["jobs"]["guard"]["steps"]


def _checks_step() -> dict[str, Any]:
    return next(s for s in _steps() if s.get("name") == "Run phantom guard checks")


def test_no_step_checks_out_or_fetches_pr_head() -> None:
    offenders = []
    for step in _steps():
        text = str(step.get("with", "")) + str(step.get("run", ""))
        if HEAD_REF.search(text):
            offenders.append(step.get("name"))
    assert offenders == []


def test_checkout_uses_base_sha_only() -> None:
    checkouts = [s for s in _steps() if "actions/checkout" in s.get("uses", "")]
    assert checkouts, "trusted base checkout is required for the Rule 3 helper"
    for step in checkouts:
        assert step["with"]["ref"] == "${{ github.event.pull_request.base.sha }}"
        assert "if" not in step, "checkout must be unconditional"


def test_checks_step_runs_on_every_event() -> None:
    condition = str(_checks_step().get("if", ""))
    assert "event_name" not in condition
    assert "override" in condition


def test_changed_files_and_commits_come_from_the_rest_api() -> None:
    run = _checks_step()["run"]
    assert 'pulls/$PR_NUMBER/files" --paginate' in run
    assert 'pulls/$PR_NUMBER/commits" --paginate' in run
    assert "git diff" not in run
    assert "git log" not in run
    assert "git merge-base" not in run


def test_run_blocks_do_not_interpolate_untrusted_expressions() -> None:
    for step in _steps():
        assert "${{" not in str(step.get("run", "")), step.get("name")


def test_concurrency_group_separates_event_types() -> None:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert "github.event_name" in data["concurrency"]["group"]


def test_does_not_use_pull_request_target() -> None:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    on = data.get("on", data.get(True))
    if isinstance(on, (dict, list)):
        assert "pull_request_target" not in on


def _run_rule2(title: str, changed: list[str]) -> subprocess.CompletedProcess[str]:
    """Execute the workflow's own Rule 2 shell with ``fail`` stubbed out."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is required to execute the Rule 2 shell")
    run = _checks_step()["run"]
    rule2 = run.split("# -------- Rule 2", 1)[1].split("# -------- Rule 3", 1)[0]
    script = (
        'set -euo pipefail\nfail() { echo "RULE $1: $2"; exit 1; }\n'
        f"# -------- Rule 2{rule2}"
    )
    return subprocess.run(
        [bash, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env={
            "PATH": os.environ.get("PATH", ""),
            "PR_TITLE": title,
            "CHANGED_FILES": "\n".join(changed),
            "NUM_CHANGED": str(len(changed)),
        },
    )


@pytest.mark.parametrize(
    "path",
    [
        "ui/src/App.tsx",
        "ui/src-tauri/src/main.rs",
        "src/a.py",
        "rust_core/lib.rs",
        "api/main.py",
    ],
)
def test_rule2_counts_implementation_roots(path: str) -> None:
    result = _run_rule2("feat(ui): add viewer", [path])
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "path",
    [
        "docs/ui/guide.md",
        "tests/ui/test_a.py",
        "uikit/a",
        "ui/README.md",
        "ui/assets/README.md",
        "ui/package-lock.json",
    ],
)
def test_rule2_still_rejects_feature_claim_without_implementation(path: str) -> None:
    result = _run_rule2("feat(ui): add viewer", [path])
    assert result.returncode == 1
    assert "RULE 2" in result.stdout
    assert "`ui/src/`" in result.stdout
