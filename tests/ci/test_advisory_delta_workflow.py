"""Workflow wiring of the npm advisory-delta gate (#16905, Fix 1a)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ci_tier_contract import run_aggregate, workflow

JOB = "dependency-advisory-delta"

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        os.name == "nt" or not shutil.which("bash"), reason="POSIX Bash required"
    ),
]


def _job() -> dict[str, Any]:
    job: dict[str, Any] = workflow()["jobs"][JOB]
    return job


def _step(step_id: str) -> dict[str, Any]:
    step: dict[str, Any] = next(s for s in _job()["steps"] if s.get("id") == step_id)
    return step


def _git(repo: Path, *args: str) -> str:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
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


def _detect(
    repo: Path, *, event: str, pr_base: str = "", mq_base: str = ""
) -> tuple[int, str]:
    """Execute the production change-detection shell; return (exit, outputs)."""
    output = repo.parent / "github_output"
    output.write_text("", encoding="utf-8")
    env = os.environ | {
        "EVENT_NAME": event,
        "PR_BASE": pr_base,
        "MQ_BASE": mq_base,
        "GITHUB_OUTPUT": str(output),
    }
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", _step("ui-lock")["run"]],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return result.returncode, output.read_text(encoding="utf-8")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q")
    _commit(path, "ui/package-lock.json", "{}")
    return path


def test_job_runs_only_for_same_repo_pull_requests_and_the_merge_queue() -> None:
    condition = _job()["if"]
    assert "github.event_name == 'pull_request'" in condition
    assert "github.event_name == 'merge_group'" in condition
    assert "head.repo.full_name == github.repository" in condition
    assert "needs.changed-paths.outputs.code == 'true'" in condition


def test_base_shas_come_from_the_event_payload() -> None:
    env = _step("ui-lock")["env"]
    assert env["PR_BASE"] == "${{ github.event.pull_request.base.sha }}"
    assert env["MQ_BASE"] == "${{ github.event.merge_group.base_sha }}"


def test_audit_step_runs_the_delta_script_on_the_detected_base() -> None:
    step = _step("advisory-delta")
    assert step["if"] == "steps.ui-lock.outputs.changed == 'true'"
    assert step["env"]["BASE_SHA"] == "${{ steps.ui-lock.outputs.base }}"
    command = " ".join(step["run"].replace("\\\n", " ").split())
    assert "python3 -m scripts.ci.advisory_delta --ecosystem npm" in command
    assert '--base-sha "$BASE_SHA"' in command
    assert "--fail-on high" in command


def test_no_step_can_swallow_a_failure() -> None:
    """Only the first checkout attempt tolerates failure (#17831).

    Its failure is not swallowed: the immediately following retry runs
    exactly when the first attempt did not succeed, carries identical
    inputs, and is itself fail-closed, so a failed checkout still fails
    the job. Every other step (and the job) stays strict.
    """
    job = _job()
    assert "continue-on-error" not in job
    steps = job["steps"]
    tolerant = [i for i, step in enumerate(steps) if step.get("continue-on-error")]
    assert [steps[i].get("id") for i in tolerant] == ["checkout"]
    first = steps[tolerant[0]]
    assert str(first.get("uses", "")).startswith("actions/checkout@")
    assert 0 < int(first.get("timeout-minutes", 0)) < int(job["timeout-minutes"])
    retry = steps[tolerant[0] + 1]
    assert retry.get("uses") == first["uses"]
    assert retry.get("with") == first.get("with")
    assert retry.get("if") == "steps.checkout.outcome != 'success'"
    assert "continue-on-error" not in retry, "the retry must fail closed"
    assert retry.get("timeout-minutes") == first.get("timeout-minutes")


@pytest.mark.parametrize("event", ["pull_request", "merge_group"])
@pytest.mark.parametrize(
    "path,changed", [("ui/package-lock.json", "true"), ("src/a.py", "false")]
)
def test_detection_uses_the_event_base(
    repo: Path, event: str, path: str, changed: str
) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    _commit(repo, path, "changed")
    key = "pr_base" if event == "pull_request" else "mq_base"
    code, output = _detect(repo, event=event, **{key: base})
    assert code == 0
    assert output.splitlines() == [f"base={base}", f"changed={changed}"]


@pytest.mark.parametrize("base", ["", "0" * 40])
def test_detection_fails_closed_without_a_usable_base(repo: Path, base: str) -> None:
    code, output = _detect(repo, event="merge_group", mq_base=base)
    assert code != 0
    assert "changed=" not in output


def test_detection_fetches_a_base_absent_from_a_shallow_checkout(
    repo: Path, tmp_path: Path
) -> None:
    base = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "ui/package-lock.json", "changed")
    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth=1", repo.as_uri(), str(shallow))
    code, output = _detect(shallow, event="merge_group", mq_base=base)
    assert code == 0
    assert "changed=true" in output


@pytest.mark.parametrize(
    "event,tier", [("pull_request", "fast"), ("merge_group", "full")]
)
@pytest.mark.parametrize("result", ["failure", "cancelled", "skipped"])
def test_gate_rejects_anything_but_success_on_gated_events(
    tmp_path: Path, event: str, tier: str, result: str
) -> None:
    verdict = run_aggregate(tmp_path, event=event, tier=tier, overrides={JOB: result})
    assert verdict.returncode != 0
    assert f"{JOB} reported '{result}', expected 'success'" in verdict.stdout


@pytest.mark.parametrize(
    "event,tier",
    [("push", "fast"), ("schedule", "full"), ("workflow_dispatch", "full")],
)
def test_gate_expects_a_skip_on_other_events(
    tmp_path: Path, event: str, tier: str
) -> None:
    skipped = run_aggregate(
        tmp_path, event=event, tier=tier, overrides={JOB: "skipped"}
    )
    assert skipped.returncode == 0, skipped.stdout + skipped.stderr
    failed = run_aggregate(tmp_path, event=event, tier=tier, overrides={JOB: "failure"})
    assert failed.returncode != 0
