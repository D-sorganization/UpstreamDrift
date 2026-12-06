"""Bot CI Trigger loop guard must survive ``bash -e``.

``((loop_count++))`` has status 1 when the counter is still 0. The check
step runs under ``bash -e``, so the first ``bot-ci-trigger`` subject aborts
the job before it can record ``skip=false``. That failed PR #16286.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "Bot-CI-Trigger.yml"
_GIT_BASH = Path(r"C:\Program Files\Git\bin\bash.exe")


def _bash() -> str:
    """Return a real Bash, not the Windows WSL launcher."""
    if os.name == "nt" and _GIT_BASH.is_file():
        return str(_GIT_BASH)
    found = shutil.which("bash")
    if found is None or found.lower().endswith(r"system32\bash.exe"):
        pytest.skip("bash is required to reproduce the loop-guard status")
    return found


def _loop_check_script() -> str:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["check-and-trigger"]["steps"]
    step = next(item for item in steps if item.get("name") == "Check Loop Prevention")
    script = step["run"]
    if not isinstance(script, str):
        raise TypeError("Check Loop Prevention run script must be a string")
    return script


def _commit(repo: Path, subject: str, index: int) -> None:
    readme = repo / "README"
    readme.write_text(f"{index}\n{subject}\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "README"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "commit", "-m", subject],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _repo_with_subjects(tmp_path: Path, subjects: tuple[str, ...]) -> Path:
    repo = tmp_path / "repo"
    hooks = tmp_path / "hooks"
    repo.mkdir()
    hooks.mkdir()
    subprocess.run(
        ["git", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "loop-guard@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Loop Guard"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "commit.gpgsign", "false"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "config", "core.hooksPath", str(hooks)],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    for index, subject in enumerate(subjects):
        _commit(repo, subject, index)
    return repo


def _run_loop_check(repo: Path, output: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["GITHUB_OUTPUT"] = output.as_posix()
    return subprocess.run(
        [_bash(), "-e", "-c", _loop_check_script()],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_one_bot_ci_trigger_subject_does_not_abort(tmp_path: Path) -> None:
    """One trigger subject must set skip=false and exit 0."""
    repo = _repo_with_subjects(
        tmp_path,
        (
            "feat: start",
            "chore: trigger CI checks [bot-ci-trigger]",
            "fix: follow-up",
        ),
    )
    output = tmp_path / "github_output.txt"
    result = _run_loop_check(repo, output)
    assert result.returncode == 0, result.stderr
    assert output.read_text(encoding="utf-8").strip() == "skip=false"


def test_three_bot_ci_trigger_subjects_skip_without_aborting(
    tmp_path: Path,
) -> None:
    """Three trigger subjects must set skip=true and still exit 0."""
    repo = _repo_with_subjects(
        tmp_path,
        (
            "chore: trigger CI checks [bot-ci-trigger]",
            "chore: trigger CI checks [bot-ci-trigger]",
            "chore: trigger CI checks [bot-ci-trigger]",
        ),
    )
    output = tmp_path / "github_output.txt"
    result = _run_loop_check(repo, output)
    assert result.returncode == 0, result.stderr
    recorded = output.read_text(encoding="utf-8")
    assert "skip=true" in recorded
    assert "skip=false" not in recorded
