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


def _fake_gh(tmp_path: Path, headlines: tuple[str, ...]) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    lines = "\n".join(f"printf '%s\\n' {headline!r}" for headline in headlines)
    script = bin_dir / "gh"
    script.write_text(f"#!/bin/bash\n{lines}\n", encoding="utf-8", newline="\n")
    subprocess.run(
        [_bash(), "-lc", f"chmod +x {script.as_posix()}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return bin_dir


def _run_loop_check(
    tmp_path: Path,
    headlines: tuple[str, ...],
) -> subprocess.CompletedProcess[str]:
    output = tmp_path / "github_output.txt"
    env = os.environ.copy()
    env["GITHUB_OUTPUT"] = output.as_posix()
    env["PR_NUMBER"] = "16286"
    env["GH_TOKEN"] = "test-token"
    env["PATH"] = f"{_fake_gh(tmp_path, headlines).as_posix()}{os.pathsep}{env['PATH']}"
    result = subprocess.run(
        [_bash(), "-e", "-c", _loop_check_script()],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    result.output_text = output.read_text(encoding="utf-8") if output.exists() else ""
    return result


def test_loop_increment_is_not_a_failing_arithmetic_command() -> None:
    """The counter assignment must stay status 0 under bash -e."""
    script = _loop_check_script()
    assert "((loop_count++))" not in script
    assert "loop_count=$((loop_count + 1))" in script


def test_one_bot_ci_trigger_subject_does_not_abort(tmp_path: Path) -> None:
    """One trigger subject must set skip=false and exit 0."""
    result = _run_loop_check(
        tmp_path,
        (
            "feat: start",
            "chore: trigger CI checks [bot-ci-trigger]",
            "fix: follow-up",
        ),
    )
    assert result.returncode == 0, result.stderr
    assert result.output_text.strip() == "skip=false"


def test_three_bot_ci_trigger_subjects_skip_without_aborting(
    tmp_path: Path,
) -> None:
    """Three trigger subjects must set skip=true and still exit 0."""
    result = _run_loop_check(
        tmp_path,
        (
            "chore: trigger CI checks [bot-ci-trigger]",
            "chore: trigger CI checks [bot-ci-trigger]",
            "chore: trigger CI checks [bot-ci-trigger]",
        ),
    )
    assert result.returncode == 0, result.stderr
    recorded = result.output_text
    assert "skip=true" in recorded
    assert "skip=false" not in recorded
