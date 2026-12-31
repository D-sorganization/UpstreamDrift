"""Protected CI contracts for proximal-distal publication qualification."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/ci-standard.yml"
pytestmark = pytest.mark.unit


def _workflow() -> tuple[str, dict[str, Any]]:
    text = WORKFLOW.read_text(encoding="utf-8")
    return text, yaml.safe_load(text)


def _detect_script(workflow: dict[str, Any]) -> str:
    """Return the changed-paths detector by id, whatever steps precede it."""
    steps = workflow["jobs"]["changed-paths"]["steps"]
    return next(step for step in steps if step.get("id") == "detect")["run"]


def test_publication_paths_drive_a_dedicated_protected_job() -> None:
    text, workflow = _workflow()
    jobs = workflow["jobs"]
    changed = jobs["changed-paths"]
    publication = jobs["publication-quality"]

    assert (
        changed["outputs"]["publication"] == "${{ steps.detect.outputs.publication }}"
    )
    detect = _detect_script(workflow)
    for path in (
        ".github/workflows/ci-standard.yml",
        "docs/research/proximal_distal_energy_transfer/*",
        "scripts/research/proximal_distal_energy/*",
        "tests/research/test_publication_quality.py",
        "pyproject.toml",
    ):
        assert path in detect
    assert '"$GITHUB_OUTPUT"' in detect
    assert publication["needs"] == ["pick-runner", "changed-paths"]
    assert publication["if"] == "needs.changed-paths.outputs.publication == 'true'"
    assert "numpy>=1.26.0" in text
    assert "pymupdf>=1.26.0" in text
    assert "pikepdf>=10.0.0" in text


@pytest.mark.parametrize(
    ("event_name", "changed_path", "expected_publication", "uses_git"),
    [
        (
            "pull_request",
            "tests/research/test_publication_quality.py",
            "true",
            True,
        ),
        ("pull_request", "README.md", "false", True),
        ("merge_group", "README.md", "true", False),
        ("push", "README.md", "true", False),
    ],
)
def test_publication_detector_runtime_outputs(
    tmp_path: Path,
    event_name: str,
    changed_path: str,
    expected_publication: str,
    uses_git: bool,
) -> None:
    _, workflow = _workflow()
    detect = _detect_script(workflow)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    git_call_marker = tmp_path / "git-called"
    fake_git = fake_bin / "git"
    fake_git.write_text(
        "#!/bin/sh\n"
        'printf "called\\n" >> "$GIT_CALL_MARKER"\n'
        'printf "%s\\n" "$FAKE_CHANGED_PATHS"\n',
        encoding="utf-8",
    )
    fake_git.chmod(0o755)

    output_path = tmp_path / "github-output"
    summary_path = tmp_path / "step-summary"
    result = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", detect],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "EVENT_NAME": event_name,
            "BASE_REF": "main",
            "FAKE_CHANGED_PATHS": changed_path,
            "GIT_CALL_MARKER": str(git_call_marker),
            "GITHUB_OUTPUT": str(output_path),
            "GITHUB_STEP_SUMMARY": str(summary_path),
        },
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    outputs = dict(
        line.split("=", maxsplit=1)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    )
    assert outputs["publication"] == expected_publication
    if event_name != "pull_request":
        assert outputs == {"code": "true", "docs": "true", "publication": "true"}
    assert git_call_marker.exists() is uses_git, (
        "only pull_request detection should invoke git diff"
    )
    if event_name == "pull_request":
        summary = summary_path.read_text(encoding="utf-8")
        assert f"publication authority changes: `{expected_publication}`" in summary
    else:
        assert not summary_path.exists(), "full-suite events exit before summary output"


def test_publication_job_runs_the_complete_revision_bound_validator() -> None:
    _, workflow = _workflow()
    steps = workflow["jobs"]["publication-quality"]["steps"]
    command = next(
        step["run"]
        for step in steps
        if step.get("name") == "Validate release authority and every PDF page"
    )

    assert "qualify_open_release validate" in command
    assert '--source-revision "$(git rev-parse HEAD)"' in command
    assert "--publication-profile computational" in command


def test_required_quality_gate_fails_closed_on_publication_result() -> None:
    _, workflow = _workflow()
    gate = workflow["jobs"]["quality-gate"]
    aggregate = next(
        step
        for step in gate["steps"]
        if step.get("name") == "Aggregate quality gate results"
    )
    script = aggregate["run"]

    assert "publication-quality" in gate["needs"]
    assert aggregate["env"]["PUBLICATION_QUALITY"] == (
        "${{ needs.publication-quality.result }}"
    )
    assert script.count("failed=0") == 1
    assert script.index("failed=0") < script.index("publication_expected")
    assert 'publication_expected="success"' in script
    assert 'publication_expected="skipped"' in script
    assert 'PUBLICATION_QUALITY" != "$publication_expected' in script
    assert "Docs-only publication change: publication-quality succeeded" in script
    assert script.index("publication-quality reported") < script.index(
        'if [ "$failed" -ne 0 ]'
    )
