"""The manifest-driven showcase runner fails closed (#18279)."""

from __future__ import annotations

import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from typing import Any

import pytest

from scripts.showcase_render import manifest, runner

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "showcase_job"


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(
        ["git", "-C", str(repo), *identity, *args], check=True, capture_output=True
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A clean clone holding the synthetic job, with its commit pushed."""
    remote, clone = tmp_path / "remote.git", tmp_path / "clone"
    _git(tmp_path, "init", "--bare", str(remote))
    _git(tmp_path, "clone", str(remote), str(clone))
    shutil.copytree(FIXTURE, clone / "job")
    _git(clone, "add", "-A")
    _git(clone, "commit", "--no-gpg-sign", "-m", "job")
    _git(clone, "push", "origin", "HEAD:main")
    return clone


def _run(repo: Path, out: Path, **kwargs: Any) -> Path:
    return runner.run(repo / "job" / "job.yaml", out, repo=repo, **kwargs)


def test_fixture_script_imports_without_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The unit gate collects changed files under tests/, this script included."""
    monkeypatch.setattr(sys, "argv", ["pytest"])
    runpy.run_path(str(FIXTURE / "draw.py"))


def test_full_run_writes_outputs_and_lock(repo: Path, tmp_path: Path) -> None:
    lock = json.loads(_run(repo, tmp_path / "out").read_text(encoding="utf-8"))
    assert len(lock["commit"]) == 40
    assert lock["profile"] == "full"
    assert set(lock["inputs"]) == {"colour"}
    assert set(lock["outputs"]) == {"frames/00000.png"}


def test_lightweight_is_opt_in_and_named(repo: Path, tmp_path: Path) -> None:
    lock = json.loads(
        _run(repo, tmp_path / "out", profile="lightweight").read_text("utf-8")
    )
    assert set(lock["outputs"]) == {"frames/00000_LIGHTWEIGHT_PREVIEW.png"}


@pytest.mark.parametrize("change", ["dirty", "untracked", "unpushed"])
def test_refuses_code_that_is_not_in_git(
    repo: Path, tmp_path: Path, change: str
) -> None:
    if change == "untracked":
        (repo / "extra.py").write_text("x = 1\n", encoding="utf-8")
    else:
        (repo / "job" / "colour.txt").write_text("1 2 3\n", encoding="utf-8")
        if change == "unpushed":
            _git(repo, "commit", "--no-gpg-sign", "-am", "local only")
    with pytest.raises(runner.RefusedError, match=change):
        _run(repo, tmp_path / "out")


def test_output_folder_must_be_outside_the_repo(repo: Path) -> None:
    with pytest.raises(runner.RefusedError, match="outside"):
        _run(repo, repo / "out")


def test_changed_input_is_refused(repo: Path, tmp_path: Path) -> None:
    job = repo / "job" / "job.yaml"
    text = job.read_text("utf-8").replace("sha256: ", "sha256: 0000")
    job.write_text(text, encoding="utf-8")
    _git(repo, "commit", "--no-gpg-sign", "-am", "wrong hash")
    _git(repo, "push", "origin", "HEAD:main")
    with pytest.raises(ValueError, match="sha256"):
        _run(repo, tmp_path / "out")


def _manifest(stage: str) -> str:
    return f"version: 1\nname: t\nstages:\n  - name: s\n    {stage}\n"


def test_full_never_falls_back_and_lightweight_needs_its_command(
    tmp_path: Path,
) -> None:
    path = tmp_path / "job.yaml"
    path.write_text(_manifest("full: [a]\n    outputs: [a.png]"), "utf-8")
    with pytest.raises(ValueError, match="no lightweight command"):
        manifest.load(path).commands("lightweight")
    path.write_text(_manifest("lightweight: [a]\n    outputs: [a.png]"), "utf-8")
    with pytest.raises(ValueError, match="full"):
        manifest.load(path)


@pytest.mark.parametrize(
    "stage",
    [
        "full: [a]\n    outputs: []",
        "full: [a]\n    outputs: [../a.png]",
        "full: [a]\n    outputs: ['..\\evil.png']",
        "full: a\n    outputs: [a.png]",
    ],
)
def test_bad_stage_is_rejected(tmp_path: Path, stage: str) -> None:
    path = tmp_path / "job.yaml"
    path.write_text(_manifest(stage), "utf-8")
    with pytest.raises(ValueError):
        manifest.load(path)


@pytest.mark.parametrize("version", ["true", "1.0", "2", "'1'"])
def test_version_must_be_the_integer_one(tmp_path: Path, version: str) -> None:
    path = tmp_path / "job.yaml"
    text = _manifest("full: [a]\n    outputs: [a.png]")
    path.write_text(text.replace("version: 1", f"version: {version}"), "utf-8")
    with pytest.raises(ValueError, match="version"):
        manifest.load(path)


def test_failed_or_silent_stage_fails_the_run(repo: Path, tmp_path: Path) -> None:
    def silent(command: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(command, 0)

    with pytest.raises(RuntimeError, match="not written"):
        _run(repo, tmp_path / "out", execute=silent)


def test_unknown_stage_is_rejected(repo: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no stage"):
        _run(repo, tmp_path / "out", stage="nope")
