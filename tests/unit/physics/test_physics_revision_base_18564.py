"""A revision change is checked against the base branch, not its own ledger (#18564)."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
from pathlib import Path

import pytest

from scripts.ci import check_physics_revision as revision_check

pytestmark = pytest.mark.unit


def _state(revision: int, version: str, ledger: dict[int, str]):
    return revision_check.RevisionState(
        crate_revision=revision,
        python_required=revision,
        crate_version=version,
        wheel_version=version,
        ledger=ledger,
    )


BASE = _state(3, "2.1.3", {3: "2.1.3"})


@pytest.mark.parametrize(
    ("head", "fragment"),
    [
        # Own ledger rewritten so the head looks consistent on its own.
        (_state(4, "2.1.3", {4: "2.1.3"}), "bump the crate version"),
        (_state(4, "2.1.2", {3: "2.1.3", 4: "2.1.2"}), "bump the crate version"),
        (_state(2, "2.1.3", {2: "2.1.3", 3: "2.1.3"}), "went backwards"),
        (_state(4, "2.2.0", {4: "2.2.0"}), "recorded history"),
        (_state(3, "2.2.0", {3: "2.2.0"}), "recorded history"),
    ],
)
def test_transition_rejects(head, fragment) -> None:
    problems = revision_check.find_transition_problems(BASE, head)
    assert any(fragment in problem for problem in problems), problems


@pytest.mark.parametrize(
    "head",
    [
        BASE,
        dataclasses.replace(BASE, crate_version="2.1.4", wheel_version="2.1.4"),
        _state(4, "2.2.0", {3: "2.1.3", 4: "2.2.0"}),
    ],
)
def test_transition_accepts(head) -> None:
    assert revision_check.find_transition_problems(BASE, head) == []


def _git(root: Path, *args: str) -> None:
    # Host git config and hooks are left out: they are slow and not under test.
    isolated = os.environ | {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        timeout=120,
        env=isolated,
    )


def _write_checkout(root: Path, revision: int, ledger: dict[int, str] | None) -> None:
    crate = root / revision_check.CRATE
    (crate / "src").mkdir(parents=True, exist_ok=True)
    python = root / "src/shared/python/physics"
    python.mkdir(parents=True, exist_ok=True)
    (root / "Cargo.toml").write_text('[workspace.package]\nversion = "2.1.3"\n')
    (crate / "Cargo.toml").write_text("[package]\nversion.workspace = true\n")
    (crate / "pyproject.toml").write_text('[project]\nversion = "2.1.3"\n')
    (crate / "src/lib.rs").write_text(f"const PHYSICS_REVISION: u32 = {revision};\n")
    (python / "rust_kernel.py").write_text(f"MIN_PHYSICS_REVISION = {revision}\n")
    if ledger is not None:
        (root / revision_check.LEDGER).write_text(json.dumps(ledger))


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A repository whose base commit predates the ledger, as ``main`` does.

    Committed once; each test rewrites the working files it needs.
    """
    root = tmp_path_factory.mktemp("base")
    _git(root, "init", "-q")
    _write_checkout(root, 3, None)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


def test_base_state_without_a_ledger(repo: Path) -> None:
    _write_checkout(repo, 4, {4: "2.1.3"})
    base = revision_check.read_base_state(repo, "HEAD")
    assert (base.crate_revision, base.crate_version, base.ledger) == (3, "2.1.3", {})


def test_unreadable_base_ref_fails_closed(repo: Path) -> None:
    with pytest.raises(ValueError, match="base ref"):
        revision_check.read_base_state(repo, "no-such-ref")


@pytest.mark.parametrize(("revision", "status"), [(3, 0), (4, 1)])
def test_main_compares_with_base_ref(
    repo: Path, monkeypatch, revision: int, status: int
) -> None:
    _write_checkout(repo, revision, {revision: "2.1.3"})
    monkeypatch.setattr(revision_check, "REPO_ROOT", repo)
    assert revision_check.main(["--base-ref", "HEAD"]) == status


def test_ci_passes_the_base_ref() -> None:
    root = Path(__file__).resolve().parents[3]
    workflow = (root / ".github/workflows/ci-standard.yml").read_text(encoding="utf-8")
    assert "check_physics_revision.py --base-ref FETCH_HEAD" in workflow
