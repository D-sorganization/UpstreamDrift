"""Tests for scripts/shared_tools/check_seam_drift.py (UD #9406)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from scripts.shared_tools import check_seam_drift as gate

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _rulings(tmp_path: Path, rulings: dict[str, dict[str, object]]) -> None:
    _write(
        tmp_path / gate.DEFAULT_RULINGS,
        json.dumps({"schema_version": 1, "rulings": rulings}),
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    ud = tmp_path / gate.DEFAULT_UD_ROOT
    tools = tmp_path / gate.DEFAULT_TOOLS_ROOT
    _write(tools / "theme/__init__.py", "x = 1\n")
    _write(tools / "theme/colors.py", "y = 1\n")
    _write(tools / "safe_eval.py", "s = 1\n")
    _write(tools / "model_generation/core.py", "m = 1\n")
    _write(ud / "theme/__init__.py", "x = 1\n")
    _write(ud / "theme/colors.py", "y = 2\n")
    _write(ud / "theme/layout_metrics.py", "ud only\n")
    _write(ud / "safe_eval.py", "s = 1\n")
    _write(ud / "model_generation/core.py", "m = 2\n")
    return tmp_path


def _base_rulings() -> dict[str, dict[str, object]]:
    return {
        "theme": {"ruling": "split", "status": "pending-cleanup", "rationale": "r"},
        "safe_eval.py": {
            "ruling": "tools-canonical",
            "status": "pending-cleanup",
            "rationale": "r",
        },
        "model_generation": {
            "ruling": "ud-canonical",
            "status": "pending-cleanup",
            "rationale": "r",
            "tools_ledger_row": "Tools#4915:model_generation",
        },
    }


def test_pending_rulings_pass_with_notes(repo: Path) -> None:
    _rulings(repo, _base_rulings())
    violations, notes = gate.check(repo)
    assert violations == []
    assert any("safe_eval.py" in note for note in notes)


def test_strict_mode_fails_pending(repo: Path) -> None:
    _rulings(repo, _base_rulings())
    violations, _ = gate.check(repo, strict=True)
    assert {v.package for v in violations} == {"theme", "safe_eval.py"}


def test_tools_canonical_cleaned_but_file_remains_fails(repo: Path) -> None:
    rulings = _base_rulings()
    rulings["safe_eval.py"]["status"] = "cleaned"
    _rulings(repo, rulings)
    violations, _ = gate.check(repo)
    assert [v.package for v in violations] == ["safe_eval.py"]


def test_tools_canonical_cleaned_shim_is_allowed(repo: Path) -> None:
    rulings = _base_rulings()
    rulings["safe_eval.py"]["status"] = "cleaned"
    _rulings(repo, rulings)
    _write(
        repo / gate.DEFAULT_UD_ROOT / "safe_eval.py",
        f"# {gate.SEAM_SHIM_MARKER}\nfrom shared.python.safe_eval import *\n",
    )
    violations, _ = gate.check(repo)
    assert violations == []


def test_split_cleaned_with_overlap_fails_and_ud_only_is_fine(repo: Path) -> None:
    rulings = _base_rulings()
    rulings["theme"]["status"] = "cleaned"
    _rulings(repo, rulings)
    violations, _ = gate.check(repo)
    assert [v.package for v in violations] == ["theme"]
    (repo / gate.DEFAULT_UD_ROOT / "theme/colors.py").unlink()
    _write(
        repo / gate.DEFAULT_UD_ROOT / "theme/__init__.py",
        f"# {gate.SEAM_SHIM_MARKER}\n",
    )
    violations, _ = gate.check(repo)
    assert violations == []


def test_ud_canonical_needs_ledger_row(repo: Path) -> None:
    rulings = _base_rulings()
    rulings["model_generation"]["tools_ledger_row"] = ""
    _rulings(repo, rulings)
    violations, _ = gate.check(repo)
    assert [v.package for v in violations] == ["model_generation"]
    assert "Tools #4915" in violations[0].message


def test_vendor_entry_without_ruling_fails(repo: Path) -> None:
    _write(repo / gate.DEFAULT_TOOLS_ROOT / "brand_new_pkg/__init__.py", "n = 1\n")
    _rulings(repo, _base_rulings())
    violations, _ = gate.check(repo)
    assert [v.package for v in violations] == ["brand_new_pkg"]


def test_deferred_requires_reason(repo: Path) -> None:
    rulings = _base_rulings()
    rulings["theme"] = {
        "ruling": "deferred",
        "status": "pending-cleanup",
        "rationale": "r",
    }
    _rulings(repo, rulings)
    violations, _ = gate.check(repo)
    assert [v.package for v in violations] == ["theme"]


def test_invalid_ruling_value_is_rejected(repo: Path) -> None:
    rulings = _base_rulings()
    rulings["theme"]["ruling"] = "whatever"
    _rulings(repo, rulings)
    with pytest.raises(ValueError, match="invalid 'ruling'"):
        gate.check(repo)


def test_cli_exit_codes(repo: Path) -> None:
    _rulings(repo, _base_rulings())
    assert gate.main(["--repo-root", str(repo), "--quiet"]) == 0
    assert gate.main(["--repo-root", str(repo), "--strict"]) == 1
    (repo / gate.DEFAULT_TOOLS_ROOT).rename(repo / "gone")
    assert gate.main(["--repo-root", str(repo)]) == 2


def test_committed_rulings_pass_on_this_checkout() -> None:
    """Fail closed unless opted out via SEAM_TESTS_ALLOW_SKIP=1."""
    from tests.helpers.seam_guards import require_vendor_path

    repo_root = Path(__file__).resolve().parents[3]
    vendor_root = repo_root / gate.DEFAULT_TOOLS_ROOT
    require_vendor_path(vendor_root)

    violations, _ = gate.check(repo_root)
    assert violations == [], "\n".join(str(v) for v in violations)


def _git(repo: Path, *args: str) -> None:
    import shutil
    import subprocess  # nosec B404 - fixed git invocations, no shell

    git = shutil.which("git")
    if git is None:
        pytest.skip("git not available")
    subprocess.run(  # noqa: S603  # nosec B603 - fixed git args
        [git, "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


@pytest.fixture
def git_seam_repo(repo: Path) -> Path:
    """A synthetic git repo with committed rulings and base divergence inventory."""
    from scripts.shared_tools import divergence_inventory as inv

    _rulings(repo, _base_rulings())
    assert inv.main(["--repo-root", str(repo), "--write", "--no-authorship"]) == 0
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def test_base_ref_blocks_unnecessary_base_inventory_edit(
    git_seam_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Feature PR editing base JSONL alongside src/shared/python must fail --base-ref."""
    from scripts.shared_tools import divergence_inventory as inv

    _git(git_seam_repo, "checkout", "-q", "-b", "feat-bad", "main")
    _write(git_seam_repo / gate.DEFAULT_UD_ROOT / "theme/extra.py", "e = 1\n")
    assert inv.main(["--repo-root", str(git_seam_repo), "--write"]) == 0
    _git(git_seam_repo, "add", "-A")
    _git(git_seam_repo, "commit", "-q", "-m", "feat with base edit")
    capsys.readouterr()

    rc = gate.main(["--repo-root", str(git_seam_repo), "--base-ref", "main", "--quiet"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "divergence_inventory" in out
    assert "--shard" in out


def test_base_ref_allows_shard_only_feature_pr(git_seam_repo: Path) -> None:
    """Feature PR sharding into divergence_inventory.d/ must pass --base-ref."""
    from scripts.shared_tools import divergence_inventory as inv

    _git(git_seam_repo, "checkout", "-q", "-b", "feat-shard", "main")
    _write(git_seam_repo / gate.DEFAULT_UD_ROOT / "theme/extra.py", "e = 1\n")
    assert inv.main(["--repo-root", str(git_seam_repo), "--shard"]) == 0
    _git(git_seam_repo, "add", "-A")
    _git(git_seam_repo, "commit", "-q", "-m", "feat with shard")

    assert (
        gate.main(["--repo-root", str(git_seam_repo), "--base-ref", "main", "--quiet"])
        == 0
    )


def test_base_ref_allows_compaction_and_pin_bump(git_seam_repo: Path) -> None:
    """Dedicated compaction PRs and vendor/ud-tools pin bumps may edit base JSONL."""
    from scripts.shared_tools import divergence_inventory as inv

    # 1. Dedicated compaction PR (only base JSONL + fragment + changes fragment).
    _git(git_seam_repo, "checkout", "-q", "-b", "compaction", "main")
    _write(
        git_seam_repo / inv.DEFAULT_JSON,
        (git_seam_repo / inv.DEFAULT_JSON).read_text(encoding="utf-8") + "\n",
    )
    _write(git_seam_repo / "changes/16065-compact.md", "compact\n")
    _git(git_seam_repo, "add", "-A")
    _git(git_seam_repo, "commit", "-q", "-m", "compact inventory")
    assert (
        gate.main(["--repo-root", str(git_seam_repo), "--base-ref", "main", "--quiet"])
        == 0
    )

    # 2. Vendor pin bump PR touching vendor/ud-tools + base JSONL.
    _git(git_seam_repo, "checkout", "-q", "-b", "pin-bump", "main")
    _write(git_seam_repo / gate.DEFAULT_TOOLS_ROOT / "theme/colors.py", "y = 99\n")
    assert inv.main(["--repo-root", str(git_seam_repo), "--write"]) == 0
    _git(git_seam_repo, "add", "-A")
    _git(git_seam_repo, "commit", "-q", "-m", "bump tools pin")
    assert (
        gate.main(["--repo-root", str(git_seam_repo), "--base-ref", "main", "--quiet"])
        == 0
    )


def test_base_ref_ignores_main_compaction_after_fork(git_seam_repo: Path) -> None:
    """Compaction on main after fork must not falsely fail a sharded feature PR."""
    from scripts.shared_tools import divergence_inventory as inv

    _git(git_seam_repo, "checkout", "-q", "-b", "feat-shard", "main")
    _write(git_seam_repo / gate.DEFAULT_UD_ROOT / "theme/extra.py", "e = 1\n")
    assert inv.main(["--repo-root", str(git_seam_repo), "--shard"]) == 0
    _git(git_seam_repo, "add", "-A")
    _git(git_seam_repo, "commit", "-q", "-m", "feat with shard")

    _git(git_seam_repo, "checkout", "-q", "main")
    _write(
        git_seam_repo / inv.DEFAULT_JSON,
        (git_seam_repo / inv.DEFAULT_JSON).read_text(encoding="utf-8") + "\n",
    )
    _git(git_seam_repo, "add", "-A")
    _git(git_seam_repo, "commit", "-q", "-m", "main compaction after fork")

    _git(git_seam_repo, "checkout", "-q", "feat-shard")
    assert (
        gate.main(["--repo-root", str(git_seam_repo), "--base-ref", "main", "--quiet"])
        == 0
    )


def test_base_ref_does_not_bypass_on_main_vendor_bump_after_fork(
    git_seam_repo: Path,
) -> None:
    """Vendor pin bump on main after fork must not let a feature PR edit base JSONL."""
    from scripts.shared_tools import divergence_inventory as inv

    _git(git_seam_repo, "checkout", "-q", "-b", "feat-bad", "main")
    _write(git_seam_repo / gate.DEFAULT_UD_ROOT / "theme/extra.py", "e = 1\n")
    assert inv.main(["--repo-root", str(git_seam_repo), "--write"]) == 0
    _git(git_seam_repo, "add", "-A")
    _git(git_seam_repo, "commit", "-q", "-m", "illegal base edit")

    _git(git_seam_repo, "checkout", "-q", "main")
    _write(git_seam_repo / gate.DEFAULT_TOOLS_ROOT / "theme/colors.py", "y = 99\n")
    _git(git_seam_repo, "add", "-A")
    _git(git_seam_repo, "commit", "-q", "-m", "vendor bump on main")

    _git(git_seam_repo, "checkout", "-q", "feat-bad")
    assert (
        gate.main(["--repo-root", str(git_seam_repo), "--base-ref", "main", "--quiet"])
        == 1
    )


@pytest.mark.parametrize("bad_ref", ["", "   ", "--stat", "--evil"])
def test_base_ref_rejects_empty_and_leading_dash_refs(
    git_seam_repo: Path, bad_ref: str
) -> None:
    """Blank or option-like base_ref values must be rejected without invoking git."""
    with pytest.raises(ValueError, match="base_ref"):
        gate._changed_files_since(git_seam_repo, bad_ref)
    assert (
        gate.main(
            ["--repo-root", str(git_seam_repo), f"--base-ref={bad_ref}", "--quiet"]
        )
        == 1
    )
