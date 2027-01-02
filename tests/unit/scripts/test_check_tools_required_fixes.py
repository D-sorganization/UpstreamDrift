"""Tests for scripts/shared_tools/check_tools_required_fixes.py (issue #18445)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from scripts.shared_tools import check_tools_required_fixes as fixes

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TOOLS_ROOT = _REPO_ROOT / "vendor" / "ud-tools"

_FIX = fixes.RequiredFix(
    commit="a" * 40,
    summary="demo fix",
    path="src/demo.py",
    marker="FIXED = True",
    present_at=("b" * 40,),
)


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(  # nosec B603 - fixed git on a tmp_path fixture
        ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    return completed.stdout.strip()


def _tree(root: Path, text: str) -> tuple[Path, str]:
    """Create a git-backed fake Tools tree; return (root, HEAD commit)."""
    (root / "src").mkdir(parents=True)
    (root / "src" / "demo.py").write_text(text, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "src/demo.py")
    _git(root, "commit", "-qm", "fix")
    return root, _git(root, "rev-parse", "HEAD")


def _fix(commit: str, present_at: tuple[str, ...] | None = None) -> fixes.RequiredFix:
    return fixes.RequiredFix(
        commit=commit,
        summary="demo fix",
        path="src/demo.py",
        marker="FIXED = True",
        present_at=(commit,) if present_at is None else present_at,
    )


def test_present_marker_is_not_reported(tmp_path: Path) -> None:
    tree, head = _tree(tmp_path, "FIXED = True\n")

    assert fixes.missing_fixes([_fix(head)], tree) == []


def test_descendant_pin_of_fix_commit_is_not_reported(tmp_path: Path) -> None:
    tree, head = _tree(tmp_path, "FIXED = True\n")
    (tree / "src" / "demo.py").write_text("FIXED = True\nX = 1\n", encoding="utf-8")
    _git(tree, "add", "src/demo.py")
    _git(tree, "commit", "-qm", "pin")

    assert fixes.missing_fixes([_fix(head)], tree) == []


@pytest.mark.parametrize("text", ["FIXED = False\n", ""])
def test_missing_marker_names_the_commit(tmp_path: Path, text: str) -> None:
    tree, head = _tree(tmp_path, text)
    errors = fixes.missing_fixes([_fix(head)], tree)

    assert len(errors) == 1
    assert head in errors[0]
    assert "demo fix" in errors[0]


def test_forged_commit_claim_fails_despite_marker(tmp_path: Path) -> None:
    tree, _head = _tree(tmp_path, "FIXED = True\n")

    errors = fixes.missing_fixes([_FIX], tree)

    assert len(errors) == 1
    assert _FIX.commit in errors[0]
    assert "provenance" in errors[0]


def test_exact_pin_binding_passes_without_full_history(tmp_path: Path) -> None:
    # Shallow CI checkouts (fetch-depth 1) lack the fix object, so ancestry
    # is unverifiable; the reviewed exact-pin binding must still pass.
    tree, head = _tree(tmp_path, "FIXED = True\n")

    assert fixes.missing_fixes([_fix("a" * 40, present_at=(head,))], tree) == []


def test_unverifiable_provenance_fails_closed(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir(parents=True)
    (tmp_path / "src" / "demo.py").write_text("FIXED = True\n", encoding="utf-8")

    errors = fixes.missing_fixes([_FIX], tmp_path)

    assert len(errors) == 1
    assert "provenance" in errors[0]


def test_deleted_file_is_reported(tmp_path: Path) -> None:
    tree, head = _tree(tmp_path, "FIXED = True\n")
    (tree / "src" / "demo.py").unlink()

    assert head in fixes.missing_fixes([_fix(head)], tree)[0]


def test_unpopulated_tools_tree_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not populated"):
        fixes.missing_fixes([_FIX], tmp_path)


def test_empty_fix_list_is_rejected(tmp_path: Path) -> None:
    tree, _head = _tree(tmp_path, "")

    with pytest.raises(ValueError, match="at least one"):
        fixes.missing_fixes([], tree)


@pytest.mark.parametrize("field", ["commit", "summary", "path", "marker", "present_at"])
def test_required_fix_rejects_blank_fields(field: str) -> None:
    values: dict[str, object] = {
        "commit": "a" * 40,
        "summary": "s",
        "path": "p",
        "marker": "m",
        "present_at": ("b" * 40,),
    }
    values[field] = () if field == "present_at" else ""

    with pytest.raises(ValueError, match=field):
        fixes.RequiredFix(**values)


def test_manifest_record_missing_commit_claim_is_rejected(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "fixes": [
                    {
                        "summary": "forged",
                        "path": "src/demo.py",
                        "marker": "FIXED = True",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="commit"):
        fixes.load_required_fixes(manifest)


@pytest.mark.parametrize("commit", ["not-a-sha", "abc123", "g" * 40, ""])
def test_required_fix_rejects_non_sha_commit_claims(commit: str) -> None:
    with pytest.raises(ValueError, match="commit"):
        fixes.RequiredFix(
            commit=commit, summary="s", path="p", marker="m", present_at=("b" * 40,)
        )


def test_required_fix_rejects_non_sha_present_at_claims() -> None:
    with pytest.raises(ValueError, match="present_at"):
        fixes.RequiredFix(
            commit="a" * 40,
            summary="s",
            path="p",
            marker="m",
            present_at=("not-a-sha",),
        )


def test_manifest_names_the_fc036_fix_commits() -> None:
    commits = [fix.commit for fix in fixes.load_required_fixes()]

    assert any(commit.startswith("0bb1711030") for commit in commits)
    assert any(commit.startswith("d2dbe20d2d") for commit in commits)


def test_pinned_tools_tree_contains_every_required_fix() -> None:
    if not (_TOOLS_ROOT / "src").is_dir():
        pytest.skip("vendor/ud-tools is not populated")

    assert fixes.missing_fixes(fixes.load_required_fixes(), _TOOLS_ROOT) == []
