"""Tests for scripts/shared_tools/check_tools_required_fixes.py (issue #18445)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.shared_tools import check_tools_required_fixes as fixes

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TOOLS_ROOT = _REPO_ROOT / "vendor" / "ud-tools"

_FIX = fixes.RequiredFix(
    commit="a" * 40, summary="demo fix", path="src/demo.py", marker="FIXED = True"
)


def _tree(root: Path, text: str) -> Path:
    (root / "src").mkdir(parents=True)
    (root / "src" / "demo.py").write_text(text, encoding="utf-8")
    return root


def test_present_marker_is_not_reported(tmp_path: Path) -> None:
    tree = _tree(tmp_path, "FIXED = True\n")

    assert fixes.missing_fixes([_FIX], tree) == []


@pytest.mark.parametrize("text", ["FIXED = False\n", ""])
def test_missing_marker_names_the_commit(tmp_path: Path, text: str) -> None:
    errors = fixes.missing_fixes([_FIX], _tree(tmp_path, text))

    assert len(errors) == 1
    assert _FIX.commit in errors[0]
    assert "demo fix" in errors[0]


def test_deleted_file_is_reported(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()

    assert _FIX.commit in fixes.missing_fixes([_FIX], tmp_path)[0]


def test_unpopulated_tools_tree_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not populated"):
        fixes.missing_fixes([_FIX], tmp_path)


def test_empty_fix_list_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        fixes.missing_fixes([], _tree(tmp_path, ""))


@pytest.mark.parametrize("field", ["commit", "summary", "path", "marker"])
def test_required_fix_rejects_blank_fields(field: str) -> None:
    values = {"commit": "a" * 40, "summary": "s", "path": "p", "marker": "m"}
    values[field] = ""

    with pytest.raises(ValueError, match=field):
        fixes.RequiredFix(**values)


def test_manifest_names_the_fc036_fix_commits() -> None:
    commits = [fix.commit for fix in fixes.load_required_fixes()]

    assert any(commit.startswith("0bb1711030") for commit in commits)
    assert any(commit.startswith("d2dbe20d2d") for commit in commits)


def test_pinned_tools_tree_contains_every_required_fix() -> None:
    if not (_TOOLS_ROOT / "src").is_dir():
        pytest.skip("vendor/ud-tools is not populated")

    assert fixes.missing_fixes(fixes.load_required_fixes(), _TOOLS_ROOT) == []
