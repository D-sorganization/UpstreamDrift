"""Regression for the #16068 CI budget failures.

The required gates rejected the overlay head because ``build_overlay_feed``
exceeds the function-line budget and two production modules exceed the file
line budget. This test calls those checkers on the real files.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ci import check_architecture_budget as architecture
from scripts.ci import check_file_size_budget as file_size

_REPO_ROOT = Path(__file__).resolve().parents[3]
_OVERLAY = Path("src/tools/native_viewer_export/overlay.py")
_FILE_BUDGET_PATHS = (
    Path("src/shared/python/force_overlay/glyphs.py"),
    Path("src/tools/native_viewer_export/cli.py"),
)


@pytest.mark.unit
def test_build_overlay_feed_stays_within_function_line_budget() -> None:
    """``build_overlay_feed`` must stay inside the checked-in function budget."""
    config = architecture._load_config(
        _REPO_ROOT, Path("scripts/config/architecture_budget.json")
    )
    violations = architecture.collect_violations(
        repo_root=_REPO_ROOT,
        paths=[_REPO_ROOT / _OVERLAY],
        config=config,
        baseline=set(),
    )
    overlay_feed = [item for item in violations if "build_overlay_feed" in item]
    assert overlay_feed == [], overlay_feed


@pytest.mark.unit
def test_overlay_modules_stay_within_file_line_budget() -> None:
    """The overlay modules that CI named must stay within the file budget."""
    config = file_size._load_config(
        _REPO_ROOT, Path("scripts/config/file_size_budget.json")
    )
    budget = int(config["max_lines"])
    over = [
        f"{rel.as_posix()}: {file_size._line_count(_REPO_ROOT / rel)} lines"
        for rel in _FILE_BUDGET_PATHS
        if file_size._line_count(_REPO_ROOT / rel) > budget
    ]
    assert over == [], over
