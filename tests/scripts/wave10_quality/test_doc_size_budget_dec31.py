"""The doc-size budget carries no 2026-12-31 waivers and no stale exceptions (#16138)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "scripts" / "config" / "doc_size_budget.json"


def _config() -> dict[str, object]:
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "doc_size_budget.json must hold a JSON object"
    return data


def _exceptions() -> list[dict[str, str]]:
    entries = _config().get("exceptions", [])
    assert isinstance(entries, list), "exceptions must be a list"
    return entries


def test_no_doc_size_exception_expires_on_2026_12_31() -> None:
    """The 2026-12-31 cohort is cleared, not renewed."""
    expiring = [e["path"] for e in _exceptions() if e.get("expires_on") == "2026-12-31"]
    assert expiring == []


_CLEARED = ("AGENTS.md", "CLAUDE.md")


@pytest.mark.parametrize("rel_path", _CLEARED)
def test_cleared_root_docs_fit_the_byte_budget_unwaived(rel_path: str) -> None:
    """The root agent docs fit the budget, so the checker enforces it with no waiver."""
    max_bytes = _config()["max_bytes"]
    assert isinstance(max_bytes, int) and max_bytes > 0
    assert rel_path not in {e["path"] for e in _exceptions()}
    size = (ROOT / rel_path).stat().st_size
    assert size <= max_bytes, f"{rel_path}: {size} > {max_bytes} bytes"
