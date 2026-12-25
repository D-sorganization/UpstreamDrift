"""MPL-11/MPL-12 (#17175): deferred-validation records stay published and unperformed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PLANNING = ROOT / "docs/development/planning"
KINDS = {17186: "physical-measurement", 17187: "human-validation"}

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


@pytest.mark.parametrize("number", sorted(KINDS))
def test_mpl_catalog_entry_is_deferred_and_matches_snapshot(number: int) -> None:
    catalog = json.loads((PLANNING / "catalog.json").read_text(encoding="utf-8"))
    entries = [e for e in catalog["entries"] if e.get("id") == f"DV-{number}"]
    assert len(entries) == 1, f"catalog.json must contain id DV-{number} once"
    entry = entries[0]
    assert entry["kind"] == KINDS[number]
    assert entry["status"] == "deferred"
    assert entry["board"] == {"decision": "pending", "evidence": None}
    assert entry["activation_issue"] is None
    assert all(p["evidence"] is None for p in entry["prerequisites"])
    assert entry["record"] == f"DV-{number}.md"
    assert entry["source_snapshot"] == f"source-{number}.json"

    snapshot_path = PLANNING / entry["source_snapshot"]
    assert snapshot_path.is_file(), f"missing GitHub snapshot: {snapshot_path}"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["number"] == number
    assert snapshot["html_url"] == entry["source_issue"]


@pytest.mark.parametrize("number", sorted(KINDS))
def test_mpl_record_status_line_says_deferred(number: int) -> None:
    record = PLANNING / f"DV-{number}.md"
    assert record.is_file(), f"missing deferred record: {record}"
    lines = record.read_text(encoding="utf-8").splitlines()
    status = [line for line in lines if "Status:" in line]
    assert len(status) == 1
    assert "Status: **deferred**. Board: **pending**." in status[0]
