"""Issue #12770 cross-model comparison acceptance is owner-gated.

The SPN-14b software pathway (comparison rules, deterministic table,
Senteler regime classifier, same-swing runner) has merged, but the
acceptance lines that remain need the licensed Senteler 2016 models
(#12755), a qualified Bruno pass receipt (#12769) and Senteler validity
limits extracted with page citations (#12737). None can be produced by a
CI lane. Per the planning-folder governance the obligation is recorded
as a deferred-validation entry (DV-12770) instead of being silently
dropped or faked with invented receipts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest

ROOT = Path(__file__).resolve().parents[3]
PLANNING = ROOT / "docs" / "development" / "planning"

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _entry() -> dict[str, object]:
    catalog = json.loads((PLANNING / "catalog.json").read_text(encoding="utf-8"))
    matches = [e for e in catalog["entries"] if e["id"] == "DV-12770"]
    assert len(matches) == 1, "catalog needs exactly one DV-12770 entry"
    return matches[0]


def test_dv_12770_catalog_entry_defers_owner_gated_acceptance() -> None:
    entry = _entry()
    assert entry["status"] == "deferred"
    assert entry["disposition"] == "split"
    assert str(entry["source_issue"]).endswith("/issues/12770")
    prerequisites = cast(list[dict[str, object]], entry["prerequisites"])
    assert prerequisites, "deferral must name what is unavailable"
    assert all(p["evidence"] is None for p in prerequisites)
    assert entry["acceptance"], "original acceptance criteria must survive"
    board = cast(dict[str, object], entry["board"])
    assert board["decision"] == "pending"


def test_dv_12770_record_and_snapshot_exist() -> None:
    entry = _entry()
    record = PLANNING / str(entry["record"])
    assert record.is_file()
    text = record.read_text(encoding="utf-8")
    for needle in ("#12755", "#12769", "#12737", "unqualified"):
        assert needle in text
    snapshot = json.loads(
        (PLANNING / str(entry["source_snapshot"])).read_text(encoding="utf-8")
    )
    assert snapshot["number"] == 12770
