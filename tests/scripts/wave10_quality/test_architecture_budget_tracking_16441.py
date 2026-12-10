"""Tracking contract for the 2027-01-31 architecture-budget waiver cohort (#16441).

Every waiver in ``scripts/config/architecture_budget.json`` must name a
structured tracking issue, and each row of the 2027-01-31 cohort must stay
registered in the frozen removal ledger. The checker treats ``expires_on`` as
a hard stop, so a row can only stay active through its expiry day: renewing it
is a deliberate config diff, never a silent extension.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import check_architecture_budget as mod
from tests.scripts.wave10_quality import _budget_ledger as ledger

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_PATH = _REPO_ROOT / "scripts" / "config" / "architecture_budget.json"

_COHORT_EXPIRES_ON = "2027-01-31"
_EXPIRY_DAY = date(2027, 1, 31)
_DAY_AFTER = date(2027, 2, 1)


def _load_config() -> dict[str, Any]:
    if not _CONFIG_PATH.is_file():
        raise FileNotFoundError(f"architecture budget config missing: {_CONFIG_PATH}")
    config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or "exceptions" not in config:
        raise ValueError(f"malformed architecture budget config: {_CONFIG_PATH}")
    return config


def _exceptions(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [entry for entry in config["exceptions"] if isinstance(entry, dict)]


def _cohort(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        entry
        for entry in _exceptions(config)
        if entry.get("expires_on") == _COHORT_EXPIRES_ON
    ]


def test_every_exception_names_a_structured_tracking_issue() -> None:
    """A waiver without an ``issue`` field cannot be tracked or renewed deliberately."""
    untracked = [
        (entry.get("path"), entry.get("symbol"), entry.get("expires_on"))
        for entry in _exceptions(_load_config())
        if not isinstance(entry.get("issue"), int) or entry["issue"] <= 0
    ]
    assert untracked == []


def test_jan_cohort_rows_are_registered_in_the_removal_ledger() -> None:
    """Every 2027-01-31 waiver is part of the frozen, reviewed baseline inventory."""
    baseline, _wave0 = ledger.load_baseline()
    keys = {mod._exception_key(entry) for entry in _cohort(_load_config())}
    assert keys, "the 2027-01-31 cohort must not be empty while #16441 is open"
    assert keys <= baseline, (
        f"waivers absent from the ledger baseline: {keys - baseline}"
    )


def test_jan_cohort_rows_stay_active_through_the_expiry_day() -> None:
    """``expires_on`` is inclusive: rows are active on 2027-01-31, gone on 2027-02-01."""
    for entry in _cohort(_load_config()):
        key = mod._exception_key(entry)
        assert mod._exception_is_active(entry, reference_date=_EXPIRY_DAY), key
        assert not mod._exception_is_active(entry, reference_date=_DAY_AFTER), key


def test_jan_cohort_metadata_is_valid_on_the_expiry_day() -> None:
    """No cohort row is already invalid when it reaches its last tracked day."""
    config = _load_config()
    expected = {mod._exception_key(entry) for entry in _cohort(config)}

    active, invalid = mod._collect_active_exceptions(config, reference_date=_EXPIRY_DAY)

    assert expected <= active
    assert invalid == []
