"""Regression tests for time-boxed architecture-budget exception renewals."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import check_architecture_budget as mod
from tests.scripts.wave10_quality import _budget_ledger as ledger

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIG_PATH = _REPO_ROOT / "scripts" / "config" / "architecture_budget.json"

_RENEWAL_EXPIRES_ON = "2027-01-31"
_TRACKING_ISSUE = 13853
_RENEWAL_REASON = (
    "Issue #13853: script source is hash-pinned by native requalification evidence; "
    "refactor lands with the next native requalification run "
    "(renewed once, 2026-10-26, owner-approved)."
)

_HASH_FROZEN_ROWS: tuple[tuple[str, str, str], ...] = (
    (
        "scripts/research/proximal_distal_energy/"
        "make_articulated_native_constraint_discrepancy_figure.py",
        "make_figure",
        "function-lines",
    ),
    (
        "scripts/research/proximal_distal_energy/articulated_drift_contact_attribution.py",
        "_evaluate_controls",
        "parameters",
    ),
)

# Frozen ledger baseline: the exception inventory on main @ e85c7f7b843.
# These four values pin architecture_budget_ledger/baseline.tsv and are NOT
# edited by a waiver PR. A PR that clears waivers adds one new file under
# architecture_budget_ledger/removals/ instead, so concurrent waiver PRs touch
# no shared line. Changing a value below means the baseline was re-cut, which
# is the only way to admit a new waiver key and needs owner sign-off.
_BASELINE_KEY_COUNT = 53
_BASELINE_KEYS_SHA256 = (
    "aea9570c2fbea6caceacfa07865ec128616e76a2bd70637983c5b33640c95f59"
)
_BASELINE_WAVE0_COUNT = 40
_BASELINE_WAVE0_SHA256 = (
    "ca92e9a85461c9ec463bf59d87604194f19ea177605fde1cf49003c03fd05c25"
)


def _load_config() -> dict[str, Any]:
    if not _CONFIG_PATH.is_file():
        raise FileNotFoundError(f"architecture budget config missing: {_CONFIG_PATH}")
    config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or "exceptions" not in config:
        raise ValueError(f"malformed architecture budget config: {_CONFIG_PATH}")
    return config


def _exception_keys(config: dict[str, Any]) -> tuple[tuple[str, str, str], ...]:
    return tuple(sorted(mod._exception_key(entry) for entry in config["exceptions"]))


def _pinned_baseline() -> tuple[frozenset[ledger.Key], frozenset[ledger.Key]]:
    """Load the baseline and prove it is the frozen, reviewed snapshot."""
    baseline, wave0 = ledger.load_baseline()
    assert len(baseline) == _BASELINE_KEY_COUNT
    assert ledger.keys_digest(baseline) == _BASELINE_KEYS_SHA256
    assert len(wave0) == _BASELINE_WAVE0_COUNT
    assert ledger.keys_digest(wave0) == _BASELINE_WAVE0_SHA256
    return baseline, wave0


def _find_exception_row(
    config: dict[str, Any],
    path: str,
    symbol: str,
    rule: str,
) -> dict[str, Any]:
    matches = [
        entry
        for entry in config["exceptions"]
        if mod._exception_key(entry) == (path, symbol, rule)
    ]
    if len(matches) != 1:
        raise AssertionError(
            f"expected exactly one exception row for {(path, symbol, rule)}, "
            f"found {len(matches)}"
        )
    return matches[0]


@pytest.mark.unit
def test_hash_frozen_research_exceptions_renewed_to_tracking_issue() -> None:
    """Hash-frozen research rows are renewed under the open native-run tracker."""
    config = _load_config()

    for path, symbol, rule in _HASH_FROZEN_ROWS:
        row = _find_exception_row(config, path, symbol, rule)
        assert row["expires_on"] == _RENEWAL_EXPIRES_ON
        assert row["issue"] == _TRACKING_ISSUE
        assert "#13853" in str(row["reason"])
        assert str(row["reason"]) == _RENEWAL_REASON
        assert date.fromisoformat(str(row["expires_on"])) <= date.fromisoformat(
            _RENEWAL_EXPIRES_ON
        )


@pytest.mark.unit
def test_exception_inventory_equals_baseline_minus_recorded_removals() -> None:
    """The live key set is exactly the frozen baseline minus the removal fragments."""
    baseline, _ = _pinned_baseline()
    live = _exception_keys(_load_config())
    assert len(live) == len(set(live)), "duplicate exception rows"

    expected = ledger.expected_live_keys(baseline, ledger.load_removals())
    added = sorted(set(live) - expected)
    assert added == [], f"waiver keys absent from the ledger baseline: {added}"
    unrecorded = expected - set(live)
    assert unrecorded == set(), (
        "rows left the config without a removal fragment; add "
        "architecture_budget_ledger/removals/<issue>-<slug>.json:\n"
        f"{ledger.fragment_template(unrecorded)}"
    )


@pytest.mark.unit
def test_no_architecture_budget_exception_expires_before_2026_11_01_for_renewed_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Renewed rows stay active when evaluated on the 2026-10-31 -> 2026-11-01 boundary."""
    config = _load_config()
    evaluation_day = date(2026, 11, 1)

    def _active_at_boundary(exc: dict[str, Any]) -> bool:
        expires_on = exc.get("expires_on")
        if not expires_on:
            return True
        return evaluation_day <= date.fromisoformat(str(expires_on))

    monkeypatch.setattr(mod, "_exception_is_active", _active_at_boundary)

    active, invalid = mod._collect_active_exceptions(config)

    for path, symbol, rule in _HASH_FROZEN_ROWS:
        key = (path, symbol, rule)
        assert key in active, f"{key} must be active on {evaluation_day}"
        expired = [msg for msg in invalid if path in msg and symbol in msg]
        assert expired == [], f"unexpected invalid messages for {key}: {expired}"


_WAVE0_TRACKING_ISSUE = 15029
_WAVE0_RENEWAL_EXPIRES_ON = "2027-01-31"
# Rows deleted in #15031 because symbols were within budget on 2026-11-11.
_WAVE0_REMOVED_KEYS: tuple[tuple[str, str, str], ...] = (
    (
        "docs/development/full_body_models/build_anthropometric_spec.py",
        "main",
        "function-lines",
    ),
    (
        "docs/development/full_body_models/evidence/ground_support/"
        "downswing_experiment.py",
        "main",
        "function-lines",
    ),
    (
        "docs/development/full_body_models/evidence/ground_support/"
        "mjx_trajectory_optimisation.py",
        "build",
        "function-lines",
    ),
    (
        "docs/development/full_body_models/evidence/ground_support/"
        "run_ground_support.py",
        "main",
        "function-lines",
    ),
    (
        "src/shared/python/motion_matching/contact_force_allocator.py",
        "ContactForceAllocator.allocate",
        "function-lines",
    ),
    (
        "src/shared/python/motion_matching/force_nullspace/redistribution.py",
        "redistribute_forces",
        "function-lines",
    ),
    (
        "src/shared/python/motion_matching/force_nullspace/redistribution.py",
        "redistribute_trajectory",
        "function-lines",
    ),
)


@pytest.mark.unit
def test_wave0_architecture_budget_cohort_metadata() -> None:
    """Wave-0 (#15028) renewals carry measured sizes and stay active on 2026-12-01."""
    config = _load_config()
    keys = _exception_keys(config)

    for removed in _WAVE0_REMOVED_KEYS:
        assert removed not in keys, f"stale exception row must stay removed: {removed}"

    wave0 = [
        entry
        for entry in config["exceptions"]
        if "Part of #15028" in str(entry.get("reason", ""))
        and entry.get("issue") == _WAVE0_TRACKING_ISSUE
    ]
    _, wave0_baseline = _pinned_baseline()
    expected_wave0 = wave0_baseline - set(ledger.load_removals())
    assert {mod._exception_key(entry) for entry in wave0} == expected_wave0

    evaluation_day = date(2026, 12, 1)
    for entry in wave0:
        assert entry["expires_on"] == _WAVE0_RENEWAL_EXPIRES_ON
        assert "triaged 2026-11-12" in str(entry["reason"])
        assert " > " in str(entry["reason"])
        assert evaluation_day <= date.fromisoformat(str(entry["expires_on"]))
