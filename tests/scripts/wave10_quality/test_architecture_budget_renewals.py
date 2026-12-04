"""Regression tests for time-boxed architecture-budget exception renewals."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from scripts.ci import check_architecture_budget as mod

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

# Snapshot from main @ b0c6bcc2f7 (exception inventory keys only), minus the
# WSCG ``_analyze_case`` and ``build_outputs`` rows retired by #13852, and
# minus the eighteen 2026-12-31 rows removed once the symbol met the budget,
# duplicated a surviving waiver, or a local extract brought it under the
# limit. The removed keys are listed in
# test_architecture_budget_dec31_removable.py. No expiry date was extended.
# Merging origin/main also drops the two ``build_upper_body`` rows this branch
# cleared and the two rows main removed after the branch point
# (``run_grip_contact_opensim.main`` function-lines and
# ``export_full_body_osim`` parameters).
# This branch also drops the two ``ImpactSolverAPI`` parameter rows it
# cleared (``solve_impact`` and ``solve_with_gear_effect``).
_MAIN_EXCEPTION_KEY_COUNT = 54
_MAIN_EXCEPTION_KEYS_SHA256 = (
    "8f8a37f8fd59b17735b368abc4d3fb779f79f3e6cb384b90c661d428a0c92d93"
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


def _keys_digest(keys: tuple[tuple[str, str, str], ...]) -> str:
    return hashlib.sha256(repr(keys).encode()).hexdigest()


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
    keys = _exception_keys(config)
    assert len(config["exceptions"]) == _MAIN_EXCEPTION_KEY_COUNT
    assert _keys_digest(keys) == _MAIN_EXCEPTION_KEYS_SHA256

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
# 43 renewed rows, minus the two ``ImpactSolverAPI`` parameter rows cleared
# by the ClubheadProperties bundle (#16217).
_WAVE0_COHORT_SIZE = 41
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
    assert len(wave0) == _WAVE0_COHORT_SIZE

    evaluation_day = date(2026, 12, 1)
    for entry in wave0:
        assert entry["expires_on"] == _WAVE0_RENEWAL_EXPIRES_ON
        assert "triaged 2026-11-12" in str(entry["reason"])
        assert " > " in str(entry["reason"])
        assert evaluation_day <= date.fromisoformat(str(entry["expires_on"]))
