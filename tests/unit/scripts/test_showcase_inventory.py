"""Observable-contract tests for the README showcase inventory (#18162).

The inventory lists modules that compute results with no showcase video.
Contract: every listed module, test, and caller path exists on disk; no
candidate without validated output for the showcased swing is scheduled for
production; the rendered document matches the structured inventory.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scripts.showcase_inventory import (
    ENTRIES,
    InventoryEntry,
    _load_entries,
    render_markdown,
    validate_entries,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
DOC = REPO_ROOT / "docs" / "portfolio" / "showcase_inventory.md"


def _entry(**overrides: Any) -> InventoryEntry:
    base = replace(
        ENTRIES[0], validated_for_showcased_swing=False, scheduled_for_production=False
    )
    return replace(base, **overrides)


@pytest.mark.parametrize(
    "data", ["[]", "[null]", '[{"tests": "path"}]', '[{"tests": [], "callers": 1}]']
)
def test_reject_malformed_records(tmp_path: Path, data: str) -> None:
    source = tmp_path / "inventory.json"
    source.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError):
        _load_entries(source)


class TestRealInventory:
    def test_all_evidence_paths_exist(self) -> None:
        errors = validate_entries(ENTRIES, REPO_ROOT)
        assert errors == []

    def test_no_unvalidated_candidate_is_scheduled(self) -> None:
        for entry in ENTRIES:
            if not entry.validated_for_showcased_swing:
                assert entry.scheduled_for_production is False, entry.name

    def test_every_entry_states_validation_and_overlap(self) -> None:
        assert len(ENTRIES) >= 20
        for entry in ENTRIES:
            assert isinstance(entry.validated_for_showcased_swing, bool)
            assert entry.overlap.strip()
            assert entry.verdict in {
                "ready-to-video",
                "needs-validation-or-wiring",
                "do-not-show",
            }

    def test_already_shown_modules_are_do_not_show(self) -> None:
        by_name = {e.name: e for e in ENTRIES}
        for shown in ("Kinematic sequence", "Ball flight", "Impact", "Shaft"):
            assert by_name[shown].verdict == "do-not-show", shown

    def test_known_module_callers(self) -> None:
        callers = {e.name: {Path(p).name for p in e.callers} for e in ENTRIES}
        assert "waist_motion.py" in callers["Trunk tilt and side bend"]
        assert "run_grf_drift_study.py" in callers["Contact reaction"]
        assert "displacement_sheet.py" in callers["Displacement"]

    def test_rendered_document_matches_inventory(self) -> None:
        assert DOC.read_text(encoding="utf-8") == render_markdown(ENTRIES)


class TestValidatorContracts:
    @pytest.mark.parametrize("kind", ["module", "test", "caller"])
    def test_missing_path_is_reported(self, kind: str) -> None:
        path = "does_not_exist_probe.py"
        entry = (
            _entry(module=path) if kind == "module" else _entry(**{kind + "s": (path,)})
        )
        errors = validate_entries((entry,), REPO_ROOT)
        assert any(f"{kind} missing" in e for e in errors)

    def test_scheduling_unvalidated_candidate_is_rejected(self) -> None:
        errors = validate_entries((_entry(scheduled_for_production=True),), REPO_ROOT)
        assert any("scheduled" in e for e in errors)

    def test_non_bool_validation_flag_is_rejected(self) -> None:
        # bool is a subclass of int: 1 must not pass as a validation flag.
        errors = validate_entries((_entry(validated_for_showcased_swing=1),), REPO_ROOT)
        assert any("validated_for_showcased_swing" in e for e in errors)

    def test_unknown_verdict_is_rejected(self) -> None:
        errors = validate_entries((_entry(verdict="ship-it"),), REPO_ROOT)
        assert any("verdict" in e for e in errors)

    def test_duplicate_names_are_rejected(self) -> None:
        errors = validate_entries((_entry(), _entry()), REPO_ROOT)
        assert any("duplicate" in e for e in errors)

    def test_nan_and_inf_rejected_in_text_fields(self) -> None:
        for bad in (float("nan"), float("inf")):
            errors = validate_entries((_entry(computes=bad),), REPO_ROOT)
            assert errors


@pytest.mark.parametrize("bad", [True, 1, float("nan"), "", None])
def test_malformed_text_fields_are_rejected(bad: object) -> None:
    errors = validate_entries((_entry(reason=bad),), REPO_ROOT)
    assert errors


def test_summary_counts_only_validated_and_scheduled_rows() -> None:
    entries = (
        _entry(
            name="ready",
            validated_for_showcased_swing=True,
            scheduled_for_production=True,
        ),
        _entry(name="verified", validated_for_showcased_swing=True),
        _entry(name="pending"),
    )
    assert validate_entries(entries, REPO_ROOT) == []
    assert "2 of 3 candidates have validated output" in render_markdown(entries)
    assert "1 scheduled for production" in render_markdown(entries)


def _row(name: str) -> InventoryEntry:
    return next(e for e in ENTRIES if e.name == name)


def test_pca_callers_are_exactly_the_files_that_call_it() -> None:
    call = re.compile(
        r"\.(compute_principal_component_analysis|compute_principal_movements"
        r"|analyze_kinematic_sequence)\("
    )
    entry = _row("PCA")
    calling = {
        path.relative_to(REPO_ROOT).as_posix()
        for top in ("src", "scripts")
        for path in (REPO_ROOT / top).rglob("*.py")
        if path != REPO_ROOT / entry.module
        and call.search(path.read_text(encoding="utf-8", errors="replace"))
    }
    assert set(entry.callers) == calling


@pytest.mark.parametrize("name", ["Swing metrics", "Coordination"])
def test_no_video_is_credited_with_x_factor(name: str) -> None:
    assert "x-factor" not in _row(name).overlap.lower()


def test_interface_power_is_not_excluded_as_shown_joint_power() -> None:
    entry = _row("Interface power")
    assert entry.verdict == "needs-validation-or-wiring"
    assert "No listed video shows joint power" in entry.reason


def test_grip_wrench_overlap_names_its_plot_generators() -> None:
    overlap = _row("Grip wrench").overlap
    assert "grip-impulse" in overlap
    assert "club_forces" in overlap
