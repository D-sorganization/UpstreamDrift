"""Observable-contract tests for the README showcase inventory (#18162).

The inventory lists modules that compute results with no showcase video.
Contract: every listed module, test, and caller path exists on disk; no
candidate without validated output for the showcased swing is scheduled for
production; the rendered document matches the structured inventory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.showcase_inventory import (
    ENTRIES,
    InventoryEntry,
    render_markdown,
    validate_entries,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
DOC = REPO_ROOT / "docs" / "portfolio" / "showcase_inventory.md"


def _entry(**overrides: object) -> InventoryEntry:
    base: dict[str, object] = {
        "name": "probe",
        "module": "scripts/showcase_inventory.py",
        "computes": "probe metric",
        "tests": ("tests/unit/scripts/test_showcase_inventory.py",),
        "callers": (),
        "overlap": "none listed",
        "verdict": "needs-validation-or-wiring",
        "reason": "probe",
        "validated_for_showcased_swing": False,
        "scheduled_for_production": False,
    }
    base.update(overrides)
    return InventoryEntry(**base)  # type: ignore[arg-type]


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
        for shown in (
            "Kinematic sequence",
            "Ball flight",
            "Impact",
            "Shaft",
        ):
            assert by_name[shown].verdict == "do-not-show", shown

    def test_rendered_document_matches_inventory(self) -> None:
        assert DOC.read_text() == render_markdown(ENTRIES)


class TestValidatorContracts:
    def test_missing_module_is_reported(self) -> None:
        errors = validate_entries(
            (_entry(module="scripts/does_not_exist_probe.py"),), REPO_ROOT
        )
        assert any("module missing" in e for e in errors)

    def test_missing_test_is_reported(self) -> None:
        errors = validate_entries(
            (_entry(tests=("tests/unit/scripts/nope_probe.py",)),), REPO_ROOT
        )
        assert any("test missing" in e for e in errors)

    def test_missing_caller_is_reported(self) -> None:
        errors = validate_entries((_entry(callers=("src/nope_probe.py",)),), REPO_ROOT)
        assert any("caller missing" in e for e in errors)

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
