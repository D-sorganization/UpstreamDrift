"""Unit tests for the content-hash dedupe verdict on legacy spec copies (#15671)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

from src.shared.python.motion_matching.legacy_spec_inventory import (  # noqa: E402
    DedupeTarget,
    PinnedSpecError,
    assert_removal_safe,
    dedupe_summary,
    find_unscanned_spec_paths,
    plan_dedupe_targets,
    scan_legacy_specs,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

_LEGACY_DOC: dict[str, Any] = {
    "a": 1,
    "b": 2,
    "subject": {"hand_visual_backend": "capsule", "body_visual_backend": "loft"},
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON document, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_repo(tmp_path: Path) -> None:
    """Create one canonical spec plus a bundle-pinned and a stray duplicate."""
    base = tmp_path / "docs/development/full_body_models"
    _write_json(base / "full_body_spec_hipcal.json", _LEGACY_DOC)
    _write_json(base / "evidence/run_a/full_body_spec_hipcal.json", _LEGACY_DOC)
    (base / "evidence/run_a/receipt.json").write_text('{"ok": true}', encoding="utf-8")
    _write_json(base / "archive/legacy/full_body_spec_hipcal_copy.json", _LEGACY_DOC)


def test_stray_and_pinned_duplicates_are_classified_differently(
    tmp_path: Path,
) -> None:
    """A copy inside a run bundle is pinned; a copy outside one is reclaimable."""
    _build_repo(tmp_path)
    targets = plan_dedupe_targets(scan_legacy_specs(tmp_path), tmp_path)
    by_path = {t.duplicate_path: t for t in targets}
    assert set(by_path) == {
        "docs/development/full_body_models/evidence/run_a/full_body_spec_hipcal.json",
        "docs/development/full_body_models/archive/legacy/"
        "full_body_spec_hipcal_copy.json",
    }
    pinned = by_path[
        "docs/development/full_body_models/evidence/run_a/full_body_spec_hipcal.json"
    ]
    stray = by_path[
        "docs/development/full_body_models/archive/legacy/"
        "full_body_spec_hipcal_copy.json"
    ]
    assert isinstance(pinned, DedupeTarget)
    assert pinned.pin_state == "pinned_bundle"
    assert "receipt.json" in pinned.pin_reason
    assert stray.pin_state == "reclaimable"
    assert pinned.digest == stray.digest


def test_removal_guard_allows_only_unbundled_copies(tmp_path: Path) -> None:
    """assert_removal_safe passes for a stray copy and fails for a bundle's spec."""
    _build_repo(tmp_path)
    stray = (
        "docs/development/full_body_models/archive/legacy/"
        "full_body_spec_hipcal_copy.json"
    )
    assert_removal_safe(tmp_path, [stray])
    bundled = (
        "docs/development/full_body_models/evidence/run_a/full_body_spec_hipcal.json"
    )
    with pytest.raises(PinnedSpecError, match="receipt.json"):
        assert_removal_safe(tmp_path, [bundled])
    with pytest.raises(PinnedSpecError, match="evidence/run_a") as excinfo:
        assert_removal_safe(tmp_path, [bundled, stray])
    assert "archive/legacy" not in str(excinfo.value)


def test_summary_splits_bytes_by_pin_state(tmp_path: Path) -> None:
    """dedupe_summary reports the reclaimable total separately from the pinned one."""
    _build_repo(tmp_path)
    summary = dedupe_summary(plan_dedupe_targets(scan_legacy_specs(tmp_path), tmp_path))
    assert summary.pinned_count == 1
    assert summary.reclaimable_count == 1
    assert summary.pinned_bytes > 0
    assert summary.reclaimable_bytes == summary.pinned_bytes
    assert summary.total_bytes == summary.pinned_bytes + summary.reclaimable_bytes


def test_repository_duplicates_are_all_pinned_by_their_run_bundles() -> None:
    """Every committed duplicate is a bundle input, so none can be reclaimed.

    #16032's own test already names the clusters; this one states only the
    dedupe verdict, so adding a bundle does not need either file rewritten.
    """
    targets = plan_dedupe_targets(scan_legacy_specs(REPO_ROOT), REPO_ROOT)
    assert targets, "expected the repository to contain legacy spec duplicates"
    summary = dedupe_summary(targets)
    assert summary.reclaimable_count == 0
    assert summary.reclaimable_bytes == 0
    assert summary.pinned_count == len(targets)
    assert summary.pinned_bytes > 0


def test_canonical_iron_bundle_pins_its_own_spec_copy() -> None:
    """The canonical 7-iron evidence bundle is protected by a receipt sibling."""
    targets = plan_dedupe_targets(scan_legacy_specs(REPO_ROOT), REPO_ROOT)
    by_path = {t.duplicate_path: t for t in targets}
    iron = (
        "docs/development/full_body_models/evidence/ground_support/"
        "anthro_iron_seeds_zmp/full_body_spec_hipcal_scaled.json"
    )
    assert by_path[iron].pin_state == "pinned_bundle"
    assert "receipt.json" in by_path[iron].pin_reason


def test_guard_refuses_removing_a_committed_bundle_spec() -> None:
    """The repository's own fixture and evidence copies are protected from removal."""
    for rel in (
        "docs/development/full_body_models/evidence/ground_support/anthro_iron/"
        "full_body_spec_hipcal_scaled.json",
        "tests/fixtures/results_playback/missing_q/full_body_spec_hipcal_scaled.json",
    ):
        with pytest.raises(PinnedSpecError):
            assert_removal_safe(REPO_ROOT, [rel])


def test_no_legacy_spec_copy_lives_outside_the_scan_roots() -> None:
    """The audited roots cover every committed spec copy, so the inventory is complete."""
    assert find_unscanned_spec_paths(REPO_ROOT) == []


def test_unscanned_probe_reports_copies_outside_the_roots(tmp_path: Path) -> None:
    """A spec copy placed outside the scan roots is surfaced by the probe."""
    stray = tmp_path / "assets/specs/full_body_spec_hipcal_scaled.json"
    stray.parent.mkdir(parents=True)
    stray.write_text("{}", encoding="utf-8")
    vendored = tmp_path / "vendor/ud-tools/full_body_spec_hipcal.json"
    vendored.parent.mkdir(parents=True)
    vendored.write_text("{}", encoding="utf-8")
    assert find_unscanned_spec_paths(tmp_path) == [
        "assets/specs/full_body_spec_hipcal_scaled.json"
    ]
