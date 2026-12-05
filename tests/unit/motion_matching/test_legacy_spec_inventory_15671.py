"""Unit tests for legacy full-body spec inventory and dedupe planner (#15671)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit

from src.shared.python.motion_matching.legacy_spec_inventory import (  # noqa: E402
    SCHEMA_VERSION,
    DuplicateCluster,
    LegacySpecInventory,
    SpecFileRecord,
    load_inventory_json,
    plan_safe_dedupe,
    scan_legacy_specs,
    write_inventory_json,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
INV_JSON = REPO_ROOT / "docs/development/full_body_models/legacy_spec_inventory.json"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON dictionary to disk, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def test_scan_repo_detects_known_duplicate_clusters() -> None:
    """Scanning the repository finds all legacy specs and known duplicate clusters."""
    inv = scan_legacy_specs(REPO_ROOT)
    assert isinstance(inv, LegacySpecInventory)
    assert inv.schema_version == SCHEMA_VERSION
    assert len(inv.entries) >= 27
    paths = {e.relative_path for e in inv.entries}
    assert "docs/development/full_body_models/legacy_spec_inventory.json" not in paths

    raw_map = {
        frozenset([c.canonical_path, *c.duplicate_paths]): c for c in inv.raw_duplicates
    }
    gs = "docs/development/full_body_models/evidence/ground_support"
    iron_can = f"{gs}/anthro_iron/full_body_spec_hipcal_scaled.json"
    iron_dup = f"{gs}/anthro_iron_seeds_zmp/full_body_spec_hipcal_scaled.json"
    fix_can = (
        "tests/fixtures/results_playback/missing_q/full_body_spec_hipcal_scaled.json"
    )
    fix_dup = (
        "tests/fixtures/results_playback/mujoco_fit/full_body_spec_hipcal_scaled.json"
    )

    assert raw_map[frozenset([iron_can, iron_dup])].canonical_path == iron_can
    assert raw_map[frozenset([fix_can, fix_dup])].canonical_path == fix_can
    assert len(inv.deprecated_paths) >= 25


def test_synthetic_duplicates_and_safe_dedupe_plan(tmp_path: Path) -> None:
    """Synthetic temp tree verifies clustering, backend flags, and dry-run safety."""
    legacy_doc = {"a": 1, "b": 2, "subject": {"hand_visual_backend": "capsule"}}
    current_doc = {
        "subject": {
            "hand_visual_backend": "skinned_human",
            "body_visual_backend": "skinned_cc0",
        },
        "spec_revision": {"configuration": "skinned_hand_wrists"},
    }
    fbm = tmp_path / "docs/development/full_body_models"
    ev_a = fbm / "evidence/run_a/full_body_spec_hipcal.json"
    fix_dup = tmp_path / "tests/fixtures/a/full_body_spec_hipcal_scaled.json"
    ev_re = fbm / "evidence/run_b_longer/full_body_spec_hipcal.json"

    _write_json(ev_a, legacy_doc)
    fix_dup.parent.mkdir(parents=True, exist_ok=True)
    fix_dup.write_bytes(ev_a.read_bytes())
    ev_re.parent.mkdir(parents=True, exist_ok=True)
    ev_re.write_text(
        json.dumps({"b": 2, "a": 1, "subject": {"hand_visual_backend": "capsule"}})
    )
    _write_json(fbm / "full_body_spec_current.json", current_doc)
    _write_json(fbm / "legacy_spec_inventory.json", {"schema_version": SCHEMA_VERSION})

    inv = scan_legacy_specs(tmp_path)
    assert len(inv.entries) == 4
    by_path: dict[str, SpecFileRecord] = {e.relative_path: e for e in inv.entries}
    cur_rel = "docs/development/full_body_models/full_body_spec_current.json"
    assert by_path[cur_rel].has_skinned_wrists is True
    assert cur_rel not in inv.deprecated_paths
    assert (
        by_path["tests/fixtures/a/full_body_spec_hipcal_scaled.json"].category
        == "hipcal_fixture"
    )

    # Non-fixture path must beat a shorter fixture path as canonical_path.
    ev_a_rel = (
        "docs/development/full_body_models/evidence/run_a/full_body_spec_hipcal.json"
    )
    assert len(inv.raw_duplicates) == 1
    assert isinstance(inv.raw_duplicates[0], DuplicateCluster)
    assert inv.raw_duplicates[0].canonical_path == ev_a_rel
    assert inv.raw_duplicates[0].duplicate_paths == [
        "tests/fixtures/a/full_body_spec_hipcal_scaled.json"
    ]
    assert len(inv.canonical_duplicates) == 1
    assert inv.canonical_duplicates[0].canonical_path == ev_a_rel
    assert len(inv.canonical_duplicates[0].duplicate_paths) == 2

    actions = plan_safe_dedupe(inv, dry_run=True)
    assert len(actions) == 2
    assert all(a.dry_run is True and a.duplicate_path != ev_a_rel for a in actions)
    assert ev_a.exists() and fix_dup.exists() and ev_re.exists()


def test_inventory_json_roundtrip(tmp_path: Path) -> None:
    """Writing and loading inventory JSON preserves all records and clusters."""
    _write_json(
        tmp_path / "docs/development/full_body_models/full_body_spec_v1.json",
        {"schema_version": "full-body-v1"},
    )
    inv = scan_legacy_specs(tmp_path)
    out = write_inventory_json(inv, tmp_path / "out/legacy_spec_inventory.json")
    assert load_inventory_json(out).to_dict() == inv.to_dict()


def test_committed_inventory_matches_repository_ratchet() -> None:
    """Committed legacy_spec_inventory.json matches the current repository state."""
    assert INV_JSON.is_file()
    assert (
        load_inventory_json(INV_JSON).to_dict()
        == scan_legacy_specs(REPO_ROOT).to_dict()
    )
