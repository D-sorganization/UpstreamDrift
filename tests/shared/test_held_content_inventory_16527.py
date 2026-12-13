"""Epic #16527 / #16532: the held club-swing dataset inventory is executable.

#16532 moved the Pinocchio club-swing capture payloads to the private capture
repo, so the prefix stays registered and is pinned empty. This spec keeps that
hold executable: (a) unattributed payloads cannot creep back into the prefix
unnoticed, and (b) the inventory and ``docs/legal/licenses.md`` stay in step.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

from src.shared.python.dataset_tools import registry  # noqa: E402
from src.shared.python.dataset_tools.registry import (  # noqa: E402
    HELD_CONTENT_INVENTORY,
    HELD_CONTENT_PREFIXES,
    find_hold_inventory_drift,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HELD_PREFIX = "src/engines/physics_engines/pinocchio/data/club_swing_dataset/"


def _pin_inventory(
    monkeypatch: pytest.MonkeyPatch, inventory: dict[str, tuple[str, ...]]
) -> None:
    monkeypatch.setattr(registry, "HELD_CONTENT_INVENTORY", inventory)


def test_repository_hold_inventory_matches_the_ledger() -> None:
    assert set(HELD_CONTENT_INVENTORY) == set(HELD_CONTENT_PREFIXES)
    assert find_hold_inventory_drift(_REPO_ROOT) == []


def test_held_prefix_stays_pinned_empty_after_the_16532_move(
    tmp_path: Path,
) -> None:
    assert _HELD_PREFIX in HELD_CONTENT_PREFIXES
    assert HELD_CONTENT_INVENTORY[_HELD_PREFIX] == ()

    target = tmp_path / _HELD_PREFIX
    (target / "Old Revs").mkdir(parents=True)
    (target / "TW_wiffle.mat").write_bytes(b"x")
    (target / "Old Revs/.MATLABDriveTag").write_text("tag", encoding="utf-8")

    assert find_hold_inventory_drift(tmp_path) == [
        f"unexpected held payload: {_HELD_PREFIX}Old Revs/.MATLABDriveTag",
        f"unexpected held payload: {_HELD_PREFIX}TW_wiffle.mat",
    ]


def test_undeclared_held_payload_is_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_inventory(monkeypatch, {_HELD_PREFIX: ("declared.mat",)})
    target = tmp_path / _HELD_PREFIX
    target.mkdir(parents=True)
    (target / "declared.mat").write_bytes(b"x")
    (target / "smuggled.mat").write_bytes(b"x")
    (target / ".MATLABDriveTag").write_text("tag", encoding="utf-8")

    assert find_hold_inventory_drift(tmp_path) == [
        f"unexpected held payload: {_HELD_PREFIX}.MATLABDriveTag",
        f"unexpected held payload: {_HELD_PREFIX}smuggled.mat",
    ]


def test_missing_declared_file_is_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_inventory(monkeypatch, {_HELD_PREFIX: ("declared.mat", "gone.mat")})
    target = tmp_path / _HELD_PREFIX
    target.mkdir(parents=True)
    (target / "declared.mat").write_bytes(b"x")

    assert find_hold_inventory_drift(tmp_path) == [
        f"missing held file: {_HELD_PREFIX}gone.mat"
    ]


def test_non_payload_source_files_are_not_inventoried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_inventory(monkeypatch, {_HELD_PREFIX: ()})
    target = tmp_path / _HELD_PREFIX
    target.mkdir(parents=True)
    (target / "ClubDataGUI.m").write_text("x", encoding="utf-8")
    (target / "__init__.py").write_text("", encoding="utf-8")

    assert find_hold_inventory_drift(tmp_path) == []


@pytest.mark.parametrize(
    "bad_entry",
    ["/absolute.mat", "../escape.mat", "Old Revs/../../escape.mat"],
)
def test_inventory_entries_must_be_contained_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_entry: str
) -> None:
    _pin_inventory(monkeypatch, {_HELD_PREFIX: (bad_entry,)})

    with pytest.raises(ValueError, match="inventory"):
        find_hold_inventory_drift(tmp_path)


def test_inventory_prefix_must_be_a_held_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pin_inventory(monkeypatch, {"docs/not-held/": ()})

    with pytest.raises(ValueError, match="HELD_CONTENT_PREFIXES"):
        find_hold_inventory_drift(tmp_path)


def test_root_must_be_an_existing_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="root"):
        find_hold_inventory_drift(tmp_path / "missing")
