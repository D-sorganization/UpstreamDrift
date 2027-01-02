"""Tests for the shared-infrastructure generated index (issue #18430)."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import shared_infrastructure_index as sii

pytestmark = pytest.mark.unit


def _entry(root: Path, filename: str, title: str, body: str = "Body.") -> Path:
    entries = root / "docs" / "agents" / "shared-infrastructure"
    entries.mkdir(parents=True, exist_ok=True)
    path = entries / filename
    path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return path


def test_slugify_matches_github_anchor_rules() -> None:
    assert (
        sii.slugify_heading("Motion Matching (The Big One)")
        == "motion-matching-the-big-one"
    )
    assert (
        sii.slugify_heading("Launcher Embedding + Cross-Tool IPC")
        == "launcher-embedding--cross-tool-ipc"
    )
    assert sii.slugify_heading(
        "Grip Modelling (GripSpec, Procedural Builder, Contact and Preview)"
    ) == ("grip-modelling-gripspec-procedural-builder-contact-and-preview")
    assert sii.slugify_heading("`ud-swing` Inspector") == "ud-swing-inspector"


def test_render_index_is_deterministic_and_sorted(tmp_path: Path) -> None:
    _entry(tmp_path, "zeta-topic.md", "Zeta Topic")
    _entry(tmp_path, "alpha-topic.md", "Alpha Topic")
    entries = sii.collect_entries(tmp_path)
    first = sii.render_index(entries)
    assert first == sii.render_index(sii.collect_entries(tmp_path))
    assert first.index("Alpha Topic") < first.index("Zeta Topic")
    assert "shared-infrastructure/alpha-topic.md" in first


def test_check_passes_after_write_and_detects_stale_index(tmp_path: Path) -> None:
    _entry(tmp_path, "alpha-topic.md", "Alpha Topic")
    assert sii.check(tmp_path) != []  # index does not exist yet
    sii.write_index(tmp_path)
    assert sii.check(tmp_path) == []
    _entry(tmp_path, "beta-topic.md", "Beta Topic")  # new entry, index now stale
    errors = sii.check(tmp_path)
    assert any("stale" in e for e in errors)


def test_check_detects_duplicate_titles(tmp_path: Path) -> None:
    _entry(tmp_path, "alpha-topic.md", "Alpha Topic")
    _entry(tmp_path, "alpha-topic-2.md", "Alpha Topic")
    sii.write_index(tmp_path)
    assert any("duplicate" in e.lower() for e in sii.check(tmp_path))


def test_check_detects_filename_not_matching_heading_slug(tmp_path: Path) -> None:
    _entry(tmp_path, "wrong-name.md", "Alpha Topic")
    errors = sii.check(tmp_path)
    assert any("wrong-name.md" in e for e in errors)


def test_check_detects_broken_relative_link(tmp_path: Path) -> None:
    _entry(
        tmp_path, "alpha-topic.md", "Alpha Topic", body="See [missing](../missing.md)."
    )
    sii.write_index(tmp_path)
    assert any("missing.md" in e for e in sii.check(tmp_path))


def test_check_detects_entry_without_heading(tmp_path: Path) -> None:
    entries = tmp_path / "docs" / "agents" / "shared-infrastructure"
    entries.mkdir(parents=True)
    (entries / "headless.md").write_text("No heading here.\n", encoding="utf-8")
    assert any("headless.md" in e for e in sii.check(tmp_path))


def test_check_rejects_relative_link_escaping_the_repo(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (tmp_path / "outside.md").write_text("exists\n", encoding="utf-8")
    _entry(root, "alpha-topic.md", "Alpha Topic", body="[o](../../../../outside.md)")
    sii.write_index(root)
    assert any("outside.md" in e for e in sii.check(root))


def test_main_write_regenerates_the_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _entry(tmp_path, "alpha-topic.md", "Alpha Topic")
    monkeypatch.setattr(sii, "ROOT", tmp_path)
    assert sii.main(["--write"]) == 0
    assert sii.check(tmp_path) == []


def test_migration_keeps_every_entry_of_the_former_directory() -> None:
    """Titles from the three part files and the index-only bullets (#18430)."""
    listing = Path(__file__).parent / "data/shared_infrastructure_migrated_titles.txt"
    wanted = set(listing.read_text(encoding="utf-8").splitlines())
    have = {entry.title for entry in sii.collect_entries(sii.ROOT)}
    assert wanted - have == set()
