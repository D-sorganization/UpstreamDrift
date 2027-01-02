"""Governance for the swing-versus-reference kinetics calculations (#18506)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from scripts.check_design_manual_governance import verify_repository
from scripts.swing_compare_kinetics.packages import KINDS, LOWER_PARTS, PACKAGES
from src.shared.python.swing_comparison.kinetics_pair import (
    ALIGN_EVENTS,
    HEIGHT_RANGE_M,
    REQUIRED,
    Swing,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANUAL_ROOT = REPO_ROOT / "manuals" / "upstreamdrift"
CHAPTER = "chapters/74-swing-reference-kinetics.qmd"
CALCULATION_ID = "UP-CALC-swing-reference-kinetics"

pytestmark = pytest.mark.unit


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_chapter_is_included_in_the_manual() -> None:
    assert f"{{{{< include {CHAPTER} >}}}}" in _read(MANUAL_ROOT / "index.qmd")


def test_chapter_covers_what_the_code_computes() -> None:
    """Drift guard: constants and names come from the implementation."""
    text = _read(MANUAL_ROOT / CHAPTER)
    limit = inspect.signature(Swing.over_limit).parameters["limit_n"].default
    low, high = HEIGHT_RANGE_M
    names = [package.key for package in PACKAGES]
    names += [*ALIGN_EVENTS, *LOWER_PARTS, *REQUIRED]
    names += [unit for *_, unit in KINDS.values()]
    missing = [name for name in names if f"`{name}`" not in text]
    assert missing == []
    assert f"{limit:g} N" in text
    assert f"{low:g} to {high:g} m" in text


def test_chapter_states_the_required_reference_sections() -> None:
    text = _read(MANUAL_ROOT / CHAPTER)
    for heading in (
        "Assumptions",
        "Frames and Units",
        "Equations",
        "Data Provenance",
        "Limitations",
        "Acceptance Criteria",
        "Reproduction",
    ):
        assert f"# {heading}" in text or f"## {heading}" in text
    assert "python3 -m scripts.swing_compare_kinetics" in text
    assert "python3 -m scripts.check_design_manual_governance" in text


def test_registry_records_the_calculation() -> None:
    registry = json.loads(_read(MANUAL_ROOT / "calculation-registry.json"))
    entries = {row["id"]: row for row in registry["calculations"]}
    entry = entries[CALCULATION_ID]
    assert entry["manual_chapter"] == f"manuals/upstreamdrift/{CHAPTER}"
    assert entry["evidence_class"] == "provisional"
    assert set(entry["implementation_paths"]) == {
        "scripts/swing_compare_kinetics/packages.py",
        "scripts/swing_compare_kinetics/__main__.py",
        "scripts/swing_compare_kinetics/render.py",
        "src/shared/python/swing_comparison/kinetics_pair.py",
    }
    assert all((REPO_ROOT / path).is_file() for path in entry["implementation_paths"])
    chapter = _read(MANUAL_ROOT / CHAPTER)
    assert all(f"${symbol}" in chapter for symbol in entry["notation_symbol_ids"])


def test_spec_and_handoff_point_to_the_chapter() -> None:
    assert CHAPTER in _read(REPO_ROOT / "SPEC.md")
    assert CHAPTER in _read(REPO_ROOT / "AGENT_HANDOFF.md")


def test_design_manual_governance_passes() -> None:
    assert verify_repository(REPO_ROOT).manual_id == "upstreamdrift"
