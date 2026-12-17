"""Failing-first provenance & schema audit tests for UpstreamDrift#12737 (SPN-0b)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.shared.python.spine.data_extraction_provenance import (
    ProvenanceValidationError,
    SilentPromotionError,
    audit_repo_data_extraction,
    is_spn0b_fully_verified,
    parse_and_validate_data_extraction,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
LIVE_DOC = REPO_ROOT / "docs" / "research" / "segmental_spine" / "data_extraction.md"
VALIDATOR_SRC = (
    REPO_ROOT / "src" / "shared" / "python" / "spine" / "data_extraction_provenance.py"
)

VALID_FIXTURE_MD = """# Segmental Spine Data Extraction

### Lim2012 — Lim, Chow & Chae (2012)
- **doi:** 10.1080/14763141.2012.670662
- **locator:** Table I, p. 201
- **units:** N, Nm
- **verified_from_primary:** true

| level | metric | value | units |
| :--- | :--- | :--- | :--- |
| L4-L5 | peak_compression | 6100.0 | N |

### Pearcy1984 — Pearcy & Tibrewal (1984)
- **doi:** 10.1097/00007632-198409000-00008
- **locator:** UNVERIFIED_AWAITING_PDF (Spine 9(6):582-587)
- **units:** deg
- **verified_from_primary:** false

### Hosea1990 — Hosea, Gatt & Galli (1990)
- **doi:** NO_DOI_BOOK_CHAPTER
- **locator:** UNVERIFIED_AWAITING_PDF (Science and Golf, pp. 43-48)
- **units:** N, Nm
- **verified_from_primary:** false

## Owner Action / Awaiting Primary PDF
- `Pearcy1984`: Supply primary PDF for Spine 9(6):582-587.
- `Hosea1990`: Supply primary scan for Science and Golf pp. 43-48.
"""


def test_valid_fixture_parses_verified_and_unverified_blocks() -> None:
    report = parse_and_validate_data_extraction(VALID_FIXTURE_MD)
    by_key = {b.citation_key: b for b in report.blocks}
    assert by_key["Lim2012"].verified_from_primary is True
    assert by_key["Pearcy1984"].verified_from_primary is False
    assert by_key["Hosea1990"].doi == "NO_DOI_BOOK_CHAPTER"
    assert is_spn0b_fully_verified(report) is False


def test_missing_or_malformed_doi_fails_closed() -> None:
    bad_md = VALID_FIXTURE_MD.replace("10.1080/14763141.2012.670662", "doi-pending")
    with pytest.raises(ProvenanceValidationError, match="DOI"):
        parse_and_validate_data_extraction(bad_md)


def test_missing_units_or_non_boolean_flag_fails_closed() -> None:
    no_units = VALID_FIXTURE_MD.replace("- **units:** N, Nm\n", "", 1)
    with pytest.raises(ProvenanceValidationError, match="units"):
        parse_and_validate_data_extraction(no_units)

    bad_flag = VALID_FIXTURE_MD.replace(
        "verified_from_primary:** true", "verified_from_primary:** Yes"
    )
    with pytest.raises(ProvenanceValidationError, match="verified_from_primary"):
        parse_and_validate_data_extraction(bad_flag)


def test_silent_promotion_without_page_locator_fails_closed() -> None:
    promoted = VALID_FIXTURE_MD.replace(
        "- **locator:** UNVERIFIED_AWAITING_PDF (Spine 9(6):582-587)\n"
        "- **units:** deg\n"
        "- **verified_from_primary:** false",
        "- **locator:** Table 2 (page unknown)\n"
        "- **units:** deg\n"
        "- **verified_from_primary:** true",
    )
    with pytest.raises(SilentPromotionError, match="Pearcy1984"):
        parse_and_validate_data_extraction(promoted)


def test_unverified_block_with_estimated_numbers_or_missing_owner_queue_fails() -> None:
    estimated = VALID_FIXTURE_MD.replace(
        "### Hosea1990",
        "| L1-L2 | axial_rot | ~1.8 | deg |\n\n### Hosea1990",
    )
    with pytest.raises(ProvenanceValidationError, match="Pearcy1984"):
        parse_and_validate_data_extraction(estimated)

    untracked = VALID_FIXTURE_MD.replace(
        "- `Pearcy1984`: Supply primary PDF for Spine 9(6):582-587.\n", ""
    )
    with pytest.raises(ProvenanceValidationError, match="Owner Action"):
        parse_and_validate_data_extraction(untracked)


def test_live_data_extraction_md_and_clean_room_hygiene() -> None:
    assert LIVE_DOC.is_file(), f"Missing {LIVE_DOC}"
    report = audit_repo_data_extraction(LIVE_DOC)
    assert len(report.blocks) >= 6
    assert is_spn0b_fully_verified(report) is False

    tree = ast.parse(VALIDATOR_SRC.read_text(encoding="utf-8"))
    prints = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
    ]
    assert prints == []
    forbidden = [
        p.name
        for p in LIVE_DOC.parent.rglob("*")
        if p.suffix.lower() in {".osim", ".vtp", ".stl"}
    ]
    assert forbidden == []
