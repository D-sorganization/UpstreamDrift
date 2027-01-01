"""Failing-first provenance & schema audit tests for UpstreamDrift#12737 (SPN-0b)."""

from __future__ import annotations

import ast
import json
import warnings
from pathlib import Path

import pytest

from src.shared.python.spine.data_extraction_provenance import (
    OWNER_ACTION_AUTHOR_YEAR,
    OWNER_ACTION_EXACT_KEY,
    CitationBlockProvenance,
    DataExtractionAuditReport,
    ProvenanceAssumptionWarning,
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


def test_verified_markdown_header_digit_row_is_not_a_data_row() -> None:
    header_only = VALID_FIXTURE_MD.replace(
        "| L4-L5 | peak_compression | 6100.0 | N |\n", ""
    ).replace("| level | metric | value | units |", "| metric2020 | value | x | y |")
    with pytest.raises(SilentPromotionError, match="Lim2012"):
        parse_and_validate_data_extraction(header_only)


def test_verified_markdown_label_digit_row_is_not_a_finite_numeric_row() -> None:
    label_only = VALID_FIXTURE_MD.replace(
        "| L4-L5 | peak_compression | 6100.0 | N |",
        "| L4-L5 | metric2020 | pending | N |",
    )
    with pytest.raises(SilentPromotionError, match="Lim2012"):
        parse_and_validate_data_extraction(label_only)


def test_verified_markdown_estimated_tilde_row_is_not_a_finite_numeric_row() -> None:
    tilde_only = VALID_FIXTURE_MD.replace(
        "| L4-L5 | peak_compression | 6100.0 | N |",
        "| L4-L5 | peak_compression | ~6100 | N |",
    )
    with pytest.raises(SilentPromotionError, match="Lim2012"):
        parse_and_validate_data_extraction(tilde_only)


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


def test_unverified_markdown_block_with_numeric_prose_fails_closed() -> None:
    # Audit P0-2(c): an unverified block that embeds estimates in bullet prose
    # (not a pipe table) must not report numeric_row_count == 0 and pass.
    prose = VALID_FIXTURE_MD.replace(
        "- **verified_from_primary:** false\n\n### Hosea1990",
        "- **verified_from_primary:** false\n\n"
        "- L1-L2: ~1.8 deg axial rotation (estimated)\n\n### Hosea1990",
        1,
    )
    with pytest.raises(ProvenanceValidationError, match="Pearcy1984"):
        parse_and_validate_data_extraction(prose)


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


JSON_DOC_TEMPLATE = """# Segmental Spine Data Extraction

## Source Index

| source_id | Citation | DOI |
|---|---|---|
| lim2012 | Lim YT, Chow JW, Chae WS. Sports Biomech 11(2):197-211 (2012). | 10.1080/14763141.2012.670662 |
| pearcy1984 | Pearcy MJ, Tibrewal SB. Spine 9(6):582-587 (1984). | 10.1097/00007632-198409000-00008 |
| hosea1990 | Hosea TM, Gatt CJ, Galli KM. Science and Golf (1990). | none |

## Extracted Tables

{blocks}

## Owner Action / Awaiting Primary PDF
- `pearcy1984`: Supply primary PDF for Spine 9(6):582-587.
- `hosea1990`: Supply primary scan for Science and Golf pp. 43-48.
- `lim2012`: Re-check the abstract block against the PDF.
"""


def _json_block(**overrides: object) -> str:
    """Return one Source-Index JSON block with the live-document key set."""
    block: dict[str, object] = {
        "source_id": "lim2012",
        "table_id": "G2_L4L5_loads_table_I",
        "locator": "Table I, p. 207 (full text)",
        "access_channel": "primary_pdf_text",
        "verified_from_primary": True,
        "unit": "BW",
        "rows": [{"quantity": "peak_compression", "value": 6.0}],
    }
    for name, value in overrides.items():
        if value is None:
            block.pop(name, None)
        else:
            block[name] = value
    return json.dumps(block)


def _write_json_doc(tmp_path: Path, *blocks: str) -> Path:
    """Write a ``data_extraction.md`` in the live JSON-block + Source Index format."""
    joined = "\n\n".join(f"```json\n{block}\n```" for block in blocks)
    doc = tmp_path / "data_extraction.md"
    doc.write_text(JSON_DOC_TEMPLATE.replace("{blocks}", joined), encoding="utf-8")
    return doc


def test_json_verified_block_requires_page_level_locator(tmp_path: Path) -> None:
    unknown = _json_block(locator="unknown")
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, unknown))

    no_page = _json_block(locator="Table 2")
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, no_page))

    bad_channel = _json_block(locator="Table 2", access_channel="not_accessed")
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, bad_channel))


def test_json_page_zero_locator_fails_closed(tmp_path: Path) -> None:
    # Audit P1-3: a bibliographic "p. 0" locator must not read as page-level
    # evidence for a verified block.
    block = _json_block(locator="Table 1, p. 0")
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_html_full_text_block_needs_a_concrete_section_anchor(
    tmp_path: Path,
) -> None:
    anchored = _json_block(
        locator="Main text, model description",
        access_channel="primary_html_full_text",
    )
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, anchored))
    assert report.blocks[0].has_page_level_locator is False
    assert report.blocks[0].units == ("BW",)

    vague = _json_block(
        locator="somewhere in the paper", access_channel="primary_html_full_text"
    )
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, vague))


@pytest.mark.parametrize(
    "locator",
    [
        "tablet notes",
        "figment of memory",
        "figuratively recalled",
        "Sectional hearsay",
        "resultsless recollection",
        "abstraction by a colleague",
        "fig.ment of memory",
        "table-tennis notes",
        "results-based hearsay",
        "figure-of-speech notes",
        "abstract-something hearsay",
        "section-based hearsay",
        "supplement-diet notes",
        "main-text hearsay",
        "table/tennis notes",
        "table.tennis notes",
        "table:tennis notes",
        "results/notes hearsay",
        "abstract/notes hearsay",
        "section/notes hearsay",
        "table--tennis notes",
        "table//tennis notes",
        "table:.tennis notes",
        "results--based hearsay",
        "section//notes hearsay",
        "table-_tennis notes",
        "table-2tennis notes",
        "results-_based hearsay",
        "abstract-2something hearsay",
        "table- tennis notes",
        "figure- of-speech notes",
        "results- based hearsay",
        "abstract- something hearsay",
        "section- based hearsay",
        "table -tennis notes",
        "table - tennis notes",
        "results - based hearsay",
        "section - based hearsay",
        "abstract - something hearsay",
        "figure - of-speech notes",
        "table -2tennis notes",
        "table/ tennis notes",
        "table /tennis notes",
        "table / tennis notes",
        "section / based hearsay",
        "results /based hearsay",
        "table\u2212tennis notes",
        "table \u2212tennis notes",
        "table \u2212 tennis notes",
        "results \u2212 based hearsay",
        "abstract \u2212 something hearsay",
        "section \u2212 based hearsay",
        "table \u2212\u2212 tennis notes",
        "table \u22122tennis notes",
        "table _tennis notes",
        "table _ tennis notes",
        "table _2tennis notes",
        "results _ based hearsay",
        "table . tennis notes",
        "results . based hearsay",
        "table \\ tennis notes",
        "table \u00b7 tennis notes",
        "table \u2022 tennis notes",
        "table | tennis notes",
        "results | based hearsay",
        "table : tennis notes",
        "table \u2215 tennis notes",
        "table \uff0f tennis notes",
        "table\u2215 tennis notes",
        "table 2tennis notes",
        "table 2-tennis notes",
        "table 2_tennis notes",
        "table 2/tennis notes",
        "table 2.tennis notes",
        "table 2:tennis notes",
        "table 2;tennis notes",
        "table 2%tennis notes",
        "table 2\u2212tennis notes",
        "table 2a-tennis notes",
        "table 2- tennis notes",
        "table 2 -tennis notes",
        "table 2 - tennis notes",
        "results 2-based hearsay",
        "results 2_based hearsay",
    ],
)
@pytest.mark.parametrize("channel", ["primary_abstract", "primary_html_full_text"])
def test_json_verified_locator_word_prefix_does_not_pass(
    tmp_path: Path, locator: str, channel: str
) -> None:
    # _SECTION_ANCHOR_RE had no trailing word end, so a bare prefix such as
    # "tablet" or "figment" read as a concrete section anchor and a hollow
    # block could be promoted to verified_from_primary: true.
    block = _json_block(locator=locator, access_channel=channel)
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize(
    "locator",
    [
        "tablet notes",
        "figment of memory",
        "figuratively recalled",
        "Sectional hearsay",
        "resultsless recollection",
        "abstraction by a colleague",
        "fig.ment of memory",
        "table-tennis notes",
        "results-based hearsay",
        "figure-of-speech notes",
        "abstract-something hearsay",
        "section-based hearsay",
        "supplement-diet notes",
        "main-text hearsay",
        "table/tennis notes",
        "table.tennis notes",
        "table:tennis notes",
        "results/notes hearsay",
        "abstract/notes hearsay",
        "section/notes hearsay",
        "table--tennis notes",
        "table//tennis notes",
        "table:.tennis notes",
        "results--based hearsay",
        "section//notes hearsay",
        "table-_tennis notes",
        "table-2tennis notes",
        "results-_based hearsay",
        "abstract-2something hearsay",
        "table- tennis notes",
        "figure- of-speech notes",
        "results- based hearsay",
        "abstract- something hearsay",
        "section- based hearsay",
        "table -tennis notes",
        "table - tennis notes",
        "results - based hearsay",
        "section - based hearsay",
        "abstract - something hearsay",
        "figure - of-speech notes",
        "table -2tennis notes",
        "table/ tennis notes",
        "table /tennis notes",
        "table / tennis notes",
        "section / based hearsay",
        "results /based hearsay",
        "table\u2212tennis notes",
        "table \u2212tennis notes",
        "table \u2212 tennis notes",
        "results \u2212 based hearsay",
        "abstract \u2212 something hearsay",
        "section \u2212 based hearsay",
        "table \u2212\u2212 tennis notes",
        "table \u22122tennis notes",
        "table _tennis notes",
        "table _ tennis notes",
        "table _2tennis notes",
        "results _ based hearsay",
        "table . tennis notes",
        "results . based hearsay",
        "table \\ tennis notes",
        "table \u00b7 tennis notes",
        "table \u2022 tennis notes",
        "table | tennis notes",
        "results | based hearsay",
        "table : tennis notes",
        "table \u2215 tennis notes",
        "table \uff0f tennis notes",
        "table\u2215 tennis notes",
        "table 2tennis notes",
        "table 2-tennis notes",
        "table 2_tennis notes",
        "table 2/tennis notes",
        "table 2.tennis notes",
        "table 2:tennis notes",
        "table 2;tennis notes",
        "table 2%tennis notes",
        "table 2\u2212tennis notes",
        "table 2a-tennis notes",
        "table 2- tennis notes",
        "table 2 -tennis notes",
        "table 2 - tennis notes",
        "results 2-based hearsay",
        "results 2_based hearsay",
    ],
)
def test_forged_report_verified_locator_word_prefix_fails_closed(locator: str) -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        locator,
        ("N",),
        True,
        1,
        False,
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize(
    "locator",
    [
        "Table 2",
        "Tables 2-3",
        "Fig. 4",
        "Figs. 4-6",
        "Figure 4",
        "Figures 4-6",
        "Abstract",
        "Results",
        "Section 2.1",
        "Main text",
        "Supplement",
    ],
)
def test_json_verified_section_anchor_word_forms_are_accepted(
    tmp_path: Path, locator: str
) -> None:
    block = _json_block(locator=locator, access_channel="primary_html_full_text")
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, block))
    assert report.blocks[0].verified_from_primary is True


@pytest.mark.parametrize(
    "locator",
    [
        "p. 4 table-tennis",
        "fig.ment, p. 4",
        "p. 4 figure-of-speech",
        "p. 4 table/tennis",
        "p. 4 table.tennis",
        "p. 4 table:tennis",
        "fig/ment, p. 4",
        "p. 4 table--tennis",
        "p. 4 table:.tennis",
        "p. 4 fig--x",
        "p. 4 supplement//notes",
        "p. 4 table-_tennis",
        "p. 4 table-2tennis",
        "p. 4 table-_/tennis",
        "p. 4 fig-_ment",
        "p. 4 table- tennis",
        "p. 4 table-- tennis",
        "p. 4 fig- ment",
        "p. 4 table -tennis",
        "p. 4 table - tennis",
        "p. 4 table -2tennis",
        "p. 4 fig - ment",
        "p. 4 table/ tennis",
        "p. 4 table /tennis",
        "p. 4 table / tennis",
        "p. 4 table\u2212tennis",
        "p. 4 table \u2212tennis",
        "p. 4 table \u2212 tennis",
        "p. 4 table \u22122tennis",
        "p. 4 fig \u2212 ment",
        "p. 4 table _tennis",
        "p. 4 table _ tennis",
        "p. 4 table . tennis",
        "p. 4 table | tennis",
        "p. 4 table \\ tennis",
        "p. 4 table \u2215 tennis",
        "p. 4 table\u2215 tennis",
        "p. 4 table 2tennis",
        "p. 4 fig _ment",
        "p. 4 table 2-tennis",
        "p. 4 table 2_tennis",
        "p. 4 table 2/tennis",
        "p. 4 table 2.tennis",
        "p. 4 table 2:tennis",
        "p. 4 table 2a-tennis",
        "p. 4 table 2- tennis",
        "p. 4 table 2 -tennis",
        "p. 4 table 2 - tennis",
        "p. 4 fig 2-tennis",
        "p. 4 fig 2_ment",
    ],
)
def test_json_page_locator_compound_anchor_does_not_pass(
    tmp_path: Path, locator: str
) -> None:
    # A hyphenated compound or dotted prefix after the anchor word is not a
    # Table/Fig anchor for page-level evidence either.
    block = _json_block(locator=locator, access_channel="primary_pdf_text")
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_page_locator_slash_fig_abbreviation_is_accepted(
    tmp_path: Path,
) -> None:
    # "Table/Fig. 2" stays concrete page evidence via the Fig. anchor even
    # though the bare Table word is followed by a slash.
    block = _json_block(locator="Table/Fig. 2, p. 4", access_channel="primary_pdf_text")
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, block))
    assert report.blocks[0].has_page_level_locator is True


@pytest.mark.parametrize(
    "locator",
    [
        "Table-2, p. 4",
        "Table-2a, p. 4",
        "Table -2, p. 4",
        "Table - 2, p. 4",
        "Table \u22122, p. 4",
        "Table \u2212 2, p. 4",
        "Table, p. 4",
        "Table, pp. 4-5",
    ],
)
def test_json_page_locator_digit_identifier_anchor_is_accepted(
    tmp_path: Path, locator: str
) -> None:
    # A digit continuation (and a single-letter panel suffix) is an
    # identifier, not a compound word, so it stays concrete page evidence.
    block = _json_block(locator=locator, access_channel="primary_pdf_text")
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, block))
    assert report.blocks[0].has_page_level_locator is True


@pytest.mark.parametrize(
    "channel", [None, "", "banana", "PRIMARY_PDF_TEXT", " primary_abstract"]
)
def test_json_unverified_empty_rows_require_not_accessed_channel(
    tmp_path: Path, channel: object
) -> None:
    # data_extraction.md documents access_channel as one of five values and a
    # rows-empty block as not_accessed; missing/blank/unknown/padded values
    # must not slip past on an unverified block.
    unverified = _json_block(
        verified_from_primary=False, access_channel=channel, rows=[]
    )
    with pytest.raises(ProvenanceValidationError, match="access_channel"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, unverified))


@pytest.mark.parametrize(
    "channel",
    [None, "", "banana", "PRIMARY_PDF_TEXT", " secondary", "not_accessed"],
)
def test_json_unverified_rows_require_secondary_channel(
    tmp_path: Path, channel: object
) -> None:
    block = _json_block(
        source_id="hosea1990",
        verified_from_primary=False,
        access_channel=channel,
        locator="Citing review PMC4335481; 1990 chapter not read",
        rows=[{"group": "amateur", "compression_N": 6100.0}],
    )
    with pytest.raises(ProvenanceValidationError, match="access_channel|secondary"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_unverified_block_with_rows_fails_closed(tmp_path: Path) -> None:
    estimated = _json_block(
        verified_from_primary=False,
        access_channel="not_accessed",
        rows=[{"v": 999.0}],
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, estimated))

    no_channel = _json_block(
        verified_from_primary=False, access_channel=None, rows=[{"v": 999.0}]
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, no_channel))


def test_json_secondary_unverified_block_may_keep_cited_rows(tmp_path: Path) -> None:
    cited = _json_block(
        source_id="hosea1990",
        verified_from_primary=False,
        access_channel="secondary",
        locator="Citing review PMC4335481; 1990 chapter not read",
        rows=[{"group": "amateur", "compression_N": 6100.0}],
    )
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, cited))
    assert report.unverified_keys == frozenset({"hosea1990:G2_L4L5_loads_table_I"})


def test_json_unknown_unit_fails_closed_instead_of_coercion(tmp_path: Path) -> None:
    coerced = _json_block(unit="furlongs")
    with pytest.raises(ProvenanceValidationError, match="unit"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, coerced))


@pytest.mark.parametrize("unit", ["N ", " N", "N\n", "\tNm"])
def test_json_whitespace_padded_unit_fails_closed_instead_of_stripping(
    tmp_path: Path, unit: str
) -> None:
    padded = _json_block(unit=unit)
    with pytest.raises(ProvenanceValidationError, match="unit"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, padded))


def test_json_verified_block_requires_one_finite_numeric_row(tmp_path: Path) -> None:
    empty = _json_block(rows=[])
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, empty))

    labels_only = _json_block(rows=[{"quantity": "peak_compression"}])
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, labels_only))

    non_finite = _json_block(rows=[{"value": float("nan")}])
    with pytest.raises(ProvenanceValidationError, match="non-RFC-8259"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, non_finite))

    missing_sibling = _json_block(rows=[], rows_in="lim_2012_extraction.md")
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, missing_sibling))


@pytest.mark.parametrize(
    "rows",
    [[5], [[1, 2]], [[[9]]], [{"": 1.0}], [{" ": 1.0}], [{}]],
)
def test_json_verified_rows_must_be_non_empty_mappings(
    tmp_path: Path, rows: list[object]
) -> None:
    block = _json_block(rows=rows)
    with pytest.raises(ProvenanceValidationError, match="rows"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize("rows", [["abc"], [{}], [[]], [5]])
def test_json_secondary_rows_must_be_non_empty_mappings(
    tmp_path: Path, rows: list[object]
) -> None:
    block = _json_block(
        source_id="hosea1990",
        verified_from_primary=False,
        access_channel="secondary",
        locator="Citing review PMC4335481; 1990 chapter not read",
        rows=rows,
    )
    with pytest.raises(ProvenanceValidationError, match="rows"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize("bad_verified", ["false", "true", 0, 1, [], {}])
def test_json_verified_from_primary_must_be_a_real_bool(
    tmp_path: Path, bad_verified: object
) -> None:
    block = _json_block(verified_from_primary=bad_verified)
    with pytest.raises(ProvenanceValidationError, match="verified_from_primary"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_malformed_or_non_object_block_fails_closed(tmp_path: Path) -> None:
    for raw in ("{not json", "[1, 2]", '"text"', "42"):
        with pytest.raises(ProvenanceValidationError):
            audit_repo_data_extraction(_write_json_doc(tmp_path, raw))


def test_json_rows_in_with_nul_byte_fails_closed(tmp_path: Path) -> None:
    block = _json_block(rows=[], rows_in="bad\x00name.md")
    with pytest.raises(ProvenanceValidationError, match="rows_in"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_bool_leaf_in_rows_fails_closed(tmp_path: Path) -> None:
    mixed = _json_block(rows=[{"value": 6.0}, {"value": True}])
    with pytest.raises(ProvenanceValidationError, match="bool"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, mixed))
    secondary = _json_block(
        verified_from_primary=False,
        access_channel="secondary",
        source_id="hosea1990",
        rows=[{"v": True}],
    )
    with pytest.raises(ProvenanceValidationError, match="bool"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, secondary))


def test_json_numeric_string_leaf_in_rows_fails_closed(tmp_path: Path) -> None:
    mixed = _json_block(rows=[{"value": 6.0}, {"value": "999"}])
    with pytest.raises(ProvenanceValidationError, match="string"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, mixed))
    secondary = _json_block(
        verified_from_primary=False,
        access_channel="secondary",
        source_id="hosea1990",
        rows=[{"v": "999"}],
    )
    with pytest.raises(ProvenanceValidationError, match="string"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, secondary))


@pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
def test_json_non_finite_float_row_fails_closed(tmp_path: Path, bad: float) -> None:
    block = _json_block(rows=[{"value": bad}])
    with pytest.raises(ProvenanceValidationError, match="non-RFC-8259"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_json_out_of_range_int_row_fails_closed(tmp_path: Path, huge: int) -> None:
    block = _json_block(rows=[{"value": huge}])
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_verified_rows_in_existing_sibling_file_is_accepted(
    tmp_path: Path,
) -> None:
    sibling = tmp_path / "lim_2012_extraction.md"
    sibling.write_text(
        "# Lim 2012 extraction\n\n| phase | value |\n| :--- | :--- |\n"
        "| downswing | 6.1 |\n",
        encoding="utf-8",
    )
    delegated = _json_block(rows=[], rows_in=sibling.name)
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, delegated))
    assert [b.numeric_row_count for b in report.blocks] == [1]
    # One verified source alone is not the whole mandatory SPN-0b set.
    assert is_spn0b_fully_verified(report) is False


def test_json_rows_in_must_stay_inside_the_document_directory(tmp_path: Path) -> None:
    docdir = tmp_path / "doc"
    docdir.mkdir()
    outside = tmp_path / "outside.md"
    # The sibling is otherwise fully valid (names Lim and carries numbers), so
    # only the confinement guard can refuse the escape.
    outside.write_text(
        "# Lim 2012\n\n| phase | value |\n| :--- | :--- |\n| downswing | 6.1 |\n",
        encoding="utf-8",
    )
    for name in (str(outside), "../outside.md"):
        block = _json_block(rows=[], rows_in=name)
        with pytest.raises(
            ProvenanceValidationError, match="escapes the document directory"
        ):
            audit_repo_data_extraction(_write_json_doc(docdir, block))


def _owner_doc(tmp_path: Path, owner_section: str) -> Path:
    unverified = _json_block(
        verified_from_primary=False, rows=[], access_channel="not_accessed"
    )
    doc = _write_json_doc(tmp_path, unverified)
    head = doc.read_text(encoding="utf-8").split("## Owner Action", 1)[0]
    doc.write_text(head + "## Owner Action\n" + owner_section, encoding="utf-8")
    return doc


def test_json_missing_owner_action_section_fails_closed(tmp_path: Path) -> None:
    doc = _write_json_doc(tmp_path, _json_block())
    head = doc.read_text(encoding="utf-8").split("## Owner Action", 1)[0]
    doc.write_text(head, encoding="utf-8")
    with pytest.raises(ProvenanceValidationError, match="Owner Action"):
        audit_repo_data_extraction(doc)


def test_json_rows_in_sibling_without_numeric_table_cell_fails_closed(
    tmp_path: Path,
) -> None:
    sibling = tmp_path / "lim_2012_extraction.md"
    sibling.write_text("v1 heading only, no extracted numbers\n", encoding="utf-8")
    delegated = _json_block(rows=[], rows_in=sibling.name)
    with pytest.raises(ProvenanceValidationError, match="rows_in"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, delegated))


def test_json_rows_in_header_only_sibling_fails_closed(tmp_path: Path) -> None:
    sibling = tmp_path / "lim_2012_extraction.md"
    sibling.write_text("| 2012 | value |\n| :--- | :--- |\n", encoding="utf-8")
    delegated = _json_block(rows=[], rows_in=sibling.name)
    with pytest.raises(ProvenanceValidationError, match="rows_in"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, delegated))


def test_json_owner_action_must_name_the_unverified_source(tmp_path: Path) -> None:
    for unrelated in ("- Re-check the limit of foo bar in 2012.\n", "- foo bar\n"):
        with pytest.raises(ProvenanceValidationError, match="Owner Action"):
            audit_repo_data_extraction(_owner_doc(tmp_path, unrelated))
    for listed in (
        "- `lim2012`: supply the PDF.\n",
        "1. Lim, Chow and Chae 2012: PDF.\n",
    ):
        report = audit_repo_data_extraction(_owner_doc(tmp_path, listed))
        assert report.owner_action_keys == {"lim2012:G2_L4L5_loads_table_I"}


def test_json_duplicate_keys_fail_closed(tmp_path: Path) -> None:
    dup_verified = (
        '{"source_id": "lim2012", "table_id": "T1", '
        '"locator": "Table I, p. 207", "verified_from_primary": false, '
        '"verified_from_primary": true, "access_channel": "primary_pdf_text", '
        '"unit": "BW", "rows": [{"value": 6.0}]}'
    )
    with pytest.raises(ProvenanceValidationError, match="duplicate"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, dup_verified))

    dup_locator = (
        '{"source_id": "lim2012", "table_id": "T1", '
        '"locator": "unknown", "locator": "Table I, p. 207", '
        '"verified_from_primary": true, "access_channel": "primary_pdf_text", '
        '"unit": "BW", "rows": [{"value": 6.0}]}'
    )
    with pytest.raises(ProvenanceValidationError, match="duplicate"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, dup_locator))

    dup_row_key = (
        '{"source_id": "lim2012", "table_id": "T1", '
        '"locator": "Table I, p. 207", "verified_from_primary": true, '
        '"access_channel": "primary_pdf_text", "unit": "BW", '
        '"rows": [{"value": 6.0, "value": 9.0}]}'
    )
    with pytest.raises(ProvenanceValidationError, match="duplicate"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, dup_row_key))


@pytest.mark.parametrize(
    "overrides",
    [
        {"locator": 123},
        {"locator": ["Table I, p. 207"]},
        {"locator": True},
        {"access_channel": ["primary_pdf_text"]},
        {"access_channel": 123},
        {"source_id": 123},
        {"table_id": True},
        {"unit": ["BW"]},
        {"unit": 123},
    ],
)
def test_json_wrong_typed_string_fields_fail_closed(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    block = _json_block(**overrides)
    with pytest.raises(ProvenanceValidationError):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def _report_with(block: CitationBlockProvenance) -> DataExtractionAuditReport:
    return DataExtractionAuditReport(blocks=(block,), owner_action_keys=frozenset())


@pytest.mark.parametrize(
    "block",
    [
        # Page flag claims a page locator the locator text does not carry.
        CitationBlockProvenance(
            "x:T", "10.1234/a", "garbage", ("ratio",), True, 1, True
        ),
        # Non-canonical unit recorded on the forged record.
        CitationBlockProvenance(
            "x:T", "10.1234/a", "p. 1", ("furlongs",), True, 1, True
        ),
        # Malformed DOI recorded on the forged record.
        CitationBlockProvenance("x:T", "not-doi", "p. 1", ("ratio",), True, 1, True),
        # Bool where a count is expected (bool is an int subclass).
        CitationBlockProvenance(
            "x:T",
            "10.1234/a",
            "p. 1",
            ("ratio",),
            True,
            True,
            True,  # type: ignore[arg-type]
        ),
        # Int 1 where the verified flag must be a real bool.
        CitationBlockProvenance(
            "x:T",
            "10.1234/a",
            "p. 1",
            ("ratio",),
            1,  # type: ignore[arg-type]
            1,
            True,  # type: ignore[arg-type]
        ),
        # Empty locator recorded on the forged record.
        CitationBlockProvenance("x:T", "10.1234/a", "", ("ratio",), True, 1, False),
    ],
)
def test_forged_report_record_fails_closed_in_fully_verified(
    block: CitationBlockProvenance,
) -> None:
    with pytest.raises(ProvenanceValidationError):
        is_spn0b_fully_verified(_report_with(block))


@pytest.mark.parametrize(
    "locator",
    ["unknown", "somewhere in text", "Table 2 pending", "see appendix B"],
)
def test_forged_verified_block_without_usable_locator_fails_closed(
    locator: str,
) -> None:
    # The page flag honestly says False, so flag/locator consistency alone
    # passes; the recomputed verdict must reject a verified block whose
    # locator is unverified-marked or carries no concrete anchor at all.
    block = CitationBlockProvenance(
        "x:T", "10.1234/a", locator, ("ratio",), True, 1, False
    )
    with pytest.raises(ProvenanceValidationError):
        is_spn0b_fully_verified(_report_with(block))


def test_json_empty_table_id_fails_closed(tmp_path: Path) -> None:
    doc = _write_json_doc(
        tmp_path,
        _json_block(table_id="", rows=[{"v": 1.0}], locator="p. 4 Table 2"),
    )
    with pytest.raises(ProvenanceValidationError, match="table_id"):
        audit_repo_data_extraction(doc)


def test_json_verified_block_on_non_primary_channel_fails_closed(
    tmp_path: Path,
) -> None:
    doc = _write_json_doc(
        tmp_path,
        _json_block(
            rows=[{"v": 1.0}],
            locator="p. 4 Table 2",
            access_channel="carrier_pigeon",
        ),
    )
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(doc)


def test_json_deeply_nested_rows_fail_closed(tmp_path: Path) -> None:
    # Build the deep payload as raw JSON text: json.dumps of a 2000-deep
    # object recurses in the test harness itself (RecursionError before the
    # audit runs) on interpreters with a shallower stack than the parser.
    nested_text = "[" * 2000 + "1.0" + "]" * 2000
    raw_block = _json_block(rows=[{"v": 1.0}], locator="p. 4 Table 2").replace(
        "1.0", nested_text, 1
    )
    doc = _write_json_doc(tmp_path, raw_block)
    with pytest.raises(ProvenanceValidationError):
        audit_repo_data_extraction(doc)


def test_markdown_duplicate_bullet_fails_closed() -> None:
    dup = VALID_FIXTURE_MD.replace(
        "- **locator:** Table I, p. 201\n",
        "- **locator:** unknown\n- **locator:** Table I, p. 201\n",
        1,
    )
    with pytest.raises(ProvenanceValidationError, match="locator"):
        parse_and_validate_data_extraction(dup)


def test_json_duplicate_source_index_row_fails_closed(tmp_path: Path) -> None:
    # A second Source Index row for the same source_id must not silently
    # override the first row's DOI (last-wins): a bad DOI followed by a good
    # one passed the audit at the pre-fix head.
    doc = _write_json_doc(tmp_path, _json_block())
    good_row = (
        "| lim2012 | Lim YT, Chow JW, Chae WS. Sports Biomech 11(2):197-211"
        " (2012). | 10.1080/14763141.2012.670662 |\n"
    )
    text = doc.read_text(encoding="utf-8")
    assert good_row in text
    bad_first = text.replace(
        good_row, "| lim2012 | Superseded bad row. | not-a-doi |\n" + good_row, 1
    )
    doc.write_text(bad_first, encoding="utf-8")
    with pytest.raises(ProvenanceValidationError, match="duplicate.*lim2012"):
        audit_repo_data_extraction(doc)

    doc.write_text(text.replace(good_row, good_row + good_row, 1), encoding="utf-8")
    with pytest.raises(ProvenanceValidationError, match="duplicate.*lim2012"):
        audit_repo_data_extraction(doc)


def test_json_duplicate_citation_block_fails_closed(tmp_path: Path) -> None:
    # A second JSON block for the same source_id:table_id must not silently
    # duplicate (or contradict) the first block's provenance claim.
    doc = _write_json_doc(tmp_path, _json_block(), _json_block())
    with pytest.raises(ProvenanceValidationError, match="duplicate.*lim2012"):
        audit_repo_data_extraction(doc)

    contradictory = _write_json_doc(
        tmp_path,
        _json_block(),
        _json_block(
            verified_from_primary=False,
            access_channel="secondary",
            rows=[{"v": 1.0}],
        ),
    )
    with pytest.raises(ProvenanceValidationError, match="duplicate.*lim2012"):
        audit_repo_data_extraction(contradictory)


def test_markdown_duplicate_citation_heading_fails_closed() -> None:
    lim_section = VALID_FIXTURE_MD.split("### Pearcy1984")[0].split("### Lim2012", 1)[1]
    dup = VALID_FIXTURE_MD.replace(
        "### Pearcy1984", "### Lim2012" + lim_section + "### Pearcy1984", 1
    )
    with pytest.raises(ProvenanceValidationError, match="duplicate.*Lim2012"):
        parse_and_validate_data_extraction(dup)


def test_forged_report_duplicate_blocks_fail_closed_in_fully_verified() -> None:
    block = CitationBlockProvenance(
        "lim2012:t1",
        "10.1234/a",
        "Table I, p. 201",
        ("ratio",),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="duplicate"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block, block), frozenset()))


def test_audit_non_utf8_document_fails_closed(tmp_path: Path) -> None:
    # A document that is not valid UTF-8 must fail with the audit's own
    # validation error, not leak a raw UnicodeDecodeError to callers.
    doc = tmp_path / "data_extraction.md"
    doc.write_bytes(b"\xff\xfe\x00not utf-8")
    with pytest.raises(ProvenanceValidationError, match="unreadable"):
        audit_repo_data_extraction(doc)


def test_json_explicit_null_unit_and_unknown_key_fail_closed(
    tmp_path: Path,
) -> None:
    null_unit = (
        '{"source_id": "lim2012", "table_id": "T1", '
        '"locator": "Table I, p. 207", "access_channel": "primary_pdf_text", '
        '"verified_from_primary": true, "unit": null, '
        '"rows": [{"value": 6.0}]}'
    )
    with pytest.raises(ProvenanceValidationError, match="unit"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, null_unit))

    typo_unit = _json_block(unit=None, units="psi")
    with pytest.raises(ProvenanceValidationError, match="units"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, typo_unit))


def test_json_non_rfc8259_constant_and_oversized_int_fail_closed(
    tmp_path: Path,
) -> None:
    nan_meta = _json_block().replace('"BW"', '"BW", "meta": NaN')
    with pytest.raises(ProvenanceValidationError):
        audit_repo_data_extraction(_write_json_doc(tmp_path, nan_meta))

    huge = _json_block(rows=[{"value": 2**60}])
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, huge))


def test_json_verified_rows_must_each_carry_a_measurement(
    tmp_path: Path,
) -> None:
    null_value = _json_block(rows=[{"idx": 1, "value": None}])
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, null_value))

    label_only_second = _json_block(rows=[{"value": 6.0}, {"quantity": "peak_shear"}])
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, label_only_second))


def test_json_rows_in_self_reference_and_unbound_sibling_fail_closed(
    tmp_path: Path,
) -> None:
    self_ref = _json_block(rows=[], rows_in="data_extraction.md")
    doc = _write_json_doc(tmp_path, self_ref)
    # Give the audited document itself a numeric Markdown table so the
    # sibling mention/count checks would pass if the self-reference guard
    # were absent.
    doc.write_text(
        doc.read_text(encoding="utf-8")
        + "\n### Copied numbers\n\n| item | value |\n| :--- | :--- |\n"
        "| x | 1.0 |\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ProvenanceValidationError, match="must not reference the audited document"
    ):
        audit_repo_data_extraction(doc)

    alias = tmp_path / "alias.md"
    alias.hardlink_to(doc)
    hard_link_ref = _json_block(rows=[], rows_in=alias.name)
    doc.write_text(
        JSON_DOC_TEMPLATE.replace("{blocks}", f"```json\n{hard_link_ref}\n```")
        + "\n| item | value |\n| :--- | ---: |\n| x | 1.0 |\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ProvenanceValidationError, match="must not reference the audited document"
    ):
        audit_repo_data_extraction(doc)

    sibling = tmp_path / "lim_2012_extraction.md"
    sibling.write_text(
        "| phase | value |\n| :--- | :--- |\n| downswing | 6.1 |\n",
        encoding="utf-8",
    )
    unbound = _json_block(rows=[], rows_in=sibling.name)
    with pytest.raises(ProvenanceValidationError, match="does not name source"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, unbound))


def test_json_uppercase_fence_is_not_silently_skipped(tmp_path: Path) -> None:
    doc = _write_json_doc(tmp_path, _json_block())
    text = doc.read_text(encoding="utf-8")
    bad_upper = (
        '```JSON\n{"source_id": "lim2012", "table_id": "BAD", '
        '"verified_from_primary": "yes"}\n```\n'
    )
    doc.write_text(text + bad_upper, encoding="utf-8")
    with pytest.raises(ProvenanceValidationError):
        audit_repo_data_extraction(doc)


def test_json_malformed_source_index_row_fails_closed(tmp_path: Path) -> None:
    doc = _write_json_doc(tmp_path, _json_block())
    text = doc.read_text(encoding="utf-8")
    doc.write_text(
        text.replace(
            "## Extracted Tables", "| stray | a | b | c |\n\n## Extracted Tables"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ProvenanceValidationError, match="Source Index"):
        audit_repo_data_extraction(doc)


def test_json_no_doi_only_for_book_chapter_sources(tmp_path: Path) -> None:
    doc = _write_json_doc(tmp_path, _json_block())
    text = doc.read_text(encoding="utf-8").replace(
        "10.1080/14763141.2012.670662", "none"
    )
    doc.write_text(text, encoding="utf-8")
    with pytest.raises(ProvenanceValidationError, match="DOI"):
        audit_repo_data_extraction(doc)


_MANDATORY_SOURCE_DOIS = {
    "bruno2015": "10.1115/1.4030408",
    "pearcy1984": "10.1097/00007632-198409000-00008",
    "fujii2007": "10.1007/s00586-007-0373-3",
    "wilke1999": "10.1097/00007632-199904150-00005",
    "hosea1990": "NO_DOI_BOOK_CHAPTER",
    "lim2012": "10.1080/14763141.2012.670662",
    "sugaya1999": "NO_DOI_BOOK_CHAPTER",
}


def test_fully_verified_requires_every_mandatory_source() -> None:
    block = CitationBlockProvenance(
        "lim2012:t1",
        "10.1080/14763141.2012.670662",
        "Table I, p. 201",
        ("N",),
        True,
        1,
        True,
    )
    report = DataExtractionAuditReport((block,), frozenset())
    assert is_spn0b_fully_verified(report) is False

    zero_rows = CitationBlockProvenance(
        "lim2012:t1",
        "10.1080/14763141.2012.670662",
        "Table I, p. 201",
        ("N",),
        True,
        0,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="numeric_row_count"):
        is_spn0b_fully_verified(DataExtractionAuditReport((zero_rows,), frozenset()))


def test_forged_report_no_doi_on_journal_source_fails_closed() -> None:
    valid_dois = _MANDATORY_SOURCE_DOIS
    valid_blocks = tuple(
        CitationBlockProvenance(f"{s}:t1", d, "Table 1, p. 1", ("N",), True, 1, True)
        for s, d in valid_dois.items()
    )
    assert is_spn0b_fully_verified(DataExtractionAuditReport(valid_blocks, frozenset()))

    forged_blocks = tuple(
        CitationBlockProvenance(
            f"{s}:t1", "NO_DOI_BOOK_CHAPTER", "Table 1, p. 1", ("N",), True, 1, True
        )
        for s in valid_dois
    )
    with pytest.raises(ProvenanceValidationError, match="DOI"):
        is_spn0b_fully_verified(DataExtractionAuditReport(forged_blocks, frozenset()))


@pytest.mark.parametrize("bad_doi", ["not-a-doi", "10.9999/wrong", 123, True])
def test_json_inline_doi_must_match_source_index(
    tmp_path: Path, bad_doi: object
) -> None:
    block = _json_block(doi=bad_doi)
    with pytest.raises(ProvenanceValidationError, match="DOI"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))

    null_doi = _json_block().replace('"BW"', '"BW", "doi": null')
    with pytest.raises(ProvenanceValidationError, match="DOI"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, null_doi))

    matching = _json_block(doi="10.1080/14763141.2012.670662")
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, matching))
    assert report.blocks[0].doi == "10.1080/14763141.2012.670662"


@pytest.mark.parametrize("bad_n", [True, False, 0, -5, 1.5, "10", 2**60])
def test_json_sample_size_n_rejects_bool_non_int_and_out_of_range(
    tmp_path: Path, bad_n: object
) -> None:
    block = _json_block(n=bad_n)
    with pytest.raises(ProvenanceValidationError, match="n"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))

    null_n = _json_block().replace('"BW"', '"BW", "n": null')
    with pytest.raises(ProvenanceValidationError, match="n"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, null_n))


def test_json_rows_in_rejected_when_rows_nonempty_or_unverified(
    tmp_path: Path,
) -> None:
    both = _json_block(rows=[{"value": 6.0}], rows_in="/etc/passwd")
    with pytest.raises(ProvenanceValidationError, match="rows_in"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, both))

    unverified = _json_block(
        verified_from_primary=False,
        access_channel="not_accessed",
        rows=[],
        rows_in="/etc/passwd",
    )
    with pytest.raises(ProvenanceValidationError, match="rows_in"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, unverified))


@pytest.mark.parametrize(
    "wrong_owner",
    [
        "- Lim 1999: unrelated paper.\n",
        "- Lim: missing publication year.\n",
    ],
)
def test_json_owner_action_requires_matching_year_for_source_id(
    tmp_path: Path, wrong_owner: str
) -> None:
    with pytest.raises(ProvenanceValidationError, match="Owner Action"):
        audit_repo_data_extraction(_owner_doc(tmp_path, wrong_owner))


@pytest.mark.parametrize(
    "overrides",
    [
        {"pages": True},
        {"pages": 123},
        {"pages": ""},
        {"pages": "   "},
        {"page_leaf": True},
        {"page_leaf": False},
        {"page_leaf": 0},
        {"page_leaf": -1},
        {"page_leaf": 1.5},
        {"page_leaf": ""},
        {"page_leaf": 2**60},
        {"sign_convention": True},
        {"sign_convention": []},
        {"sign_convention": {}},
        {"sign_convention": {"compression": True}},
        {"sign_convention": {"compression": 2}},
        {"sign_convention": {"compression": 0}},
        {"sign_convention": {"compression": 1.0}},
        {"sign_convention": {"": 1}},
        {"pages": "banana"},
        {"pages": "0"},
        {"pages": "pp. 0-4"},
        {"page_leaf": "0"},
        {"page_leaf": "banana"},
        {"page_leaf": "-1"},
        {"pages": " 197-211"},
        {"pages": "197-211 "},
        {"page_leaf": " 207"},
        {"page_leaf": "leaf207 "},
        {"sign_convention": {" compression": -1}},
        {"sign_convention": {"compression ": -1}},
    ],
)
def test_json_optional_meta_fields_fail_closed(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    block = _json_block(**overrides)
    with pytest.raises(ProvenanceValidationError):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_optional_meta_nulls_and_valid_values(tmp_path: Path) -> None:
    null_pages = _json_block().replace('"BW"', '"BW", "pages": null')
    with pytest.raises(ProvenanceValidationError, match="pages"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, null_pages))

    null_sign = _json_block().replace('"BW"', '"BW", "sign_convention": null')
    with pytest.raises(ProvenanceValidationError, match="sign_convention"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, null_sign))

    valid_with_null_leaf = _json_block(
        pages="197-211",
        sign_convention={"compression": -1, "ap_shear_forward": 1},
    ).replace('"BW"', '"BW", "page_leaf": null')
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, valid_with_null_leaf))
    assert len(report.blocks) == 1

    valid_with_int_leaf = _json_block(pages="197-211", page_leaf=207)
    report2 = audit_repo_data_extraction(_write_json_doc(tmp_path, valid_with_int_leaf))
    assert len(report2.blocks) == 1


@pytest.mark.parametrize(
    "padded_name", [" lim_extraction.md", "lim_extraction.md ", "\tlim_extraction.md"]
)
def test_json_rows_in_whitespace_padded_name_fails_closed(
    tmp_path: Path, padded_name: str
) -> None:
    sibling = tmp_path / "lim_extraction.md"
    sibling.write_text(
        "# Lim 2012\n\n| a | b |\n| --- | --- |\n| x | 1.5 |\n", encoding="utf-8"
    )
    block = _json_block(rows=[], rows_in=padded_name)
    with pytest.raises(ProvenanceValidationError, match="rows_in"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_missing_rows_key_fails_closed(tmp_path: Path) -> None:
    missing_rows = _json_block(
        verified_from_primary=False,
        access_channel="not_accessed",
        rows=None,
    )
    with pytest.raises(ProvenanceValidationError, match="rows"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, missing_rows))


@pytest.mark.parametrize(
    "bad_key",
    [
        "lim2012:",
        ":t1",
        "lim2012:t1:extra",
        "lim2012::t1",
        " lim2012:t1",
        "lim2012:t1 ",
        "lim2012: t1",
        "lim2012 :t1",
    ],
)
def test_forged_report_malformed_citation_key_fails_closed(bad_key: str) -> None:
    # A JSON-path citation_key is exactly ``source_id:table_id`` with both
    # segments non-empty and unpadded; a forged record using any other shape
    # must not count toward the mandatory-source verdict.
    block = CitationBlockProvenance(
        bad_key, "10.1234/a", "Table 1, p. 1", ("N",), True, 1, True
    )
    with pytest.raises(ProvenanceValidationError, match="citation_key"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize(
    "overrides",
    [
        {"table_id": ":"},
        {"table_id": "T1:extra"},
        {"table_id": " T1"},
        {"table_id": "T1 "},
        {"source_id": " lim2012"},
        {"source_id": "lim2012 "},
        {"source_id": "lim:2012"},
    ],
)
def test_json_block_identity_tokens_fail_closed(
    tmp_path: Path, overrides: dict[str, object]
) -> None:
    # Identity tokens are exact identifiers: padding or an embedded
    # separator must not be silently stripped/coerced into a valid key.
    block = _json_block(**overrides)
    with pytest.raises(ProvenanceValidationError, match="source_id|table_id"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize(
    "padded_doi",
    [
        " 10.1080/14763141.2012.670662",
        "10.1080/14763141.2012.670662 ",
        "10.1080/14763141.2012.670662\n",
    ],
)
def test_json_inline_doi_whitespace_padded_fails_closed(
    tmp_path: Path, padded_doi: str
) -> None:
    # Exact-token rule (same as the canonical-unit gate): a padded inline
    # DOI is not the Source Index DOI and must fail closed, not be stripped.
    block = _json_block(doi=padded_doi)
    with pytest.raises(ProvenanceValidationError, match="DOI"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize(
    "fence",
    ["```json5", "```json title=x", "```JSON5", "~~~json5"],
)
def test_json_fence_variants_are_not_silently_skipped(
    tmp_path: Path, fence: str
) -> None:
    # A bad citation block behind a json-ish fence variant must be audited
    # (and refused), never silently skipped because the fence info string
    # is not exactly ``json``.
    good = _json_block()
    bad = _json_block(source_id="pearcy1984", locator="unknown")
    joined = f"```json\n{good}\n```\n\n{fence}\n{bad}\n```"
    doc = tmp_path / "data_extraction.md"
    doc.write_text(JSON_DOC_TEMPLATE.replace("{blocks}", joined), encoding="utf-8")
    with pytest.raises(ProvenanceValidationError, match="pearcy1984"):
        audit_repo_data_extraction(doc)


def test_json_unclosed_fence_block_is_not_silently_skipped(tmp_path: Path) -> None:
    good = _json_block()
    bad = _json_block(source_id="pearcy1984", locator="unknown")
    joined = f"```json\n{good}\n```\n\n```json\n{bad}\n"
    doc = tmp_path / "data_extraction.md"
    doc.write_text(JSON_DOC_TEMPLATE.replace("{blocks}", joined), encoding="utf-8")
    with pytest.raises(ProvenanceValidationError, match="block 2"):
        audit_repo_data_extraction(doc)


@pytest.mark.parametrize(
    "padded_locator",
    [
        " Table I, p. 207 (full text)",
        "Table I, p. 207 (full text) ",
        "\tTable I, p. 207",
    ],
)
def test_json_whitespace_padded_locator_fails_closed(
    tmp_path: Path, padded_locator: str
) -> None:
    # Exact-token rule (same as unit/identity): a padded locator must fail
    # closed, not be silently stripped into a page-level locator.
    block = _json_block(locator=padded_locator)
    with pytest.raises(ProvenanceValidationError, match="locator"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_forged_report_whitespace_padded_locator_fails_closed() -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        " Table I, p. 201 ",
        ("N",),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="locator"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


def test_markdown_duplicate_units_fail_closed() -> None:
    dup = VALID_FIXTURE_MD.replace("- **units:** N, Nm", "- **units:** N, N")
    with pytest.raises(ProvenanceValidationError, match="units"):
        parse_and_validate_data_extraction(dup)


def test_forged_report_duplicate_units_fail_closed() -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        "Table I, p. 201",
        ("N", "N"),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="units"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize("rows", [[{"v": None}], [{"quantity": "x", "v": None}]])
def test_json_secondary_unverified_rows_require_finite_numbers(
    tmp_path: Path, rows: list[object]
) -> None:
    # Secondary-citation rows may be definitional (live Sugaya C1 carries no
    # numbers), but a null leaf is never a cited value and must fail closed.
    block = _json_block(
        verified_from_primary=False,
        access_channel="secondary",
        rows=rows,
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize(
    "locator",
    [
        # Range end is page zero; only the start number was captured before.
        "Table 1, pp. 4-0",
        # Reversed page range cannot be a real page locator.
        "Table 1, pp. 300-10",
        # En/em-dash ranges: only the start number was captured before, so
        # a reversed range or a range ending at zero read as page evidence.
        "Table 1, pp. 300\u201310",
        "Table 1, pp. 300\u201410",
        "Table 1, pp. 4\u20130",
        # Page number beyond the exact float64 integer range.
        "Table 1, p. 99999999999999999999999",
    ],
)
def test_json_locator_bad_page_range_fails_closed(tmp_path: Path, locator: str) -> None:
    block = _json_block(locator=locator)
    with pytest.raises(SilentPromotionError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_locator_absurd_digit_page_fails_closed(tmp_path: Path) -> None:
    # A page token longer than any int() conversion guard must fail closed
    # with the provenance error, not crash with a bare ValueError.
    block = _json_block(locator="Table 1, p. " + "9" * 5000)
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_json_locator_forward_page_range_is_accepted(tmp_path: Path) -> None:
    block = _json_block(locator="Table 1, pages 1867-1874 (PMC HTML)")
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, block))
    assert report.blocks[0].has_page_level_locator is True


def test_json_locator_forward_en_dash_page_range_is_accepted(tmp_path: Path) -> None:
    block = _json_block(locator="Table 1, pages 1867\u20131874 (PMC HTML)")
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, block))
    assert report.blocks[0].has_page_level_locator is True


def test_json_pages_reversed_range_fails_closed(tmp_path: Path) -> None:
    block = _json_block(pages="300-10")
    with pytest.raises(ProvenanceValidationError, match="pages"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize("count", [2**53 + 1, 10**30])
def test_forged_report_oversized_numeric_row_count_fails_closed(
    count: int,
) -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        "Table I, p. 201",
        ("N",),
        True,
        count,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="numeric_row_count"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize(
    "locator",
    [
        "Table 1, pp. 4-0",
        "Table 1, pp. 300-10",
        "Table 1, pp. 300\u201310",
        "Table 1, pp. 4\u20140",
        "Table 1, p. 99999999999999999999999",
    ],
)
def test_forged_report_bad_page_locator_fails_closed(locator: str) -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        locator,
        ("N",),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize(
    "locator",
    [
        "Table 1, p. 4.5",
        "Table 1, page 4.5",
        "Table 1, pp. 4-5.5",
    ],
)
def test_json_locator_decimal_page_fails_closed(locator: str, tmp_path: Path) -> None:
    block = _json_block(locator=locator)
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


def test_forged_report_decimal_page_locator_fails_closed() -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        "Table 1, p. 4.5",
        ("N",),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize(
    "locator",
    [
        "Table 1, p. 4,5",
        "Table 1, pp. 4,5-9",
        "Table 1, pp. 4-9,5",
        "Table 1, p. \u0664",
    ],
)
def test_json_locator_non_integer_page_token_fails_closed(
    locator: str, tmp_path: Path
) -> None:
    block = _json_block(locator=locator)
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize(
    "locator", ["Table 1, p. 4,5", "Table 1, p. \u0664", "Table 1, pp. 4-9,5"]
)
def test_forged_report_non_integer_page_locator_fails_closed(locator: str) -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        locator,
        ("N",),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize(
    "locator",
    [
        "Table 1, p. 4_5",
        "Table 1, p. 4e5",
        "Table 1, p. 4/5",
        "Table 1, p. 4:5",
        "Table 1, pp. 4-5_6",
        "Table 1, pp. 4-5/6",
    ],
)
def test_json_locator_numeric_token_continuation_fails_closed(
    locator: str, tmp_path: Path
) -> None:
    block = _json_block(locator=locator)
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize(
    "locator", ["Table 1, p. 4_5", "Table 1, p. 4e5", "Table 1, pp. 4-5/6"]
)
def test_forged_report_numeric_token_continuation_fails_closed(locator: str) -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        locator,
        ("N",),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize(
    "locator",
    [
        "Table 1, p. 4%5",
        "Table 1, p. 4;5",
        "Table 1, p. 4*5",
        "Table 1, p. 4+5",
        "Table 1, p. 4a5",
        "Table 1, p. 4..5",
        "Table 1, p. 4e",
        "Table 1, pp. 4-5%6",
    ],
)
def test_json_locator_attached_token_continuation_fails_closed(
    locator: str, tmp_path: Path
) -> None:
    block = _json_block(locator=locator)
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize(
    "locator",
    [
        "Table 1, p. 4 5",
        "Table 1, p. 4\t5",
        "Table 1, p. 4\u00a05",
        "Table 1, p. 4'5",
        "Table 1, p. 4|5",
        "Table 1, p. 4\u22125",
    ],
)
def test_json_locator_any_space_or_punctuation_attached_digit_fails_closed(
    locator: str, tmp_path: Path
) -> None:
    block = _json_block(locator=locator)
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


@pytest.mark.parametrize(
    "locator", ["Table 1, p. 4 5", "Table 1, p. 4|5", "Table 1, p. 4\u00a05"]
)
def test_forged_report_any_space_or_punctuation_attached_digit_fails_closed(
    locator: str,
) -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        locator,
        ("N",),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize(
    "locator", ["Table I, p. 207 (full text)", "Table 1, pp. 4-5 Table 2"]
)
def test_json_locator_word_terminated_page_token_is_accepted(
    locator: str, tmp_path: Path
) -> None:
    report = audit_repo_data_extraction(
        _write_json_doc(tmp_path, _json_block(locator=locator))
    )
    assert report.blocks[0].has_page_level_locator is True


@pytest.mark.parametrize(
    "locator", ["Table 1, p. 4%5", "Table 1, p. 4a5", "Table 1, pp. 4-5%6"]
)
def test_forged_report_attached_token_continuation_fails_closed(locator: str) -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        locator,
        ("N",),
        True,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


@pytest.mark.parametrize("pages", ["\u0664-\u0665", "\u0664"])
def test_json_pages_non_ascii_digits_fail_closed(pages: str, tmp_path: Path) -> None:
    block = _json_block(pages=pages)
    with pytest.raises(ProvenanceValidationError, match="pages"):
        audit_repo_data_extraction(_write_json_doc(tmp_path, block))


# --- honest labelling: unit default, Owner Action tier, evidence class -------


def test_json_omitted_unit_stays_missing_and_blocks_verification(
    tmp_path: Path,
) -> None:
    with pytest.warns(ProvenanceAssumptionWarning, match="unit remains missing"):
        report = audit_repo_data_extraction(
            _write_json_doc(tmp_path, _json_block(unit=None))
        )
    block = report.blocks[0]
    assert block.units == ()
    assert block.units_assumed is True
    assert report.assumed_unit_keys == frozenset({block.citation_key})
    assert is_spn0b_fully_verified(report) is False

    declared = _write_json_doc(tmp_path, _json_block(unit="MPa"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = audit_repo_data_extraction(declared)
    assert report.blocks[0].units_assumed is False
    assert report.assumed_unit_keys == frozenset()


def test_abstract_evidence_does_not_complete_spn0b_verification() -> None:
    abstract_blocks = tuple(
        CitationBlockProvenance(
            f"{source_id}:abstract",
            doi,
            "Abstract, Results",
            ("BW",),
            True,
            1,
            False,
            access_channel="primary_abstract",
        )
        for source_id, doi in _MANDATORY_SOURCE_DOIS.items()
    )
    report = DataExtractionAuditReport(abstract_blocks, frozenset())
    assert all(block.verified_from_primary for block in report.blocks)
    assert is_spn0b_fully_verified(report) is False


def test_fully_verified_requires_declared_units_for_every_source() -> None:
    blocks = tuple(
        CitationBlockProvenance(
            f"{source_id}:table",
            doi,
            "Table 1, p. 1",
            () if source_id == "lim2012" else ("N",),
            True,
            1,
            True,
            units_assumed=source_id == "lim2012",
        )
        for source_id, doi in _MANDATORY_SOURCE_DOIS.items()
    )
    report = DataExtractionAuditReport(blocks, frozenset())
    assert report.assumed_unit_keys == frozenset({"lim2012:table"})
    assert is_spn0b_fully_verified(report) is False


def test_live_document_unit_omissions_are_reported_as_assumptions() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProvenanceAssumptionWarning)
        report = audit_repo_data_extraction(LIVE_DOC)
    assumed = report.assumed_unit_keys
    all_keys = {b.citation_key for b in report.blocks}
    # The Bruno supplemental-coupling block has 20 rows but no declared unit,
    # so its omission must remain visible and prevent a complete verdict.
    assert "bruno2015:B2_per_joint_coupling_supplemental_table_2" in assumed
    # Pinned exactly: a subset check cannot catch a drifted count, and both the
    # .tex paragraph and the PR body quote the live numbers (8 of 13 blocks).
    assert len(all_keys) == 13
    assert assumed == frozenset(
        {
            "bruno2015:B1_regional_split",
            "bruno2015:B2_per_joint_coupling_supplemental_table_2",
            "bruno2015:B3_model_conventions",
            "bruno2015:B4_validation_tasks",
            "bruno2015:B5_model_outputs",
            "hosea1990:G1_L3L4_loads",
            "pearcy1984:P1_axial_rotation_coupled_bend",
            "sugaya1999:C1_crunch_factor_definition",
        }
    )
    assert all(not b.units for b in report.blocks if b.citation_key in assumed)
    assert "wilke1999:W1_intradiscal_pressure_L4L5" not in assumed


def test_json_owner_action_author_year_is_the_weak_tier(tmp_path: Path) -> None:
    key = "lim2012:G2_L4L5_loads_table_I"
    report = audit_repo_data_extraction(
        _owner_doc(tmp_path, "- Re-check the Lim paper from 2012 appendix.\n")
    )
    assert report.blocks[0].owner_action_match == OWNER_ACTION_AUTHOR_YEAR
    assert report.author_year_owner_action_keys == frozenset({key})
    # The weak tier is never reported as an exact-key link; the key still lands
    # in owner_action_keys, which is the ledger, not an exact-key demand.
    assert report.exact_owner_action_keys == frozenset()
    assert report.author_year_owner_action_keys.isdisjoint(
        report.exact_owner_action_keys
    )


def test_json_owner_action_backticked_key_is_the_strong_tier(tmp_path: Path) -> None:
    key = "lim2012:G2_L4L5_loads_table_I"
    report = audit_repo_data_extraction(
        _owner_doc(tmp_path, f"- `{key}`: supply the PDF.\n")
    )
    assert report.blocks[0].owner_action_match == OWNER_ACTION_EXACT_KEY
    assert report.exact_owner_action_keys == frozenset({key})
    assert report.author_year_owner_action_keys == frozenset()


def test_json_verified_block_carries_no_owner_action_tier(tmp_path: Path) -> None:
    report = audit_repo_data_extraction(_write_json_doc(tmp_path, _json_block()))
    assert report.blocks[0].verified_from_primary is True
    assert report.blocks[0].owner_action_match is None
    assert report.exact_owner_action_keys == frozenset()
    assert report.author_year_owner_action_keys == frozenset()


def _forged_labelled_block(
    units_assumed: object = False, owner_action_match: object = None
) -> CitationBlockProvenance:
    return CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        "Table 1, p. 1",
        ("MPa",),
        True,
        1,
        True,
        units_assumed=units_assumed,  # type: ignore[arg-type]
        owner_action_match=owner_action_match,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "units_assumed,owner_action_match",
    [
        # An assumption cannot be claimed on a unit the block declared.
        (True, None),
        (1, None),
        # Neither tier can be attached to a verified claim, and an
        # unrecognised tier label is itself a forgery.
        (False, OWNER_ACTION_AUTHOR_YEAR),
        (False, OWNER_ACTION_EXACT_KEY),
        (False, "exact"),
        (False, 2),
    ],
)
def test_forged_report_unit_or_tier_labels_fail_closed(
    units_assumed: object, owner_action_match: object
) -> None:
    block = _forged_labelled_block(units_assumed, owner_action_match)
    with pytest.raises(ProvenanceValidationError, match="lim2012"):
        is_spn0b_fully_verified(DataExtractionAuditReport((block,), frozenset()))


def test_forged_unverified_block_without_tier_fails_closed() -> None:
    block = CitationBlockProvenance(
        "lim2012:T1",
        "10.1080/14763141.2012.670662",
        "Table 1, p. 1",
        ("N",),
        False,
        1,
        True,
    )
    with pytest.raises(ProvenanceValidationError, match="link tier"):
        is_spn0b_fully_verified(
            DataExtractionAuditReport((block,), frozenset({"lim2012:T1"}))
        )


def test_markdown_owner_action_link_is_always_the_exact_key_tier() -> None:
    report = parse_and_validate_data_extraction(VALID_FIXTURE_MD)
    assert report.exact_owner_action_keys == frozenset({"Pearcy1984", "Hosea1990"})
    assert report.author_year_owner_action_keys == frozenset()
    assert report.assumed_unit_keys == frozenset()
    assert all(not b.units_assumed for b in report.blocks)


def test_report_never_claims_independent_extraction_verification() -> None:
    blocks = tuple(
        CitationBlockProvenance(
            f"{source}:t1", doi, "Table 1, p. 1", ("N",), True, 1, True
        )
        for source, doi in _MANDATORY_SOURCE_DOIS.items()
    )
    report = DataExtractionAuditReport(blocks, frozenset())
    assert is_spn0b_fully_verified(report) is True
    assert report.independent_extraction_verification is False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProvenanceAssumptionWarning)
        live = audit_repo_data_extraction(LIVE_DOC)
    assert live.independent_extraction_verification is False
    assert (
        parse_and_validate_data_extraction(
            VALID_FIXTURE_MD
        ).independent_extraction_verification
        is False
    )


@pytest.mark.parametrize(
    "channel,locator,has_page",
    [
        ("secondary", "Table 1, p. 1", True),
        ("not_accessed", "Table 1, p. 1", True),
        ("primary_pdf_text", "Results section", False),
    ],
)
def test_verified_report_requires_a_locator_supported_by_its_access_channel(
    channel: str, locator: str, has_page: bool
) -> None:
    """A forged DTO must obey the same evidence-channel rule as parsed JSON."""
    blocks = tuple(
        CitationBlockProvenance(
            f"{source}:t1",
            doi,
            locator,
            ("N",),
            True,
            1,
            has_page,
            access_channel=channel,
        )
        for source, doi in _MANDATORY_SOURCE_DOIS.items()
    )
    with pytest.raises(ProvenanceValidationError, match="access_channel"):
        is_spn0b_fully_verified(DataExtractionAuditReport(blocks, frozenset()))


def test_live_document_owner_action_links_are_tiered_not_verified() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProvenanceAssumptionWarning)
        report = audit_repo_data_extraction(LIVE_DOC)
    # Every live Owner Action item is prose, so none of the pending sources is
    # linked by an exact key; the report must say so rather than imply it.
    assert report.owner_action_keys == report.author_year_owner_action_keys
    assert report.exact_owner_action_keys == frozenset()
    assert is_spn0b_fully_verified(report) is False
