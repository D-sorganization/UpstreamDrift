"""Citation contract for the SPN-0b primary-data extraction (#12737).

Every journal article in the Source Index of
``docs/research/segmental_spine/data_extraction.md`` carries a DOI, and no
author list is left as recalled from memory. Book chapters (``In:``) may
have none.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[4]
EXTRACTION = REPO / "docs" / "research" / "segmental_spine" / "data_extraction.md"
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")


def _source_index() -> dict[str, tuple[str, str]]:
    """Return ``{source_id: (citation, doi)}`` from the Source Index table."""
    text = EXTRACTION.read_text(encoding="utf-8")
    section = text.split("## Source Index", 1)[1].split("\n## ", 1)[0]
    rows: dict[str, tuple[str, str]] = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 3 or cells[0] in ("source_id", "---"):
            continue
        rows[cells[0]] = (cells[1], cells[2])
    return rows


def test_source_index_lists_the_extracted_sources() -> None:
    assert {"bruno2015", "pearcy1984", "fujii2007", "wilke1999"} <= set(_source_index())


def test_every_journal_article_has_a_doi() -> None:
    missing = {
        source: doi
        for source, (citation, doi) in _source_index().items()
        if " In: " not in citation and not DOI_PATTERN.match(doi)
    }
    assert not missing, f"journal articles without a DOI: {missing}"


def test_no_author_list_is_from_memory() -> None:
    text = EXTRACTION.read_text(encoding="utf-8")
    assert "from\nmemory" not in text and "from memory" not in text
    truncated = [
        s for s, (citation, _) in _source_index().items() if "et al." in citation
    ]
    assert not truncated, f"author lists cut to 'et al.': {truncated}"


def _extraction_block(table_id: str) -> dict:
    text = EXTRACTION.read_text(encoding="utf-8")
    for raw in re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL):
        block = json.loads(raw)
        if block.get("table_id") == table_id:
            return block
    raise AssertionError(f"no JSON block for table_id={table_id!r}")


B2_TABLE_ID = "B2_per_joint_coupling_supplemental_table_2"


def _sibling_block(file_name: str, table_id: str) -> dict:
    """Return the ``table_id`` block of a sibling extraction file."""
    path = EXTRACTION.parent / file_name
    text = path.read_text(encoding="utf-8")
    for raw in re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL):
        block = json.loads(raw)
        if block.get("table_id") == table_id:
            return block
    raise AssertionError(f"{file_name}: no JSON block for table_id={table_id!r}")


def test_bruno_b2_points_to_the_single_supplement_transcription() -> None:
    """#12737: B2 is read from the primary supplement and kept in one place.

    The ratios live only in ``bruno_2015_extraction.md`` (PR #16298). The B2
    entry here names that file instead of holding a second hand-kept copy,
    and agrees with it on locator, channel and verification flag.
    """
    block = _extraction_block(B2_TABLE_ID)
    assert block["source_id"] == "bruno2015"
    assert block["rows"] == [], "B2 numbers must not be duplicated here"
    assert block["rows_in"] == "bruno_2015_extraction.md"
    source = _sibling_block(block["rows_in"], B2_TABLE_ID)
    assert source["rows"], "the supplement transcription has no rows"
    for key in ("source_id", "locator", "access_channel", "verified_from_primary"):
        assert block[key] == source[key], key
    assert block["verified_from_primary"] is True
    assert block["access_channel"] == "primary_pdf_text"


def test_pearcy_p1_primary_table_stays_unverified_with_empty_rows() -> None:
    """#12737: Pearcy 1984 per-level table is not transcribed without primary access."""
    block = _extraction_block("P1_axial_rotation_coupled_bend")
    assert block["source_id"] == "pearcy1984"
    assert block["verified_from_primary"] is False
    assert block["rows"] == []


def test_hosea_g1_loads_are_secondary_citation_only() -> None:
    """#12737: Hosea 1990 numbers stay flagged until the chapter is read from primary."""
    block = _extraction_block("G1_L3L4_loads")
    assert block["source_id"] == "hosea1990"
    assert block["verified_from_primary"] is False
    assert block["rows"], (
        "secondary-citation rows must remain explicit, not primary-verified"
    )


ACCESS_CHANNELS = frozenset(
    {"primary_pdf_text", "primary_html_full_text", "primary_abstract", "secondary"}
)
UNREAD_CHANNELS = frozenset({"not_accessed"})
PRIMARY_CHANNELS = ACCESS_CHANNELS - {"secondary"}


def _extraction_blocks() -> list[dict]:
    text = EXTRACTION.read_text(encoding="utf-8")
    return [
        json.loads(raw) for raw in re.findall(r"```json\s*(.*?)```", text, re.DOTALL)
    ]


def test_every_extraction_block_names_its_primary_locator() -> None:
    """Every block says where its numbers were read and through which channel.

    A ``verified_from_primary: true`` block must hold rows (or name, in
    ``rows_in``, the sibling file that holds them) and must have been read
    through a primary channel; an empty block must say it was not read.
    """
    blocks = _extraction_blocks()
    assert blocks, "no JSON blocks found"
    for block in blocks:
        tid = block["table_id"]
        assert isinstance(block.get("locator"), str) and block["locator"].strip(), tid
        channel = block.get("access_channel")
        assert channel in ACCESS_CHANNELS | UNREAD_CHANNELS, (tid, channel)
        rows = block["rows"]
        if not rows and "rows_in" in block:
            rows = _sibling_block(block["rows_in"], tid)["rows"]
        if block["verified_from_primary"]:
            assert rows, f"{tid}: verified block with empty rows"
            assert channel in PRIMARY_CHANNELS, f"{tid}: verified via {channel}"
        if not rows:
            assert channel in UNREAD_CHANNELS, f"{tid}: empty rows but {channel}"


# Fujii 2007 Table 1 header order, Authors (2006) rows only:
# Flex-ext, Left AR, LB, then Flex-ext, Right AR, LB. Each cell is mean, sd.
_FUJII_TABLE1_AUTHOR_KEYS = (
    "left_flexion_extension",
    "left_axial_rotation",
    "left_lateral_bend",
    "right_flexion_extension",
    "right_axial_rotation",
    "right_lateral_bend",
)
_FUJII_TABLE1_AUTHOR_CELLS = (
    (
        "Th12-L1",
        (-0.2, 0.5),
        (1.2, 0.5),
        (-1.2, 0.2),
        (-0.1, 0.4),
        (-1.1, 0.4),
        (0.6, 0.3),
    ),
    (
        "L1-L2",
        (0.7, 0.5),
        (1.2, 0.6),
        (1.6, 0.7),
        (0.8, 0.7),
        (-1.3, 0.5),
        (-1.7, 0.7),
    ),
    (
        "L2-L3",
        (1.2, 0.6),
        (1.2, 0.6),
        (3.0, 1.0),
        (0.9, 1.0),
        (-1.5, 0.4),
        (-2.9, 0.9),
    ),
    (
        "L3-L4",
        (1.3, 0.6),
        (1.5, 0.6),
        (3.8, 1.0),
        (1.2, 0.5),
        (-1.9, 0.6),
        (-2.9, 0.8),
    ),
    (
        "L4-L5",
        (0.5, 0.4),
        (1.9, 0.6),
        (2.0, 1.1),
        (1.2, 0.7),
        (-1.6, 0.5),
        (-1.3, 0.8),
    ),
    (
        "L5-S1",
        (1.7, 1.6),
        (1.6, 0.6),
        (-0.7, 0.6),
        (2.1, 1.5),
        (-1.7, 0.9),
        (0.5, 0.7),
    ),
)


def _fujii_table1_author_rows() -> list[dict]:
    """Rows the Table 1 author block must carry. One cell pair per header."""
    rows: list[dict] = []
    for segment, *cells in _FUJII_TABLE1_AUTHOR_CELLS:
        if len(cells) != len(_FUJII_TABLE1_AUTHOR_KEYS):
            raise AssertionError(f"{segment}: expected six Table 1 cells")
        row: dict = {"segment": segment}
        for key, cell in zip(_FUJII_TABLE1_AUTHOR_KEYS, cells, strict=True):
            row[key] = [cell[0], cell[1]]
        rows.append(row)
    return rows


def test_fujii_table1_authors_coupling_has_page_citation() -> None:
    """One primary coupling table: Fujii 2007 Table 1 author rows, with pages.

    Postcondition: the block is verified from the PMC HTML, names Table 1 and
    the article span 1867-1874, and leaves ``page_leaf`` null because the HTML
    has no printed page break. Pearcy and Panjabi rows in that table stay out
    of this block.
    """
    block = _extraction_block("F_table1_authors_coupling")
    assert block["source_id"] == "fujii2007"
    assert block["verified_from_primary"] is True
    assert block["access_channel"] == "primary_html_full_text"
    assert block["unit"] == "deg"
    assert block["pages"] == "1867-1874"
    assert block["page_leaf"] is None
    locator = block["locator"]
    assert "Table 1" in locator
    assert "1867" in locator and "1874" in locator
    assert block["rows"] == _fujii_table1_author_rows()


# Lim, Chow and Chae 2012, Table I (p. 207), L4-L5 loads in body weights,
# mean and SD per swing phase. Compression is negative; A-P shear is forward
# positive; M-L shear is right positive (Table I notes).
# (phase, events, comp_avg, comp_peak, ap_min, ap_max, ml_min, ml_max)
# fmt: off
_LIM_TABLE_I = (
    ("backswing", "BA-EB", (-3.69, 0.47), (-4.77, 0.72), (-0.21, 0.07),
     (0.41, 0.12), (-0.05, 0.09), (0.57, 0.27)),
    ("forward_swing", "EB-MD", (-4.11, 0.45), (-6.53, 1.00), (0.01, 0.29),
     (0.80, 0.25), (-0.23, 0.25), (0.44, 0.24)),
    ("acceleration", "MD-IM", (-6.05, 1.26), (-6.29, 1.46), (0.55, 0.35),
     (0.70, 0.38), (-0.40, 0.43), (-0.04, 0.42)),
    ("early_follow_through", "IM-MF", (-5.31, 0.81), (-5.57, 0.94), (0.71, 0.28),
     (0.97, 0.35), (-0.60, 0.63), (-0.44, 0.56)),
    ("late_follow_through", "MF-EF", (-2.98, 0.46), (-5.07, 0.89), (0.45, 0.12),
     (1.64, 0.35), (-0.49, 0.64), (-0.30, 0.14)),
)
# fmt: on
_LIM_KEYS = (
    "compression_avg",
    "compression_peak",
    "ap_shear_min",
    "ap_shear_max",
    "ml_shear_min",
    "ml_shear_max",
)


def test_lim_table_i_l4l5_loads_from_full_text() -> None:
    """#12737: Lim 2012 Table I phase loads, read from the full-text PDF."""
    block = _extraction_block("G2_L4L5_loads_table_I")
    assert block["source_id"] == "lim2012"
    assert block["verified_from_primary"] is True
    assert block["access_channel"] == "primary_pdf_text"
    assert block["unit"] == "BW"
    assert "Table I" in block["locator"] and "p. 207" in block["locator"]
    assert block["sign_convention"] == {
        "compression": -1,
        "ap_shear_forward": 1,
        "ml_shear_right": 1,
    }
    expected = []
    for phase, events, *cells in _LIM_TABLE_I:
        row = {"phase": phase, "events": events}
        row.update({k: list(c) for k, c in zip(_LIM_KEYS, cells, strict=True)})
        expected.append(row)
    assert block["rows"] == expected


def test_lim_abstract_block_is_kept_for_its_context_bands() -> None:
    """The abstract block stays: ``spine_golf_context_bands.json`` cites it."""
    block = _extraction_block("G2_L4L5_loads_abstract")
    assert block["access_channel"] == "primary_abstract"
    assert [r["quantity"] for r in block["rows"]] == [
        "peak_compression",
        "peak_anterior_shear",
        "peak_medial_shear",
    ]
