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


def test_bruno_b2_supplement_is_explicitly_unverified_with_empty_rows() -> None:
    """#12737: Bruno Supplemental Table 2 stays unverified until owner supplies PDF."""
    block = _extraction_block("B2_per_joint_coupling_supplemental_table_2")
    assert block["source_id"] == "bruno2015"
    assert block["verified_from_primary"] is False
    assert block["rows"] == []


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

    A ``verified_from_primary: true`` block must hold rows and must have been
    read through a primary channel; an empty block must say it was not read.
    """
    blocks = _extraction_blocks()
    assert blocks, "no JSON blocks found"
    for block in blocks:
        tid = block["table_id"]
        assert isinstance(block.get("locator"), str) and block["locator"].strip(), tid
        channel = block.get("access_channel")
        assert channel in ACCESS_CHANNELS | UNREAD_CHANNELS, (tid, channel)
        if block["verified_from_primary"]:
            assert block["rows"], f"{tid}: verified block with empty rows"
            assert channel in PRIMARY_CHANNELS, f"{tid}: verified via {channel}"
        if not block["rows"]:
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
