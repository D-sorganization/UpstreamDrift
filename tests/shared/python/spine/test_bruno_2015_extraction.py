"""Bruno 2015 Supplemental Table 2 extract (#12737).

Locks the per-joint ratios transcribed into
``docs/research/segmental_spine/bruno_2015_extraction.md``. Fujii, Pearcy,
and Wilke rows stay in ``data_extraction.md`` and are not read here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[4]
EXTRACT = REPO / "docs" / "research" / "segmental_spine" / "bruno_2015_extraction.md"

# Primary supplement, Supplementary_Material_BIO-14-1531Tab1-4.pdf page 2,
# running footer page 50. Columns left to right on that page.
# (level, axial_rotation, lateral_bending, flexion_extension)
PRIMARY_ROWS: tuple[tuple[str, float, float, float], ...] = (
    ("T1/T2", 0.046, 0.057, 0.053),
    ("T2/T3", 0.062, 0.053, 0.053),
    ("T3/T4", 0.054, 0.057, 0.053),
    ("T4/T5", 0.062, 0.037, 0.053),
    ("T5/T6", 0.070, 0.033, 0.053),
    ("T6/T7", 0.074, 0.045, 0.066),
    ("T7/T8", 0.089, 0.070, 0.079),
    ("T8/T9", 0.097, 0.053, 0.079),
    ("T9/T10", 0.105, 0.066, 0.079),
    ("T10/T11", 0.101, 0.074, 0.118),
    ("T11/T12", 0.050, 0.094, 0.158),
    ("T12/L1", 0.019, 0.090, 0.158),
    ("L1/L2", 0.029, 0.051, 0.300),
    ("L2/L3", 0.031, 0.068, 0.247),
    ("L3/L4", 0.038, 0.066, 0.211),
    ("L4/L5", 0.038, 0.049, 0.147),
    ("L5/S1", 0.036, 0.037, 0.068),
)


def _text() -> str:
    return EXTRACT.read_text(encoding="utf-8")


def _block() -> dict:
    text = _text()
    for raw in re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL):
        block = json.loads(raw)
        if block.get("table_id") == "B2_per_joint_coupling_supplemental_table_2":
            return block
    raise AssertionError("no JSON block for Supplemental Table 2")


def test_bruno_supplement_extract_exists() -> None:
    """The Bruno 2015 supplement slice has its own extract file."""
    assert EXTRACT.is_file(), EXTRACT


def test_citation_doi_table_page_units_and_verification_flag() -> None:
    """Citation, DOI, table, page, units, and verified_from_primary are present."""
    text = _text()
    assert "Alexander G. Bruno" in text
    assert "Mary L. Bouxsein" in text
    assert "Dennis E. Anderson" in text
    assert "10.1115/1.4030408" in text
    assert "Supplemental Table 2" in text
    assert "page 50" in text
    assert "dimensionless ratio" in text
    assert "verified_from_primary: true" in text
    assert "verified_from_primary: false" not in text


def test_transcribed_rows_match_primary_supplement_table() -> None:
    """Each printed ratio is the primary-page value for that level and axis."""
    block = _block()
    assert block["source_id"] == "bruno2015"
    assert block["verified_from_primary"] is True
    assert block["unit"] == "dimensionless ratio"
    rows = block["rows"]
    assert len(rows) == len(PRIMARY_ROWS)
    for expected, row in zip(PRIMARY_ROWS, rows, strict=True):
        level, axial, lateral, flexion = expected
        assert row["level"] == level
        assert row["axial_rotation"] == axial
        assert row["lateral_bending"] == lateral
        assert row["flexion_extension"] == flexion
