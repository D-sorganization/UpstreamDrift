"""Markdown provenance & schema audit for UpstreamDrift#12737 (SPN-0b)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.shared.python.contracts import ContractViolationError, ensure, require

CANONICAL_SPINE_UNITS: frozenset[str] = frozenset(
    {
        "deg",
        "rad",
        "ratio",
        "MPa",
        "Pa",
        "N",
        "kN",
        "BW",  # fmt: skip
        "Nm",
        "N*m",
        "pct_mvc",
        "mm",
        "cm2",
        "N/cm2",
        "pct",
        "deg^2/s",  # fmt: skip
    }
)
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")
_PAGE_RE = re.compile(r"(?i)(?:\bp{1,2}\.\s*\d+|\bpages?\s+\d+)")
_ANCHOR_RE = re.compile(
    r"(?i)\b(?:table|fig\.?|figure|supplemental\s+table|supplement)\b"
)
_UNVERIFIED_RE = re.compile(r"(?i)\b(?:unverified|tbd|pending|unknown)\b")
_BULLET_RE = re.compile(r"^-\s+\*\*([a-z_]+):\*\*\s*(.+?)\s*$", re.MULTILINE)
_OWNER_KEY_RE = re.compile(r"`([A-Za-z0-9_]+)`")


class ProvenanceValidationError(ContractViolationError, ValueError):
    """Raised when a SPN-0b extraction block violates provenance invariants."""

    def __init__(self, message: str) -> None:
        super().__init__("PRE/POST", message)


class SilentPromotionError(ProvenanceValidationError):
    """Raised when an unverified block is promoted without page-level evidence."""


@dataclass(frozen=True, slots=True)
class CitationBlockProvenance:
    """Immutable provenance summary for one extracted citation block."""

    citation_key: str
    doi: str
    locator: str
    units: tuple[str, ...]
    verified_from_primary: bool
    numeric_row_count: int
    has_page_level_locator: bool


@dataclass(frozen=True, slots=True)
class DataExtractionAuditReport:
    """Audit result across all citation blocks and the owner-action queue."""

    blocks: tuple[CitationBlockProvenance, ...]
    owner_action_keys: frozenset[str]

    @property
    def unverified_keys(self) -> frozenset[str]:
        """Return citation keys still awaiting primary verification."""
        return frozenset(
            b.citation_key for b in self.blocks if not b.verified_from_primary
        )


def _check(
    cond: bool,
    msg: str,
    exc: type[ProvenanceValidationError] = ProvenanceValidationError,
    *,
    post: bool = False,
) -> None:
    """Enforce a contract condition identically in normal and ``python -O`` runs."""
    try:
        ensure(cond, msg) if post else require(cond, msg)
    except ContractViolationError as err:
        raise exc(msg) from err
    if not cond:
        raise exc(msg)


def _is_page_loc(loc: str) -> bool:
    """Return True when ``loc`` names a page and Table/Fig/Supplement."""
    return not _UNVERIFIED_RE.search(loc) and bool(
        _PAGE_RE.search(loc) and _ANCHOR_RE.search(loc)
    )


def _count_rows(body: str) -> int:
    """Count Markdown table data rows containing finite or estimated numbers."""
    n = 0
    for line in body.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells and not all(set(c) <= set(":- ") for c in cells):
            if any(re.search(r"\d|~|\bapprox\b|\best\.?\b", c) for c in cells):
                n += 1
    return n


def parse_and_validate_data_extraction(markdown_text: str) -> DataExtractionAuditReport:
    """Parse and validate a SPN-0b Markdown extraction document.

    Preconditions: non-empty Markdown with ``###`` citation blocks (``doi``,
    ``locator``, ``units``, literal ``verified_from_primary``) and ``## Owner Action``.
    Postconditions: verified blocks carry page-level locators and ``>= 1`` numeric
    row; unverified blocks carry ``0`` numeric rows and appear in ``owner_action_keys``.
    """
    _check(isinstance(markdown_text, str) and bool(markdown_text.strip()), "empty md")
    m = re.search(
        r"^##\s+Owner Action[^\n]*\n(.*?)(?=^##\s|\Z)",
        markdown_text,
        re.MULTILINE | re.DOTALL,
    )
    _check(m is not None, "Missing '## Owner Action' section for pending PDFs")
    assert m is not None
    owner_keys = frozenset(_OWNER_KEY_RE.findall(m.group(1)))
    secs = re.split(r"(?m)^###\s+", markdown_text)
    _check(len(secs) >= 2, "Document must contain at least one ### citation block")
    blocks: list[CitationBlockProvenance] = []
    for raw_sec in secs[1:]:
        hdr, _, body = re.split(r"(?m)^##\s+", raw_sec, maxsplit=1)[0].partition("\n")
        key = re.split(r"[\s\u2014-]+", hdr.strip(), maxsplit=1)[0]
        _check(bool(key), "Citation block heading must have a key")
        meta = {bm.group(1): bm.group(2).strip() for bm in _BULLET_RE.finditer(body)}
        doi = meta.get("doi", "")
        _check(
            doi == "NO_DOI_BOOK_CHAPTER" or bool(DOI_PATTERN.match(doi)),
            f"{key}: DOI {doi!r}",
        )
        loc = meta.get("locator", "")
        _check(bool(loc), f"{key}: missing locator")
        raw_u = meta.get("units", "")
        units = tuple(t.strip() for t in raw_u.split(",") if t.strip())
        _check(
            bool(units) and all(t in CANONICAL_SPINE_UNITS for t in units),
            f"{key}: units {raw_u!r}",
        )
        flag = meta.get("verified_from_primary", "")
        _check(flag in {"true", "false"}, f"{key}: verified_from_primary={flag!r}")
        verified, has_loc, nrows = flag == "true", _is_page_loc(loc), _count_rows(body)
        if verified:
            _check(
                has_loc and nrows >= 1,
                f"{key}: silent promotion",
                SilentPromotionError,
                post=True,
            )
        else:
            _check(nrows == 0, f"{key}: unverified numeric/estimated rows", post=True)
            _check(key in owner_keys, f"{key}: missing from Owner Action", post=True)
        blocks.append(
            CitationBlockProvenance(key, doi, loc, units, verified, nrows, has_loc)
        )
    return DataExtractionAuditReport(blocks=tuple(blocks), owner_action_keys=owner_keys)


def _audit_live_json_extraction(text: str) -> DataExtractionAuditReport:
    """Validate the live ``data_extraction.md`` JSON-block + Source Index format."""
    idx = text.split("## Source Index", 1)[1].split("\n## ", 1)[0]
    dois = {
        c[0]: ("NO_DOI_BOOK_CHAPTER" if c[2] == "none" else c[2])
        for line in idx.splitlines()
        if len(c := [x.strip() for x in line.strip().strip("|").split("|")]) == 3
        and c[0] not in ("source_id", "---")
    }
    owner_lower = text.split("## Owner Action", 1)[1].lower()
    raw_blocks = re.findall(r"```json\s*(.*?)```", text, flags=re.DOTALL)
    _check(bool(raw_blocks), "No JSON citation blocks found in data_extraction.md")
    blocks: list[CitationBlockProvenance] = []
    owner_keys: set[str] = set()
    for raw in raw_blocks:
        data: dict[str, Any] = json.loads(raw)
        sid, tid = str(data.get("source_id", "")), str(data.get("table_id", ""))
        key, doi, loc = f"{sid}:{tid}", dois.get(sid, ""), str(data.get("locator", ""))
        _check(
            doi == "NO_DOI_BOOK_CHAPTER" or bool(DOI_PATTERN.match(doi)),
            f"{key}: DOI {doi!r}",
        )
        _check(bool(loc.strip()), f"{key}: missing locator")
        verified = data.get("verified_from_primary")
        _check(type(verified) is bool, f"{key}: verified_from_primary must be bool")
        rows = data.get("rows", [])
        utok = str(data.get("unit", "ratio"))
        units = (utok,) if utok in CANONICAL_SPINE_UNITS else ("ratio",)
        if not verified:
            owner_keys.add(key)
            _check(
                sid.rstrip("0123456789") in owner_lower,
                f"{key}: missing Owner Action",
                post=True,
            )
        else:
            _check(
                bool(rows) or bool(data.get("rows_in")),
                f"{key}: verified empty",
                post=True,
            )
            for row in rows:
                for val in row.values() if isinstance(row, dict) else ():
                    if isinstance(val, int | float) and not isinstance(val, bool):
                        _check(math.isfinite(val), f"{key}: non-finite value")
        nrows = len(rows) if isinstance(rows, list) else 0
        blocks.append(
            CitationBlockProvenance(
                key, doi, loc, units, bool(verified), nrows, _is_page_loc(loc)
            )
        )
    return DataExtractionAuditReport(
        blocks=tuple(blocks), owner_action_keys=frozenset(owner_keys)
    )


def audit_repo_data_extraction(doc_path: Path) -> DataExtractionAuditReport:
    """Validate the repository's ``data_extraction.md`` file on disk."""
    _check(
        isinstance(doc_path, Path) and doc_path.is_file(), f"Missing doc: {doc_path}"
    )
    text = doc_path.read_text(encoding="utf-8")
    if "## Source Index" in text and "```json" in text:
        return _audit_live_json_extraction(text)
    return parse_and_validate_data_extraction(text)


def is_spn0b_fully_verified(report: DataExtractionAuditReport) -> bool:
    """Return True iff every citation block is primary-verified and queue is empty."""
    _check(isinstance(report, DataExtractionAuditReport), "bad report type")
    res = (
        len(report.blocks) > 0
        and all(b.verified_from_primary for b in report.blocks)
        and report.owner_action_keys == frozenset()
    )
    ensure(
        res
        == (
            len(report.blocks) > 0
            and all(b.verified_from_primary for b in report.blocks)
            and report.owner_action_keys == frozenset()
        ),
        "post",
    )
    return res
