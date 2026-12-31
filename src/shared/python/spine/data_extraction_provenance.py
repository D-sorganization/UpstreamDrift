"""Markdown provenance & schema audit for UpstreamDrift#12737 (SPN-0b).

This module establishes document-internal consistency of *declared*
provenance. It is not independent extraction verification: every count and
flag below is parsed out of the Markdown or JSON text of the extraction
document (or of a sibling file it delegates rows to), so none of it can
confirm that a number was read correctly from the primary publication. The
following three labels are part of the contract, not caveats:

- An omitted ``unit`` remains missing: no dimensionless value is inferred.
  The omission is recorded per block as ``units_assumed``, listed in
  ``DataExtractionAuditReport.assumed_unit_keys`` and warned about at the
  point it is found.
- An Owner Action link is tiered. ``exact_key`` (the backticked source or
  citation key) is the strong tier; ``author_year`` (author and year as whole
  words in prose) is a weaker tier and is never reported as an exact-key link.
  The ledger ``owner_action_keys`` records the citation key of every unverified
  block whatever its tier, so the tier is the only distinction the report draws
  there. The tier is named on the block and in the report.
- ``DataExtractionAuditReport.independent_extraction_verification`` is always
  False, so a caller cannot read a passing verdict as source-level proof.
"""

from __future__ import annotations

import json
import math
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, cast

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
        "BW",
        "Nm",
        "N*m",
        "pct_mvc",
        "mm",
        "cm2",
        "N/cm2",
        "pct",
        "deg^2/s",
    }
)
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+\Z")
_NO_DOI_ALLOWED: frozenset[str] = frozenset({"hosea1990", "sugaya1999"})
_REQUIRED_SPN0B_SOURCES: frozenset[str] = frozenset(
    {
        "bruno2015",
        "pearcy1984",
        "fujii2007",
        "wilke1999",
        "hosea1990",
        "lim2012",
        "sugaya1999",
    }
)
_JSON_BLOCK_KEYS: frozenset[str] = frozenset(
    {
        "source_id",
        "table_id",
        "doi",
        "locator",
        "unit",
        "access_channel",
        "verified_from_primary",
        "rows",
        "rows_in",
        "n",
        "pages",
        "page_leaf",
        "sign_convention",
    }
)
_JSON_FENCE_RE = re.compile(
    r"(?i)(?:```|~~~)[ \t]*json[^\r\n]*\r?\n(.*?)(?:```|~~~|\Z)", re.DOTALL
)
_PAGES_RE = re.compile(r"^(?:pp?\.?\s*)?(\d+)(?:\s*-\s*(\d+))?$", re.IGNORECASE)
_MAX_SAFE_INT = 2**53
_PAGE_RE = re.compile(r"(?i)(?:\bp{1,2}\.\s*\d+|\bpages?\s+\d+)")
_PAGE_NUM_RE = re.compile(
    r"(?i)\b(?:p{1,2}\.|pages?)\s*(\d+)(?:\s*[-\u2010-\u2014]\s*(\d+))?"
)
_TOKEN_TAIL_RE = re.compile(r"[\W_]+")
_ESTIMATE_RE = re.compile(r"\d|~|\bapprox\b|\best\.?\b")
# A punctuation run after an anchor word still forms a compound word when a
# letter follows it, even with digits, underscores or further punctuation
# intervening ("table-_tennis", "table-2tennis"); a digit identifier with at
# most a single-letter panel suffix ("Table-2", "Table-2a") stays an anchor.
# A dash run followed by whitespace and then a letter is the same compound
# with the space inserted ("table- tennis", "results- based hearsay"); the
# whitespace form is limited to dash runs so ordinary separators such as
# "Table, pp. 4" stay accepted. Whitespace may also precede the dash or a
# slash ("table -tennis", "table/ tennis"): the digit-identifier forms
# ("Table-2", "Table -2", "Table - 2") carry no letter run and stay anchors.
# The Unicode minus (U+2212) counts as a dash in the spaced forms too
# ("table \u2212 tennis"); its spaced digit identifiers stay anchors.
# The same compound reading applies to any spaced separator run - a
# punctuation/underscore run after whitespace ("table _ tennis",
# "table . tennis", "table \u2215 tennis") - and to a punctuation run
# attached to the anchor word but spaced from the following word
# ("table\u2215 tennis"), except that a following page token stays a
# separator ("Table, p. 4", "Table, pp. 4-5") and a comma stays the
# ordinary appositive separator it is in "Main text, model description".
# A spaced digit run with
# a letter run attached ("table 2tennis") is likewise a compound, while
# a digit identifier with at most a single-letter panel suffix
# ("Table 2", "Table 2a") stays an anchor. A separator run between that
# digit run (and its optional panel letter) and a following letter run is
# the same compound ("table 2-tennis", "table 2 - tennis"); a comma or a
# space still separates ("Table 2, p. 4", "Table 2 (full text), p. 4").
_COMPOUND_TAIL_RE = (
    r"[^\w\s]+(?:(?:[^\w\s]|\d|_)*[^\W\d_]{2,}|[^\W\d_])"
    r"|[^\w\s]*[-‐-―\u2212][^\w\s]*\s+"
    r"(?:(?:[^\w\s]|\d|_)*[^\W\d_]{2,}|[^\W\d_])"
    r"|\s+[^\w\s]*[-‐-―\u2212][^\w\s]*\s*"
    r"(?:(?:[^\w\s]|\d|_)*[^\W\d_]{2,}|[^\W\d_])"
    r"|\s*[^\w\s]*/[^\w\s]*\s*"
    r"(?:(?:[^\w\s]|\d|_)*[^\W\d_]{2,}|[^\W\d_])"
    r"|\s+(?:[^\w\s]|_)+\s*"
    r"(?:(?:[^\w\s]|\d|_)*[^\W\d_]{2,}|[^\W\d_])"
    r"|[^\w\s,]+\s+(?!p{1,2}\.\s*\d|pages?\s+\d)"
    r"(?:(?:[^\w\s]|\d|_)*[^\W\d_]{2,}|[^\W\d_])"
    r"|\s+\d+[^\W\d_]{2,}"
    r"|\s+\d+[^\W\d_]?(?:[^\w\s,]|_)+\s*[^\W\d_]{2,}"
    r"|\s+\d+[^\W\d_]?\s+[-‐-―\u2212][^\w\s,]*\s*[^\W\d_]{2,}"
)
_ANCHOR_RE = re.compile(
    r"(?i)\b(?:table|figure|supplemental\s+table|supplement)"
    r"(?![\w]|" + _COMPOUND_TAIL_RE + r")"
    r"|\bfigs?\.(?![^\W\d_])|\bfig(?![\w.]|" + _COMPOUND_TAIL_RE + r")"
)
_UNVERIFIED_RE = re.compile(r"(?i)\b(?:unverified|tbd|pending|unknown)\b")
_SECTION_ANCHOR_RE = re.compile(
    r"(?i)(?:\b(?:main\s+texts?|sections?|results?|abstracts?|tables?|figures?|supplements?)"
    r"(?![\w]|" + _COMPOUND_TAIL_RE + r")|\bfigs?\.(?![^\W\d_]))"
)
_PRIMARY_TEXT_CHANNELS: frozenset[str] = frozenset(
    {"primary_html_full_text", "primary_abstract"}
)
_ALLOWED_ACCESS_CHANNELS: frozenset[str] = frozenset(
    {
        "primary_pdf_text",
        "primary_html_full_text",
        "primary_abstract",
        "secondary",
        "not_accessed",
    }
)
_BULLET_RE = re.compile(r"^-\s+\*\*([a-z_]+):\*\*\s*(.+?)\s*$", re.MULTILINE)
# Backticked ledger tokens may be a bare ``source_id`` or a full
# ``source_id:table_id`` citation key; both are exact keys, which is what the
# strong Owner Action tier requires.
_OWNER_KEY_RE = re.compile(r"`([A-Za-z0-9_:]+)`")

#: Strong Owner Action tier: an item carries the backticked source or
#: citation key verbatim.
OWNER_ACTION_EXACT_KEY = "exact_key"
#: Weak Owner Action tier: author and year appear as whole words in prose,
#: which any text mentioning "Lim ... 2012" also satisfies.
OWNER_ACTION_AUTHOR_YEAR = "author_year"
OWNER_ACTION_MATCH_TIERS: frozenset[str] = frozenset(
    {OWNER_ACTION_EXACT_KEY, OWNER_ACTION_AUTHOR_YEAR}
)


class ProvenanceAssumptionWarning(UserWarning):
    """Emitted where the audit substitutes a declared value it was not given."""


class ProvenanceValidationError(ContractViolationError, ValueError):
    """Raised when a SPN-0b extraction block violates provenance invariants."""

    def __init__(self, message: str) -> None:
        super().__init__("PRE/POST", message)


class SilentPromotionError(ProvenanceValidationError):
    """Raised when an unverified block is promoted without page-level evidence."""


@dataclass(frozen=True, slots=True)
class CitationBlockProvenance:
    """Immutable provenance summary for one extracted citation block.

    ``numeric_row_count`` and ``has_page_level_locator`` are derived from the
    document's own text (a delegated ``rows_in`` sibling is also parsed text),
    so they describe what the document records, not whether the numbers were
    read correctly from the primary source. ``units_assumed`` is True when the
    block omitted ``unit``; ``units`` then stays empty.
    ``owner_action_match`` names the tier of the Owner Action link for an
    unverified block and is None for a verified one.
    """

    citation_key: str
    doi: str
    locator: str
    units: tuple[str, ...]
    verified_from_primary: bool
    numeric_row_count: int
    has_page_level_locator: bool
    units_assumed: bool = False
    owner_action_match: str | None = None
    access_channel: str = "primary_pdf_text"


@dataclass(frozen=True, slots=True)
class DataExtractionAuditReport:
    """Audit result across all citation blocks and the owner-action queue.

    ``owner_action_keys`` is the pending-source ledger: it holds the citation
    key of every unverified block, whatever its Owner Action tier, so the tier
    is the only distinction between an exact-key and an author-plus-year link.
    How strongly each entry is *linked* to an Owner Action item is reported by
    tier below.
    """

    blocks: tuple[CitationBlockProvenance, ...]
    owner_action_keys: frozenset[str]

    @property
    def unverified_keys(self) -> frozenset[str]:
        """Return citation keys still awaiting primary verification."""
        return frozenset(
            b.citation_key for b in self.blocks if not b.verified_from_primary
        )

    @property
    def assumed_unit_keys(self) -> frozenset[str]:
        """Citation keys whose unit was assumed, not declared, by the block."""
        return frozenset(b.citation_key for b in self.blocks if b.units_assumed)

    @property
    def exact_owner_action_keys(self) -> frozenset[str]:
        """Citation keys whose Owner Action item names the exact key."""
        return frozenset(
            b.citation_key
            for b in self.blocks
            if b.owner_action_match == OWNER_ACTION_EXACT_KEY
        )

    @property
    def author_year_owner_action_keys(self) -> frozenset[str]:
        """Citation keys linked only by the weaker author-plus-year tier."""
        return frozenset(
            b.citation_key
            for b in self.blocks
            if b.owner_action_match == OWNER_ACTION_AUTHOR_YEAR
        )

    @property
    def independent_extraction_verification(self) -> bool:
        """Always False: no primary source is re-read here.

        Row counts and locator flags are parsed from the document, so they
        provide schema and internal-consistency evidence only; a passing
        ``is_spn0b_fully_verified`` verdict never proves a value was
        extracted correctly from the publication.
        """
        return False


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


def _is_valid_doi(doi: object, source_id: str) -> bool:
    """Return True when ``doi`` matches DOI syntax or allowed book chapters."""
    if not isinstance(doi, str):
        return False
    return (
        doi == "NO_DOI_BOOK_CHAPTER" and source_id.lower() in _NO_DOI_ALLOWED
    ) or bool(DOI_PATTERN.match(doi))


def _is_page_loc(loc: str) -> bool:
    """Return True when ``loc`` names a real page and Table/Fig/Supplement."""
    if _UNVERIFIED_RE.search(loc) or not (
        _PAGE_RE.search(loc) and _ANCHOR_RE.search(loc)
    ):
        return False
    # A bibliographic "p. 0" is not page-level evidence (audit P1-3), and
    # neither is a page number outside the exact float64 range, a reversed
    # range ("pp. 300-10", also with en/em dashes), or a range ending at
    # zero ("pp. 4-0"). Digit
    # length is checked before int() so absurd tokens fail closed here
    # instead of tripping the interpreter's int-conversion limit.
    matches = list(_PAGE_NUM_RE.finditer(loc))
    if not matches:
        return False
    for match in matches:
        # A decimal page token ("p. 4.5" / "p. 4,5") is not an integer
        # printed page; the regex captures only its integer head, so reject
        # any attached token continuation at the match end: an alphanumeric
        # character (``p. 4a5``, ``p. 4e``), or any run of non-alphanumeric
        # characters (punctuation, ASCII or Unicode space) immediately
        # followed by a digit (``p. 4%5``, ``p. 4 5``, ``p. 4\xa05``). Only
        # an intervening word or the end of the locator terminates the
        # token, which is why the rule is positive instead of a separator
        # blocklist. Page digits must be ASCII: ``\d``/``int()`` also
        # accept non-ASCII decimal digits, which never appear in a
        # printed locator.
        rest = loc[match.end() :]
        if rest and rest[0].isalnum():
            return False
        tail = _TOKEN_TAIL_RE.match(rest)
        if tail is not None and tail.end() < len(rest) and rest[tail.end()].isdigit():
            return False
        start_s, end_s = match.groups()
        if not start_s.isascii() or (end_s is not None and not end_s.isascii()):
            return False
        if len(start_s) > 20 or (end_s and len(end_s) > 20):
            return False
        start = int(start_s)
        end = int(end_s) if end_s else start
        if not (
            1 <= start <= _MAX_SAFE_INT and 1 <= end <= _MAX_SAFE_INT and start <= end
        ):
            return False
    return True


def _is_separator_cells(cells: list[str]) -> bool:
    return bool(cells) and all(set(c) <= set(":- ") for c in cells)


def _followed_by_separator(lines: list[str], index: int) -> bool:
    """Return True when the next non-blank line after ``index`` is a separator."""
    for later in lines[index + 1 :]:
        stripped = later.strip()
        if not stripped:
            continue
        if not stripped.startswith("|"):
            return False
        return _is_separator_cells([c.strip() for c in stripped.strip("|").split("|")])
    return False


def _iter_markdown_table_rows(body: str) -> Iterator[list[str]]:
    """Yield data-row cell lists from Markdown tables, skipping headers/separators."""
    lines = body.splitlines()
    for index, line in enumerate(lines):
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if not cells or _is_separator_cells(cells):
            continue
        if _followed_by_separator(lines, index):
            continue
        yield cells


def _count_rows(body: str) -> int:
    """Count Markdown table data rows containing finite or estimated numbers."""
    return sum(
        1
        for cells in _iter_markdown_table_rows(body)
        if any(_ESTIMATE_RE.search(c) for c in cells)
    )


def _prose_outside_meta(body: str) -> str:
    """Return block prose with meta bullets and pipe-table lines removed."""
    without_meta = _BULLET_RE.sub("", body)
    return "\n".join(
        line for line in without_meta.splitlines() if not line.lstrip().startswith("|")
    )


def _has_verified_locator(loc: str, access_channel: str) -> bool:
    """Return True when a verified block cites a page or a concrete anchor."""
    if _UNVERIFIED_RE.search(loc):
        return False
    if access_channel == "primary_pdf_text":
        return _is_page_loc(loc)
    if access_channel not in _PRIMARY_TEXT_CHANNELS:
        return False
    return _is_page_loc(loc) or bool(_SECTION_ANCHOR_RE.search(loc))


def _iter_numbers(value: Any) -> Iterator[int | float]:
    """Yield every numeric leaf of a parsed JSON row, skipping booleans."""
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_numbers(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _iter_numbers(item)


_NUMERIC_CELL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _count_finite_numeric_table_rows(body: str) -> int:
    """Count Markdown table data rows holding a finite numeric cell."""
    n = 0
    for cells in _iter_markdown_table_rows(body):
        for cell in cells:
            if _NUMERIC_CELL_RE.match(cell):
                try:
                    value = float(cell)
                except ValueError:
                    continue
                if math.isfinite(value):
                    n += 1
                    break
    return n


def _has_finite_numeric_table_cell(body: str) -> bool:
    """Return True when a Markdown table cell holds a finite number."""
    return _count_finite_numeric_table_rows(body) > 0


def _check_row_leaf_types(value: Any, key: str) -> None:
    """Reject bool and numeric-string leaves inside JSON ``rows``."""
    if isinstance(value, bool):
        raise ProvenanceValidationError(f"{key}: bool leaf in rows is not a value")
    if isinstance(value, str):
        _check(
            _NUMERIC_CELL_RE.match(value.strip()) is None,
            f"{key}: numeric string leaf in rows must be a JSON number",
        )
        return
    if isinstance(value, dict):
        for item in value.values():
            _check_row_leaf_types(item, key)
    elif isinstance(value, list | tuple):
        for item in value:
            _check_row_leaf_types(item, key)


def _author_token(source_id: str) -> str:
    """Return the leading alphabetic author token of a ``source_id``."""
    match = re.match(r"[A-Za-z]+", source_id)
    return match.group(0).lower() if match else ""


def _rows_in_numeric_count(
    name: object,
    base_dir: Path | None,
    key: str,
    source_id: str,
    doc_path: Path | None,
) -> int:
    """Count numeric table rows in the confined sibling file named by ``rows_in``.

    The sibling-identity link is the weak author-token tier (a mention of the
    source author's leading name), and the count is parsed from that file's
    Markdown table text, so this is delegation bookkeeping, not proof that the
    sibling transcribed the primary source correctly.
    """
    if not isinstance(name, str) or not name.strip():
        return 0
    _check("\x00" not in name, f"{key}: rows_in {name!r} is not a valid path")
    _check(name == name.strip(), f"{key}: rows_in {name!r} is not an exact path")
    if base_dir is None:
        raise ProvenanceValidationError(f"{key}: rows_in {name!r} cannot be verified")
    root = base_dir.resolve()
    rel = Path(name)
    target = (root / rel).resolve()
    _check(
        not rel.is_absolute() and target.is_relative_to(root),
        f"{key}: rows_in {name!r} escapes the document directory",
    )
    _check(target.is_file(), f"{key}: rows_in {name!r} does not exist")
    if doc_path is not None:
        try:
            same_document = os.path.samefile(target, doc_path)
        except OSError as exc:
            raise ProvenanceValidationError(
                f"{key}: rows_in {name!r} identity cannot be verified"
            ) from exc
        _check(
            not same_document,
            f"{key}: rows_in {name!r} must not reference the audited document",
        )
    try:
        body = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProvenanceValidationError(f"{key}: rows_in {name!r} unreadable") from exc
    token = _author_token(source_id)
    mention = (
        re.search(rf"\b{re.escape(token)}\b", body, re.IGNORECASE)
        if len(token) >= 2
        else None
    )
    _check(
        mention is not None,
        f"{key}: rows_in {name!r} does not name source {source_id!r}",
    )
    count = _count_finite_numeric_table_rows(
        body[mention.start() :] if mention is not None else ""
    )
    _check(count > 0, f"{key}: rows_in {name!r} carries no numbers")
    return count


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
    if m is None:
        _check(False, "Missing '## Owner Action' section for pending PDFs")
        raise ProvenanceValidationError("Missing '## Owner Action' section")
    owner_keys = frozenset(_OWNER_KEY_RE.findall(m.group(1)))
    secs = re.split(r"(?m)^###\s+", markdown_text)
    _check(len(secs) >= 2, "Document must contain at least one ### citation block")
    blocks: list[CitationBlockProvenance] = []
    seen_keys: set[str] = set()
    for raw_sec in secs[1:]:
        hdr, _, body = re.split(r"(?m)^##\s+", raw_sec, maxsplit=1)[0].partition("\n")
        key = re.split(r"[\s\u2014-]+", hdr.strip(), maxsplit=1)[0]
        _check(bool(key), "Citation block heading must have a key")
        _check(key not in seen_keys, f"duplicate citation heading {key}")
        seen_keys.add(key)
        meta: dict[str, str] = {}
        for bm in _BULLET_RE.finditer(body):
            _check(
                bm.group(1) not in meta,
                f"{key}: duplicate {bm.group(1)} bullet",
            )
            meta[bm.group(1)] = bm.group(2).strip()
        doi = meta.get("doi", "")
        _check(_is_valid_doi(doi, key), f"{key}: DOI {doi!r}")
        loc = meta.get("locator", "")
        _check(bool(loc), f"{key}: missing locator")
        raw_u = meta.get("units", "")
        units = tuple(t.strip() for t in raw_u.split(",") if t.strip())
        _check(
            bool(units)
            and len(set(units)) == len(units)
            and all(t in CANONICAL_SPINE_UNITS for t in units),
            f"{key}: units {raw_u!r}",
        )
        flag = meta.get("verified_from_primary", "")
        _check(flag in {"true", "false"}, f"{key}: verified_from_primary={flag!r}")
        verified, has_loc, nrows = flag == "true", _is_page_loc(loc), _count_rows(body)
        if verified:
            _check(
                has_loc and nrows >= 1 and _has_finite_numeric_table_cell(body),
                f"{key}: silent promotion",
                SilentPromotionError,
                post=True,
            )
        else:
            _check(nrows == 0, f"{key}: unverified numeric/estimated rows", post=True)
            # Audit P0-2(c): estimates embedded in bullet prose (not a pipe
            # table) must not slip past the numeric-row count unchecked.
            _check(
                _ESTIMATE_RE.search(_prose_outside_meta(body)) is None,
                f"{key}: unverified numeric/estimated prose",
                post=True,
            )
            _check(key in owner_keys, f"{key}: missing from Owner Action", post=True)
        blocks.append(
            CitationBlockProvenance(
                key,
                doi,
                loc,
                units,
                verified,
                nrows,
                has_loc,
                # The Markdown schema requires a units bullet, so no unit is
                # assumed on this path; the ledger check above demands the
                # backticked key, i.e. the strong tier only.
                units_assumed=False,
                owner_action_match=None if verified else OWNER_ACTION_EXACT_KEY,
            )
        )
    return DataExtractionAuditReport(blocks=tuple(blocks), owner_action_keys=owner_keys)


def _object_no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, rejecting duplicate keys instead of last-wins.

    Preconditions: ``pairs`` is the ``object_pairs_hook`` pair list.
    Postconditions: every key appears exactly once in the result.
    """
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ProvenanceValidationError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _parse_json_block(raw: str, block_index: int) -> dict[str, Any]:
    """Parse one ````json`` citation block, failing closed on malformed input."""

    def _reject_constant(value: str) -> Any:
        raise ValueError(f"non-RFC-8259 JSON constant {value!r}")

    try:
        parsed: Any = json.loads(
            raw,
            object_pairs_hook=_object_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except ProvenanceValidationError as err:
        raise ProvenanceValidationError(f"block {block_index}: {err}") from err
    except (json.JSONDecodeError, ValueError) as err:
        raise ProvenanceValidationError(
            f"block {block_index}: invalid JSON ({err})"
        ) from err
    except RecursionError as err:
        raise ProvenanceValidationError(
            f"block {block_index}: nesting too deep"
        ) from err
    _check(isinstance(parsed, dict), f"block {block_index}: JSON block must be object")
    return parsed


def _contains_null(value: Any) -> bool:
    """Return True when a parsed JSON value contains a ``null`` leaf."""
    if value is None:
        return True
    if isinstance(value, dict):
        return any(_contains_null(item) for item in value.values())
    if isinstance(value, list | tuple):
        return any(_contains_null(item) for item in value)
    return False


def _block_identity(data: dict[str, Any]) -> tuple[str, str]:
    """Validate a block's ids and key allowlist; return ``source_id`` and key."""
    sid_raw, tid_raw = data.get("source_id", ""), data.get("table_id", "")
    _check(isinstance(sid_raw, str), "source_id must be a string")
    _check(isinstance(tid_raw, str), "table_id must be a string")
    _check(bool(sid_raw.strip()), "source_id must be non-empty")
    _check(bool(tid_raw.strip()), "table_id must be non-empty")
    # Exact-token rule: identity segments are never silently stripped or
    # split on an embedded separator into a different citation_key.
    _check(
        sid_raw == sid_raw.strip() and ":" not in sid_raw,
        "source_id must be an exact unpadded token without ':'",
    )
    _check(
        tid_raw == tid_raw.strip() and ":" not in tid_raw,
        "table_id must be an exact unpadded token without ':'",
    )
    key = f"{sid_raw}:{tid_raw}"
    unknown_keys = sorted(set(data) - _JSON_BLOCK_KEYS)
    _check(not unknown_keys, f"{key}: unknown JSON key(s) {unknown_keys!r}")
    return sid_raw, key


def _block_doi(data: dict[str, Any], key: str, sid: str, dois: dict[str, str]) -> str:
    """Return the block's DOI and verify any inline ``doi`` agrees with it."""
    doi = dois.get(sid, "")
    _check(_is_valid_doi(doi, sid), f"{key}: DOI {doi!r}")
    if "doi" in data:
        inline_doi = data["doi"]
        _check(
            isinstance(inline_doi, str) and inline_doi == doi,
            f"{key}: inline DOI {inline_doi!r} does not match Source Index {doi!r}",
        )
    return doi


def _check_optional_block_meta(
    data: dict[str, Any], key: str, verified: bool, rows: list[Any]
) -> None:
    """Validate optional block metadata preconditions on a JSON block."""
    if "n" in data:
        sample_n = data["n"]
        _check(
            type(sample_n) is int and 1 <= sample_n <= _MAX_SAFE_INT,
            f"{key}: n must be a positive integer",
        )
    if "rows_in" in data:
        _check(
            verified and not rows,
            f"{key}: rows_in is only allowed on verified blocks with empty rows",
        )
    if "pages" in data:
        pages = data["pages"]
        pages_match = _PAGES_RE.match(pages) if isinstance(pages, str) else None
        page_nums = (
            [num for num in pages_match.groups() if num is not None]
            if pages_match is not None
            else []
        )
        valid_pages = (
            pages_match is not None
            and pages == pages.strip()
            and all(
                num.isascii() and len(num) <= 20 and 1 <= int(num) <= _MAX_SAFE_INT
                for num in page_nums
            )
            and (len(page_nums) < 2 or int(page_nums[0]) <= int(page_nums[1]))
        )
        _check(
            valid_pages,
            f"{key}: pages must be a page number or range (e.g. '197-211')",
        )
    if "page_leaf" in data and data["page_leaf"] is not None:
        leaf = data["page_leaf"]
        valid_leaf = (type(leaf) is int and 1 <= leaf <= _MAX_SAFE_INT) or (
            isinstance(leaf, str)
            and len(leaf) <= 20
            and leaf.isascii()
            and leaf.isdigit()
            and 1 <= int(leaf) <= _MAX_SAFE_INT
        )
        _check(valid_leaf, f"{key}: page_leaf must be a positive int, str, or null")
    if "sign_convention" in data:
        sc = data["sign_convention"]
        valid_sc = (
            isinstance(sc, dict)
            and bool(sc)
            and all(
                isinstance(k, str)
                and bool(k.strip())
                and k == k.strip()
                and type(v) is int
                and v in (-1, 1)
                for k, v in sc.items()
            )
        )
        _check(
            valid_sc,
            f"{key}: sign_convention must map non-empty keys to -1 or 1",
        )


def _block_units(data: dict[str, Any], key: str) -> tuple[tuple[str, ...], bool]:
    """Return the block's canonical units and whether the unit was assumed.

    Postconditions: the second element is True only when no unit was declared;
    no unit is inferred in that case.
    """
    if "unit" not in data:
        # Preserve omission as missing data. The marker and warning make it
        # visible, and the readiness verdict rejects the undeclared unit.
        warnings.warn(
            f"{key}: no 'unit' declared; unit remains missing and verification "
            "is not ready.",
            ProvenanceAssumptionWarning,
            stacklevel=4,
        )
        return (), True
    raw_unit = data.get("unit")
    _check(raw_unit is not None, f"{key}: unit must not be null")
    _check(isinstance(raw_unit, str), f"{key}: unit must be a string")
    # Exact match only: a whitespace-padded token is not canonical and
    # must fail closed rather than be silently stripped into one.
    utok = str(raw_unit)
    _check(utok in CANONICAL_SPINE_UNITS, f"{key}: non-canonical unit {utok!r}")
    return (utok,), False


def _owner_action_match(
    owner_items: list[str], source_id: str, citation_key: str
) -> str | None:
    """Return the strongest Owner Action link tier for a source, or None.

    Postconditions: ``OWNER_ACTION_EXACT_KEY`` only when an item carries the
    backticked ``source_id`` or ``citation_key`` verbatim,
    ``OWNER_ACTION_AUTHOR_YEAR`` only when the author and year both appear as
    whole words, and None otherwise. The weak tier is reported as weak and is
    never reported as an exact-key link; the ledger ``owner_action_keys``
    records the block's citation key whatever the tier.
    """
    backticked = {tok for item in owner_items for tok in _OWNER_KEY_RE.findall(item)}
    if source_id in backticked or citation_key in backticked:
        return OWNER_ACTION_EXACT_KEY
    name = _author_token(source_id)
    year_match = re.search(r"(?<!\d)(\d{4})$", source_id)
    year = year_match.group(1) if year_match else ""
    if len(name) < 2 or not year:
        return None
    author_re = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
    year_re = re.compile(rf"\b{re.escape(year)}\b")
    if any(author_re.search(item) and year_re.search(item) for item in owner_items):
        return OWNER_ACTION_AUTHOR_YEAR
    return None


def _require_finite_row_numbers(rows: list[Any], key: str) -> None:
    """Refuse bool/string leaves, non-finite values and inexact integers in rows."""
    try:
        _check_row_leaf_types(rows, key)
        numbers = [n for row in rows for n in _iter_numbers(row)]
    except RecursionError as err:
        raise ProvenanceValidationError(f"{key}: rows nesting too deep") from err
    try:
        all_finite = all(math.isfinite(n) for n in numbers)
    except OverflowError as err:
        raise ProvenanceValidationError(
            f"{key}: value outside finite float range"
        ) from err
    _check(
        all_finite,
        f"{key}: non-finite value",
        post=True,
    )
    _check(
        all(not isinstance(n, int) or abs(n) <= _MAX_SAFE_INT for n in numbers),
        f"{key}: integer value outside exact float64 range",
        post=True,
    )


def _require_row_mappings(rows: list[Any], key: str) -> None:
    """Require every JSON ``rows`` entry to be a non-empty object with keys."""
    _check(
        all(
            isinstance(row, dict)
            and bool(row)
            and all(isinstance(k, str) and bool(k.strip()) for k in row)
            for row in rows
        ),
        f"{key}: every rows entry must be a non-empty object with non-empty keys",
        post=True,
    )


def _audit_unverified_json_block(
    key: str,
    sid: str,
    channel: str,
    rows: list[Any],
    owner_items: list[str],
) -> str:
    """Validate secondary citation requirements and return the matching action."""
    _check(
        channel in _ALLOWED_ACCESS_CHANNELS,
        f"{key}: access_channel {channel!r} is not a documented value",
        post=True,
    )
    if rows:
        _check(
            channel == "secondary",
            f"{key}: unverified block carries rows without a secondary citation",
            post=True,
        )
        _check(
            not _contains_null(rows),
            f"{key}: secondary rows must not contain nulls",
            post=True,
        )
    else:
        _check(
            channel == "not_accessed",
            f"{key}: unverified block with no rows must use access_channel 'not_accessed'",
            post=True,
        )
    owner_match = _owner_action_match(owner_items, sid, key)
    _check(
        owner_match is not None,
        f"{key}: missing Owner Action",
        post=True,
    )
    return cast(str, owner_match)


def _audit_one_json_block(
    data: dict[str, Any],
    dois: dict[str, str],
    owner_items: list[str],
    base_dir: Path | None,
    doc_path: Path | None = None,
) -> tuple[CitationBlockProvenance, str | None]:
    """Validate one parsed JSON block; return its record and Owner Action key."""
    sid, key = _block_identity(data)
    loc = data.get("locator", "")
    _check(
        isinstance(loc, str) and bool(loc.strip()) and loc == loc.strip(),
        f"{key}: locator must be a non-empty unpadded str",
    )
    doi = _block_doi(data, key, sid, dois)
    verified = data.get("verified_from_primary")
    _check(type(verified) is bool, f"{key}: verified_from_primary must be bool")
    rows = data.get("rows")
    if not isinstance(rows, list):
        raise ProvenanceValidationError(f"{key}: rows must be a list")
    _require_row_mappings(rows, key)
    _check_optional_block_meta(data, key, bool(verified), rows)
    units, units_assumed = _block_units(data, key)
    channel = data.get("access_channel", "")
    _check(isinstance(channel, str), f"{key}: access_channel must be a string")
    _require_finite_row_numbers(rows, key)
    owner_key: str | None = None
    owner_match: str | None = None
    numeric_row_count = len(rows)
    if not verified:
        owner_key = key
        owner_match = _audit_unverified_json_block(key, sid, channel, rows, owner_items)
    else:
        _check(
            _has_verified_locator(loc, channel),
            f"{key}: silent promotion",
            SilentPromotionError,
        )
        _check(
            not _contains_null(rows),
            f"{key}: verified rows must not contain nulls",
            post=True,
        )
        if rows:
            _check(
                all(any(True for _ in _iter_numbers(row)) for row in rows),
                f"{key}: verified block without a finite numeric row",
                post=True,
            )
        else:
            numeric_row_count = _rows_in_numeric_count(
                data.get("rows_in"), base_dir, key, sid, doc_path
            )
            _check(
                numeric_row_count > 0,
                f"{key}: verified block without a finite numeric row",
                post=True,
            )
    return (
        CitationBlockProvenance(
            key,
            doi,
            loc,
            units,
            bool(verified),
            numeric_row_count,
            _is_page_loc(loc),
            units_assumed=units_assumed,
            owner_action_match=owner_match,
            access_channel=channel,
        ),
        owner_key,
    )


def _audit_live_json_extraction(
    text: str,
    base_dir: Path | None = None,
    doc_path: Path | None = None,
) -> DataExtractionAuditReport:
    """Validate the live ``data_extraction.md`` JSON-block + Source Index format."""
    _check(
        "## Source Index" in text,
        "Missing '## Source Index' section in data_extraction.md",
    )
    _check(
        "## Owner Action" in text,
        "Missing '## Owner Action' section in data_extraction.md",
    )
    idx = text.split("## Source Index", 1)[1].split("\n## ", 1)[0]
    dois: dict[str, str] = {}
    for cells in _iter_markdown_table_rows(idx):
        if cells[0] == "source_id":
            continue
        _check(
            len(cells) == 3, f"malformed Source Index row (expected 3 cells): {cells!r}"
        )
        _check(cells[0] not in dois, f"duplicate Source Index source_id {cells[0]!r}")
        dois[cells[0]] = "NO_DOI_BOOK_CHAPTER" if cells[2] == "none" else cells[2]
    owner_sec = text.split("## Owner Action", 1)[1].split("\n## ", 1)[0]
    owner_items = re.split(r"(?m)^\s*(?:\d+\.|[-*])\s+", owner_sec)[1:]
    raw_blocks = _JSON_FENCE_RE.findall(text)
    _check(bool(raw_blocks), "No JSON citation blocks found in data_extraction.md")
    blocks: list[CitationBlockProvenance] = []
    owner_keys: set[str] = set()
    seen_keys: set[str] = set()
    for block_index, raw in enumerate(raw_blocks, start=1):
        data = _parse_json_block(raw, block_index)
        block, owner_key = _audit_one_json_block(
            data, dois, owner_items, base_dir, doc_path
        )
        _check(
            block.citation_key not in seen_keys,
            f"duplicate citation block {block.citation_key}",
        )
        seen_keys.add(block.citation_key)
        blocks.append(block)
        if owner_key is not None:
            owner_keys.add(owner_key)
    return DataExtractionAuditReport(
        blocks=tuple(blocks), owner_action_keys=frozenset(owner_keys)
    )


def audit_repo_data_extraction(doc_path: Path) -> DataExtractionAuditReport:
    """Validate the repository's ``data_extraction.md`` file on disk."""
    _check(
        isinstance(doc_path, Path) and doc_path.is_file(), f"Missing doc: {doc_path}"
    )
    try:
        text = doc_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ProvenanceValidationError(f"unreadable document: {doc_path}") from exc
    if "## Source Index" in text and _JSON_FENCE_RE.search(text):
        return _audit_live_json_extraction(text, doc_path.parent, doc_path)
    return parse_and_validate_data_extraction(text)


def _check_block_record(block: CitationBlockProvenance, seen_keys: set[str]) -> None:
    """Validate one reported block's types, fields and self-consistency.

    Every check below compares fields of the report against each other or
    against the locator text it carries; no primary source is consulted, so a
    clean record is consistency evidence, never extraction verification.
    """
    _check(isinstance(block, CitationBlockProvenance), "bad report block type")
    ck = block.citation_key
    _check(isinstance(ck, str) and bool(ck.strip()), f"{ck!r}: empty citation_key")
    # Recompute the key shape: a colon-bearing key is exactly
    # ``source_id:table_id`` (one colon, both segments non-empty/unpadded);
    # a colon-free Markdown key is a single unpadded segment.
    key_segments = ck.split(":")
    _check(
        len(key_segments) <= 2
        and all(seg and seg == seg.strip() for seg in key_segments),
        f"{ck!r}: malformed citation_key",
    )
    _check(ck not in seen_keys, f"{ck!r}: duplicate citation block")
    seen_keys.add(ck)
    source_id = ck.split(":", 1)[0].strip()
    _check(_is_valid_doi(block.doi, source_id), f"{ck}: DOI {block.doi!r}")
    _check(
        isinstance(block.locator, str)
        and bool(block.locator.strip())
        and block.locator == block.locator.strip(),
        f"{ck}: locator must be a non-empty unpadded string",
    )
    valid_units = type(block.units) is tuple and (
        (block.units_assumed is True and not block.units)
        or (
            block.units_assumed is False
            and bool(block.units)
            and all(type(u) is str and u in CANONICAL_SPINE_UNITS for u in block.units)
            and len(set(block.units)) == len(block.units)
        )
    )
    _check(valid_units, f"{ck}: units {block.units!r}")
    _check(
        type(block.verified_from_primary) is bool,
        f"{ck}: verified_from_primary must be bool",
    )
    _check(
        type(block.numeric_row_count) is int
        and 0 <= block.numeric_row_count <= _MAX_SAFE_INT,
        f"{ck}: numeric_row_count must be a non-negative int",
    )
    _check(
        type(block.has_page_level_locator) is bool,
        f"{ck}: has_page_level_locator must be bool",
    )
    _check(
        block.has_page_level_locator == _is_page_loc(block.locator),
        f"{ck}: forged page-locator flag",
    )
    _check(type(block.units_assumed) is bool, f"{ck}: units_assumed must be bool")
    _check(
        type(block.access_channel) is str
        and block.access_channel in _ALLOWED_ACCESS_CHANNELS,
        f"{ck}: invalid access_channel {block.access_channel!r}",
    )
    _check(
        block.owner_action_match is None
        or block.owner_action_match in OWNER_ACTION_MATCH_TIERS,
        f"{ck}: unknown Owner Action match tier {block.owner_action_match!r}",
    )
    # An Owner Action link exists only for a block the document declares
    # unverified, and the weak author-plus-year tier can never be attached to
    # a verified claim as a substitute for an exact key.
    _check(
        block.owner_action_match is None or not block.verified_from_primary,
        f"{ck}: Owner Action link tier recorded on a verified block",
    )
    if not block.verified_from_primary:
        _check(
            block.owner_action_match is not None,
            f"{ck}: unverified block without an Owner Action link tier",
        )
    if block.verified_from_primary:
        _check(
            block.numeric_row_count >= 1,
            f"{ck}: numeric_row_count must be >= 1 for a verified block",
        )
        _check(
            not _UNVERIFIED_RE.search(block.locator)
            and (
                block.has_page_level_locator
                or bool(_SECTION_ANCHOR_RE.search(block.locator))
            ),
            f"{ck}: forged verified locator",
        )


def _spn0b_verdict(report: DataExtractionAuditReport) -> bool:
    """Recompute readiness from declared units and non-abstract evidence."""
    present_sources = {b.citation_key.split(":", 1)[0].lower() for b in report.blocks}
    return (
        present_sources >= _REQUIRED_SPN0B_SOURCES
        and all(b.verified_from_primary for b in report.blocks)
        and all(not b.units_assumed for b in report.blocks)
        and all(b.access_channel != "primary_abstract" for b in report.blocks)
        and report.owner_action_keys == frozenset()
    )


def is_spn0b_fully_verified(report: DataExtractionAuditReport) -> bool:
    """Return True iff the report is self-consistent and ready for verification.

    Preconditions: ``report`` is a ``DataExtractionAuditReport``.
    Postconditions: the verdict is recomputed from the report's own fields
    (DOI shape, canonical units, locator/page-flag consistency, unit-assumption
    and access-channel labelling, Owner Action tier labelling, exact field
    types, and the unverified-key set), so a hand-forged record that disagrees fails
    closed instead of reading as verified. A delegated ``rows_in`` block records
    the sibling file's numeric row count, so a verified block always carries
    ``numeric_row_count >= 1``. Deleting a mandatory SPN-0b source makes the
    verdict False, never True.

    What the verdict is *not*: it is a schema and internal-consistency check on
    provenance the document declares about itself. ``numeric_row_count`` counts
    parsed rows and ``has_page_level_locator`` is derived from locator text, so
    neither is independent evidence that a value was extracted correctly from
    the primary publication; that needs the PDF reads still pending under
    #12737. Read ``report.independent_extraction_verification`` (always False)
    with this verdict.
    """
    _check(isinstance(report, DataExtractionAuditReport), "bad report type")
    _check(type(report.blocks) is tuple, "bad report type: blocks must be a tuple")
    _check(
        type(report.owner_action_keys) is frozenset,
        "bad report type: owner_action_keys must be a frozenset",
    )
    seen_keys: set[str] = set()
    for block in report.blocks:
        _check_block_record(block, seen_keys)
    _check(
        all(type(k) is str for k in report.owner_action_keys),
        "bad report type: owner_action_keys must hold strings",
    )
    _check(
        report.unverified_keys <= report.owner_action_keys,
        "forged report: unverified blocks missing from owner queue",
    )
    res = _spn0b_verdict(report)
    ensure(res == _spn0b_verdict(report), "post")
    return res
