"""Markdown provenance & schema audit for UpstreamDrift#12737 (SPN-0b)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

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
    r"(?i)(?:```|~~~)[ \t]*json[^\S\r\n]*\r?\n(.*?)(?:```|~~~)", re.DOTALL
)
_MAX_SAFE_INT = 2**53
_PAGE_RE = re.compile(r"(?i)(?:\bp{1,2}\.\s*\d+|\bpages?\s+\d+)")
_ANCHOR_RE = re.compile(
    r"(?i)\b(?:table|fig\.?|figure|supplemental\s+table|supplement)\b"
)
_UNVERIFIED_RE = re.compile(r"(?i)\b(?:unverified|tbd|pending|unknown)\b")
_SECTION_ANCHOR_RE = re.compile(
    r"(?i)\b(?:main\s+text|sections?|results?|abstract|table|fig\.?|figure|supplement)"
)
_PRIMARY_TEXT_CHANNELS: frozenset[str] = frozenset(
    {"primary_html_full_text", "primary_abstract"}
)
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


def _count_rows(body: str) -> int:
    """Count Markdown table data rows containing finite or estimated numbers.

    The header row of a table (the row immediately followed by the
    ``---`` separator) is not a data row, so a digit in a column heading
    such as ``metric2020`` cannot satisfy the verified-row requirement.
    """
    n = 0
    lines = body.splitlines()
    for index, line in enumerate(lines):
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells and not _is_separator_cells(cells):
            if _followed_by_separator(lines, index):
                continue
            if any(re.search(r"\d|~|\bapprox\b|\best\.?\b", c) for c in cells):
                n += 1
    return n


def _has_verified_locator(loc: str, access_channel: str) -> bool:
    """Return True when a verified block cites a page or a concrete anchor.

    Precondition: ``loc`` is the block's non-empty ``locator`` string.
    Postcondition: returns False for any locator that is itself marked
    unverified (``unknown``/``tbd``/``pending``), for a ``primary_pdf_text``
    block without a printed page, and for a non-primary channel. HTML full
    text and abstract channels carry no printed page break, so there a named
    table, figure, section or abstract anchor is the strongest locator that
    exists.
    """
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
    """Count Markdown table data rows holding a finite numeric cell.

    A digit embedded in prose or an identifier (``v1``) does not count:
    the delegated sibling must carry an actual extracted numeric value.
    Cells outside finite float range (``inf`` from an over-range literal)
    do not count either. Header rows (followed by a separator) are excluded.
    """
    n = 0
    lines = body.splitlines()
    for index, line in enumerate(lines):
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells and _is_separator_cells(cells):
            continue
        if _followed_by_separator(lines, index):
            continue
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
    """Reject bool and numeric-string leaves inside JSON ``rows``.

    Preconditions: ``value`` is a parsed JSON rows payload.
    Postconditions: no bool leaf (a bool is never an extracted quantity)
    and no string leaf shaped like a number (values must be JSON numbers,
    not digit strings); plain label strings remain allowed.
    """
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
    """Count numeric table rows in the sibling file named by ``rows_in``.

    A verified block may delegate its rows to a sibling file instead of
    copying a table twice. The named file must exist beside the document,
    must not be the audited document itself, must name the block's source
    author, and must carry numeric table rows after that mention, so the
    delegation cannot hide an empty or unrelated table.
    """
    if not isinstance(name, str) or not name.strip():
        return 0
    _check("\x00" not in name, f"{key}: rows_in {name!r} is not a valid path")
    if base_dir is None:
        raise ProvenanceValidationError(f"{key}: rows_in {name!r} cannot be verified")
    root = base_dir.resolve()
    rel = Path(name.strip())
    target = (root / rel).resolve()
    _check(
        not rel.is_absolute() and target.is_relative_to(root),
        f"{key}: rows_in {name!r} escapes the document directory",
    )
    _check(
        doc_path is None or target != doc_path.resolve(),
        f"{key}: rows_in {name!r} must not reference the audited document",
    )
    _check(target.is_file(), f"{key}: rows_in {name!r} does not exist")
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
    scoped = body[mention.start() :] if mention is not None else ""
    count = _count_finite_numeric_table_rows(scoped)
    _check(count > 0, f"{key}: rows_in {name!r} carries no numbers")
    return count


def _owner_action_names(owner_items: list[str], source_id: str) -> bool:
    """Return True when one Owner Action item names ``source_id``.

    An item names a source by its exact backtick key, or by the source's
    author token and year as whole words (``lim2012`` -> ``Lim ... 2012``).
    """
    name = _author_token(source_id)
    year_match = re.search(r"(?:^|_)(\d{4})$", source_id)
    year = year_match.group(1) if year_match else ""
    if len(name) < 2:
        return any(source_id in _OWNER_KEY_RE.findall(item) for item in owner_items)
    pats = [re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)]
    if year:
        pats.append(re.compile(rf"\b{re.escape(year)}\b"))
    return any(
        source_id in _OWNER_KEY_RE.findall(item) or all(p.search(item) for p in pats)
        for item in owner_items
    )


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
    if m is None:  # pragma: no cover - _check above already raised
        raise ProvenanceValidationError(
            "Missing '## Owner Action' section for pending PDFs"
        )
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
        _check(
            (
                doi == "NO_DOI_BOOK_CHAPTER"
                and key.lower() in _NO_DOI_ALLOWED
                or bool(DOI_PATTERN.match(doi))
            ),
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
                has_loc and nrows >= 1 and _has_finite_numeric_table_cell(body),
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
        raise ProvenanceValidationError(
            f"block {block_index}: duplicate JSON key ({err})"
        ) from err
    except (json.JSONDecodeError, ValueError) as err:
        raise ProvenanceValidationError(
            f"block {block_index}: invalid JSON ({err})"
        ) from err
    except RecursionError as err:
        raise ProvenanceValidationError(
            f"block {block_index}: JSON nesting too deep"
        ) from err
    _check(
        isinstance(parsed, dict),
        f"block {block_index}: JSON block must be an object",
    )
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
    key = f"{sid_raw}:{tid_raw}"
    unknown_keys = sorted(set(data) - _JSON_BLOCK_KEYS)
    _check(not unknown_keys, f"{key}: unknown JSON key(s) {unknown_keys!r}")
    return sid_raw, key


def _block_doi(key: str, sid: str, dois: dict[str, str]) -> str:
    """Return the block's DOI, refusing anything outside the documented shapes."""
    doi = dois.get(sid, "")
    _check(
        (
            doi == "NO_DOI_BOOK_CHAPTER"
            and sid.lower() in _NO_DOI_ALLOWED
            or bool(DOI_PATTERN.match(doi))
        ),
        f"{key}: DOI {doi!r}",
    )
    return doi


def _block_units(data: dict[str, Any], key: str) -> tuple[str, ...]:
    """Return the block's canonical units; an absent unit means ``ratio``."""
    if "unit" not in data:
        # Absent unit means dimensionless by design (mixed-unit blocks such
        # as Bruno B1-B5 carry per-row quantities); an explicit null unit
        # or a typo'd key is a fabrication and fails closed below.
        return ("ratio",)
    raw_unit = data.get("unit")
    _check(raw_unit is not None, f"{key}: unit must not be null")
    _check(isinstance(raw_unit, str), f"{key}: unit must be a string")
    utok = str(raw_unit).strip()
    _check(utok in CANONICAL_SPINE_UNITS, f"{key}: non-canonical unit {utok!r}")
    return (utok,)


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


def _audit_one_json_block(
    data: dict[str, Any],
    dois: dict[str, str],
    owner_items: list[str],
    base_dir: Path | None,
    doc_path: Path | None = None,
) -> tuple[CitationBlockProvenance, str | None]:
    """Validate one parsed JSON block; return its record and Owner Action key.

    Preconditions: ``data`` is a duplicate-free parsed JSON object; ``dois`` maps
    Source Index ids to DOI strings; ``owner_items`` are Owner Action entries.
    Postconditions: verified blocks carry a verified locator plus finite numeric
    data; unverified blocks carry rows only as ``secondary`` citations and yield
    their ``source_id:table_id`` key for the Owner Action ledger. The key is
    ``None`` for verified blocks.
    """
    sid, key = _block_identity(data)
    loc_raw = data.get("locator", "")
    _check(isinstance(loc_raw, str), f"{key}: locator must be a string")
    loc = loc_raw
    doi = _block_doi(key, sid, dois)
    _check(bool(loc.strip()), f"{key}: missing locator")
    verified = data.get("verified_from_primary")
    _check(type(verified) is bool, f"{key}: verified_from_primary must be bool")
    rows = data.get("rows", [])
    _check(isinstance(rows, list), f"{key}: rows must be a list")
    units = _block_units(data, key)
    channel_raw = data.get("access_channel", "")
    _check(
        isinstance(channel_raw, str),
        f"{key}: access_channel must be a string",
    )
    channel = channel_raw
    _require_finite_row_numbers(rows, key)
    owner_key: str | None = None
    numeric_row_count = len(rows)
    if not verified:
        owner_key = key
        _check(
            not rows or channel == "secondary",
            f"{key}: unverified block carries rows without a secondary citation",
            post=True,
        )
        _check(
            _owner_action_names(owner_items, sid),
            f"{key}: missing Owner Action",
            post=True,
        )
    else:
        _check(
            _has_verified_locator(loc, channel),
            f"{key}: silent promotion",
            SilentPromotionError,
        )
        _check(
            not _contains_null(rows),
            f"{key}: verified rows must not contain null measurements",
            post=True,
        )
        if rows:
            _check(
                all(any(True for _ in _iter_numbers(row)) for row in rows),
                f"{key}: verified block without a finite numeric row",
                post=True,
            )
        if not rows:
            numeric_row_count = _rows_in_numeric_count(
                data.get("rows_in"), base_dir, key, sid, doc_path
            )
            _check(
                numeric_row_count > 0,
                f"{key}: verified block without a finite numeric row",
                post=True,
            )
    block = CitationBlockProvenance(
        key, doi, loc, units, bool(verified), numeric_row_count, _is_page_loc(loc)
    )
    return block, owner_key


def _audit_live_json_extraction(
    text: str,
    base_dir: Path | None = None,
    doc_path: Path | None = None,
) -> DataExtractionAuditReport:
    """Validate the live ``data_extraction.md`` JSON-block + Source Index format.

    Preconditions: ``text`` holds a ``## Source Index`` table, ``## Owner
    Action`` section and at least one ````json`` block; ``base_dir`` is the
    document's directory, used to resolve a delegated ``rows_in`` file.
    Postconditions: verified blocks carry a page-level (or, for HTML/abstract
    channels, a concrete section) locator plus finite numeric data; unverified
    blocks carry rows only as ``secondary`` citations and are queued in Owner
    Action; an explicit non-canonical ``unit`` fails closed.
    """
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
    for line in idx.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [x.strip() for x in stripped.strip("|").split("|")]
        if _is_separator_cells(cells) or cells[0] == "source_id":
            continue
        _check(
            len(cells) == 3,
            f"malformed Source Index row (expected 3 cells): {stripped!r}",
        )
        _check(
            cells[0] not in dois,
            f"duplicate Source Index source_id {cells[0]!r}",
        )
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
    """Validate one reported block's types, fields and locator consistency."""
    _check(
        isinstance(block, CitationBlockProvenance),
        "bad report type: block must be a CitationBlockProvenance",
    )
    _check(
        isinstance(block.citation_key, str) and block.citation_key not in seen_keys,
        f"{block.citation_key!r}: duplicate citation block",
    )
    seen_keys.add(block.citation_key)
    _check(
        isinstance(block.citation_key, str) and bool(block.citation_key.strip()),
        f"{block.citation_key!r}: citation_key must be a non-empty string",
    )
    _check(
        block.doi == "NO_DOI_BOOK_CHAPTER" or bool(DOI_PATTERN.match(block.doi))
        if isinstance(block.doi, str)
        else False,
        f"{block.citation_key}: DOI {block.doi!r}",
    )
    _check(
        isinstance(block.locator, str) and bool(block.locator.strip()),
        f"{block.citation_key}: locator must be a non-empty string",
    )
    _check(
        type(block.units) is tuple
        and len(block.units) > 0
        and all(
            type(unit) is str and unit in CANONICAL_SPINE_UNITS for unit in block.units
        ),
        f"{block.citation_key}: units {block.units!r}",
    )
    _check(
        type(block.verified_from_primary) is bool,
        f"{block.citation_key}: verified_from_primary must be bool",
    )
    _check(
        type(block.numeric_row_count) is int and block.numeric_row_count >= 0,
        f"{block.citation_key}: numeric_row_count must be a non-negative int",
    )
    _check(
        type(block.has_page_level_locator) is bool,
        f"{block.citation_key}: has_page_level_locator must be bool",
    )
    _check(
        block.has_page_level_locator == _is_page_loc(block.locator),
        f"{block.citation_key}: forged page-locator flag",
    )
    if block.verified_from_primary:
        _check(
            block.numeric_row_count >= 1,
            f"{block.citation_key}: numeric_row_count must be >= 1 "
            "for a verified block",
        )
        _check(
            not _UNVERIFIED_RE.search(block.locator)
            and (
                block.has_page_level_locator
                or bool(_SECTION_ANCHOR_RE.search(block.locator))
            ),
            f"{block.citation_key}: forged verified locator",
        )


def _spn0b_verdict(report: DataExtractionAuditReport) -> bool:
    """Recompute the SPN-0b verdict from the report's own block fields."""
    present_sources = {b.citation_key.split(":", 1)[0].lower() for b in report.blocks}
    return (
        present_sources >= _REQUIRED_SPN0B_SOURCES
        and all(b.verified_from_primary for b in report.blocks)
        and report.owner_action_keys == frozenset()
    )


def is_spn0b_fully_verified(report: DataExtractionAuditReport) -> bool:
    """Return True iff every citation block is primary-verified and queue is empty.

    Preconditions: ``report`` is a ``DataExtractionAuditReport``.
    Postconditions: the verdict is recomputed from the report's own fields
    (DOI shape, canonical units, locator/page-flag consistency, exact field
    types, and the unverified-key set), so a hand-forged record whose fields
    disagree with each other fails closed instead of reading as verified.
    A delegated ``rows_in`` block records the sibling file's numeric row
    count, so a verified block always carries ``numeric_row_count >= 1``.
    Deleting a mandatory SPN-0b source makes the verdict False, never True.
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
