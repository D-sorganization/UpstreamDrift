"""Per-tool PyQt6 retirement checklist: evidence ledger joined to parity (#17323).

The ledger ``pyqt6_retirement.json`` holds evidence per tile and per criterion of
ADR-0066 (Decision item 4). ``eligible`` is not approval: deletion is owner-gated.
Limit: test paths are checked against the tree, but this offline loader cannot
verify that a pull request is merged or that its tests cover both clients.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from src.config.api_parity_matrix import REPO_ROOT, ParityRow, build_parity_matrix

SCHEMA_VERSION = 1
_COLUMNS = {
    "output_parity": "Output Parity",
    "cancellation": "Cancellation",
    "failure_flows": "Failure Flows",
    "artifact_access_and_auth": "Artifacts and Auth",
    "dual_viewport_playwright": "Dual Viewport",
}
CRITERIA = tuple(_COLUMNS)
_HEADERS = ("Tile", "Web", *_COLUMNS.values(), "Met", "Eligible")
_TEST_FILE = re.compile(r"test_\w+\.py|.+\.(?:test|spec)\.(?:tsx?|mjs)")
_INTRO = """\
# PyQt6 Retirement Checklist

Generated from `src/config/pyqt6_retirement.json` and the API parity matrix by
`python3 -m scripts.generate_pyqt6_retirement_checklist`; do not edit.

- **Nothing retires by date.** A PyQt6 tool retires only on recorded evidence for
  all five criteria of [ADR-0066](../adr/0066-api-first-parity-reference.md).
- **`eligible` is not approval.** Each PyQt6 deletion is its own pull request and
  stays owner-gated per tool.
- **Limit.** The loader cannot verify that a pull request is merged; reviewers must.

## Recording Evidence

Once a pull request that proves a criterion in both clients merges, add it to `tiles`
as `"<tile>": {"<criterion>": {"tests": ["<path>"], "pull_request": <number>}}` and
regenerate. `eligible` needs all five criteria met and `route` in the web column.

## Checklist
"""


@dataclass(frozen=True)
class CriterionEvidence:
    """Recorded proof of one criterion; empty when nothing is recorded."""

    criterion: str
    tests: tuple[str, ...] = ()
    pull_request: int | None = None

    @property
    def met(self) -> bool:
        """True only with at least one test and a pull request number."""
        return bool(self.tests) and self.pull_request is not None


@dataclass(frozen=True)
class RetirementRow:
    """One PyQt6 tile. Invariant: ``evidence`` follows the order of ``CRITERIA``."""

    tile_id: str
    web: str
    evidence: tuple[CriterionEvidence, ...]

    @property
    def met_count(self) -> int:
        """Return the number of met criteria."""
        return sum(item.met for item in self.evidence)

    @property
    def eligible(self) -> bool:
        """True when every criterion is met and the web client serves a route."""
        return self.met_count == len(CRITERIA) and self.web == "route"

    def cells(self) -> tuple[str, ...]:
        """Return the Markdown cells of this row, in header order."""
        marks = (f"#{e.pull_request}" if e.met else "unmet" for e in self.evidence)
        status = (f"{self.met_count}/5", "eligible" if self.eligible else "no")
        return (f"`{self.tile_id}`", self.web, *marks, *status)


@dataclass(frozen=True)
class RetirementChecklist:
    """All rows. Invariant: PyQt6 tiles only, unique and sorted by tile id."""

    rows: tuple[RetirementRow, ...]

    def summary(self) -> dict[str, int]:
        """Count the PyQt6 tiles and the eligible ones."""
        eligible = sum(row.eligible for row in self.rows)
        return {"pyqt6_tiles": len(self.rows), "eligible": eligible}

    def to_json_dict(self) -> dict[str, Any]:
        """Return a JSON-ready mapping without timestamps or absolute paths."""
        rows = [asdict(row) | {"eligible": row.eligible} for row in self.rows]
        return {"schema_version": 1, "summary": self.summary(), "rows": rows}

    def render_markdown(self) -> str:
        """Return the checklist as Markdown, padded the way Prettier pads tables."""
        total = "Eligible: **{eligible}** of {pyqt6_tiles}".format(**self.summary())
        table = [_HEADERS, *(row.cells() for row in self.rows)]
        widths = [max(map(len, column)) for column in zip(*table, strict=True)]
        table.insert(1, tuple("-" * width for width in widths))
        lines = (" | ".join(map(str.ljust, cells, widths)) for cells in table)
        body = "\n".join(f"| {line} |" for line in lines)
        return f"{_INTRO}\n{total} PyQt6 tiles.\n\n{body}\n"


def _object(value: Any, context: str, known: Iterable[str], kind: str) -> dict:
    """Return ``value`` if it is an object whose keys are all ``known``."""
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object, got {value!r}")
    unknown = sorted(value.keys() - set(known))
    if unknown:
        raise ValueError(f"{context}: unknown {kind} {unknown}")
    return value


def _test_path(root: Path, value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: test path must be a non-empty string")
    relative = PurePosixPath(value)
    source = (root / relative).resolve()
    if relative.is_absolute() or not source.is_relative_to(root.resolve()):
        raise ValueError(f"{context}: path {value!r} escapes the repository")
    if not source.is_file():
        raise ValueError(f"{context}: test file {value!r} does not exist")
    if not _TEST_FILE.fullmatch(relative.name):
        raise ValueError(f"{context}: {value!r} is not a test file")
    return value


def _evidence(root: Path, tile_id: str, name: str, raw: Any) -> CriterionEvidence:
    context = f"Tile {tile_id!r}, criterion {name!r}"
    record = _object(raw, context, ("tests", "pull_request"), "key")
    tests = record.get("tests", [])
    if not isinstance(tests, list):
        raise ValueError(f"{context}: tests must be a list, got {tests!r}")
    number = record.get("pull_request")
    if "pull_request" in record and (type(number) is not int or number <= 0):
        raise ValueError(f"{context}: pull_request must be a positive int: {number!r}")
    paths = tuple(_test_path(root, path, context) for path in tests)
    return CriterionEvidence(name, paths, number)


def _build_row(root: Path, tile: ParityRow, raw: Any) -> RetirementRow:
    recorded = _object(raw, f"Tile {tile.tile_id!r}", CRITERIA, "criterion")
    found = (_evidence(root, tile.tile_id, c, recorded.get(c, {})) for c in CRITERIA)
    return RetirementRow(tile.tile_id, tile.web, tuple(found))


def build_checklist(repo_root: Path | None = None) -> RetirementChecklist:
    """Join the evidence ledger with the parity matrix at ``repo_root``.

    Preconditions: known schema version and criteria; evidence only for tiles with
    a PyQt6 surface, naming existing test files (else ``ValueError``).
    Postconditions: each PyQt6 tile appears once, sorted by id; deterministic.
    """
    root = REPO_ROOT if repo_root is None else repo_root
    path = root / "src" / "config" / "pyqt6_retirement.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    ledger = _object(raw, "Ledger", ("schema_version", "criteria", "tiles"), "key")
    version = ledger.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}, got {version!r}")
    if ledger.get("criteria") != list(CRITERIA):
        raise ValueError(f"Ledger criteria must be {list(CRITERIA)}")
    tiles = {row.tile_id: row for row in build_parity_matrix(root).rows}
    recorded = _object(ledger.get("tiles"), "Ledger tiles", tiles, "tile")
    for tile_id in recorded:
        if tiles[tile_id].pyqt6 != "present":
            raise ValueError(f"Tile {tile_id!r} has evidence but no PyQt6 surface")
    listed = (tile for tile in tiles.values() if tile.pyqt6 == "present")
    rows = (_build_row(root, tile, recorded.get(tile.tile_id, {})) for tile in listed)
    return RetirementChecklist(tuple(rows))
