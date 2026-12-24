"""Prerequisite gate on open audit findings (MPL-3, issue #17178).

The readiness ledger of epic #17175 carries a ``prerequisites`` block naming the
2026-12-22 audit findings that lie on the prediction path. A plant whose path
crosses an unresolved finding must return ``blocked`` with no numbers, and the
ledger may not read ``ready`` while any of them is open. The ``plant_findings``
block says which findings lie on the path of each plant id, so that a plant object
cannot leave one out. Both blocks are read here and nowhere else.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

from src.shared.python.prediction_validation.errors import PrerequisiteError

__all__ = [
    "DEFAULT_LEDGER_PATH",
    "REQUIRED_FINDINGS",
    "Prerequisite",
    "blockers_for",
    "load_plant_findings",
    "load_prerequisites",
    "open_findings",
    "plant_blockers",
    "validate_release_gate",
]

DEFAULT_LEDGER_PATH = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "prediction_validation_readiness.json"
)

#: Audit findings on the prediction path: the seven listed in issue #17178, and
#: UD-A-10, which the outcome chain declares when the Rust flight model is chosen.
REQUIRED_FINDINGS: tuple[str, ...] = (
    "UD-A-02",
    "UD-C-01",
    "UD-Q-02",
    "UD-G-01",
    "UD-H-02",
    "UD-C-23",
    "UD-L-19",
    "UD-A-10",
)

_RESOLVED = "resolved"
_OPEN = "open"
_SHA_PATTERN = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class Prerequisite:
    """One audit finding that a prediction depends on.

    Attributes:
        finding: Audit identifier, for example ``UD-A-02``.
        title: Title of the finding.
        status: ``resolved`` or ``open``.
        fix_reference: Pull request or issue carrying the fix, if any.
        merge_sha: Full merge SHA on ``main``; required when resolved.
        tests: Regression tests; at least one when resolved.
        note: What was verified, or what is still missing.
    """

    finding: str
    title: str
    status: str
    fix_reference: str | None
    merge_sha: str | None
    tests: tuple[str, ...]
    note: str

    @property
    def is_open(self) -> bool:
        """True while the finding still blocks predictions."""
        return self.status != _RESOLVED


_ENTRY_KEYS = frozenset(field.name for field in fields(Prerequisite))


def _text(value: object, name: str, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PrerequisiteError(
            f"{context}: '{name}' must be a non-empty string, got {value!r}"
        )
    return value


def _optional_text(value: object, name: str, context: str) -> str | None:
    return None if value is None else _text(value, name, context)


def _require_evidence(entry: Prerequisite, context: str) -> None:
    """Refuse a ``resolved`` claim that nothing in the tree can back."""
    if entry.fix_reference is None:
        raise PrerequisiteError(f"{context}: resolved needs a 'fix_reference'")
    if entry.merge_sha is None:
        raise PrerequisiteError(f"{context}: resolved needs a 40-hex 'merge_sha'")
    if not entry.tests:
        raise PrerequisiteError(f"{context}: resolved needs regression 'tests'")


def _parse_entry(raw: object) -> Prerequisite:
    if not isinstance(raw, Mapping) or set(raw) != _ENTRY_KEYS:
        raise PrerequisiteError(
            f"prerequisite entry must have exactly the keys {sorted(_ENTRY_KEYS)}, "
            f"got {raw!r}"
        )
    finding = _text(raw["finding"], "finding", "prerequisite entry")
    context = f"prerequisite {finding}"
    status = raw["status"]
    if status not in (_RESOLVED, _OPEN):
        raise PrerequisiteError(
            f"{context}: status must be '{_RESOLVED}' or '{_OPEN}', got {status!r}"
        )
    tests = raw["tests"]
    if not isinstance(tests, list):
        raise PrerequisiteError(f"{context}: 'tests' must be a list, got {tests!r}")
    sha = _optional_text(raw["merge_sha"], "merge_sha", context)
    if sha is not None and not _SHA_PATTERN.fullmatch(sha):
        raise PrerequisiteError(
            f"{context}: 'merge_sha' must be 40 lowercase hex chars, got {sha!r}"
        )
    entry = Prerequisite(
        finding=finding,
        title=_text(raw["title"], "title", context),
        status=status,
        fix_reference=_optional_text(raw["fix_reference"], "fix_reference", context),
        merge_sha=sha,
        tests=tuple(_text(path, "tests", context) for path in tests),
        note=_text(raw["note"], "note", context),
    )
    if not entry.is_open:
        _require_evidence(entry, context)
    return entry


def _parse_plant_findings(document: object) -> dict[str, tuple[str, ...]]:
    block = document.get("plant_findings") if isinstance(document, Mapping) else None
    if not isinstance(block, Mapping) or not block:
        raise PrerequisiteError("ledger needs a non-empty 'plant_findings' object")
    tracked = {entry.finding for entry in _parse_block(document)}
    parsed = {}
    for plant_id, findings in block.items():
        context = f"plant_findings {plant_id!r}"
        _text(plant_id, "plant id", context)
        if not isinstance(findings, list):
            raise PrerequisiteError(f"{context}: needs a list, got {findings!r}")
        names = tuple(_text(item, "finding", context) for item in findings)
        unknown = sorted(set(names) - tracked)
        if unknown:
            raise PrerequisiteError(f"{context}: {unknown} are not in 'prerequisites'")
        parsed[plant_id] = names
    return parsed


def _parse_block(document: object) -> tuple[Prerequisite, ...]:
    block = document.get("prerequisites") if isinstance(document, Mapping) else None
    if not isinstance(block, list) or not block:
        raise PrerequisiteError("ledger needs a non-empty 'prerequisites' list")
    entries = tuple(_parse_entry(raw) for raw in block)
    findings = [entry.finding for entry in entries]
    duplicates = sorted({name for name in findings if findings.count(name) > 1})
    if duplicates:
        raise PrerequisiteError(f"duplicate prerequisite findings: {duplicates}")
    return entries


def load_prerequisites(path: Path | None = None) -> tuple[Prerequisite, ...]:
    """Load and validate the prerequisite block of a ledger.

    Args:
        path: Ledger location; defaults to :data:`DEFAULT_LEDGER_PATH`.

    Returns:
        The entries in ledger order.

    Raises:
        PrerequisiteError: If the file cannot be read or the block is malformed.
    """
    return _parse_block(_read_ledger(path))


def load_plant_findings(path: Path | None = None) -> dict[str, tuple[str, ...]]:
    """Load the audit findings on the path of each plant id.

    Args:
        path: Ledger location; defaults to :data:`DEFAULT_LEDGER_PATH`.

    Raises:
        PrerequisiteError: If the file cannot be read, a block is malformed or a
            plant names a finding the ledger does not track.
    """
    return _parse_plant_findings(_read_ledger(path))


def _read_ledger(path: Path | None) -> object:
    source = DEFAULT_LEDGER_PATH if path is None else path
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PrerequisiteError(f"cannot read ledger {source}: {error}") from error


def open_findings(prerequisites: Sequence[Prerequisite]) -> tuple[str, ...]:
    """Return the identifiers of the unresolved findings, in ledger order."""
    return tuple(entry.finding for entry in prerequisites if entry.is_open)


def blockers_for(
    required_ids: Sequence[str],
    prerequisites: Sequence[Prerequisite] | None = None,
) -> tuple[str, ...]:
    """Explain why a path that needs ``required_ids`` may not predict.

    Args:
        required_ids: Finding identifiers on a plant's path.
        prerequisites: Loaded entries; defaults to the committed ledger.

    Returns:
        One sentence per open or untracked finding; empty when none blocks.
        An untracked identifier blocks because nothing shows it was resolved.

    Raises:
        PrerequisiteError: If ``required_ids`` is a bare string, or the
            committed ledger cannot be loaded.
    """
    if isinstance(required_ids, str):
        raise PrerequisiteError("required_ids must be a sequence of finding ids")
    entries = load_prerequisites() if prerequisites is None else prerequisites
    tracked = {entry.finding: entry for entry in entries}
    blockers = []
    for finding in required_ids:
        entry = tracked.get(finding)
        if entry is None:
            blockers.append(f"{finding} is not tracked in the prerequisite ledger")
        elif entry.is_open:
            blockers.append(f"{finding} is open: {entry.title}")
    return tuple(blockers)


def plant_blockers(plant_id: str, declared: Sequence[str]) -> tuple[str, ...]:
    """Explain why a plant may not take part in a paired study.

    The committed ledger decides. What the plant object declares can add a finding,
    for example for one configuration, and never removes one.

    Args:
        plant_id: Identifier of the plant.
        declared: The plant's own ``required_prerequisites``.

    Returns:
        One sentence per open or untracked finding, and one if the ledger does not
        know the plant id: a renamed plant would otherwise lose its findings.

    Raises:
        PrerequisiteError: If ``declared`` is a bare string, or the committed
            ledger cannot be loaded.
    """
    if isinstance(declared, str):
        raise PrerequisiteError("declared must be a sequence of finding ids")
    known = load_plant_findings()
    unknown = (
        ()
        if plant_id in known
        else (f"plant {plant_id!r} is not in the prerequisite ledger",)
    )
    required = dict.fromkeys((*known.get(plant_id, ()), *declared))
    return (*unknown, *blockers_for(tuple(required)))


def validate_release_gate(document: Mapping[str, object]) -> None:
    """Refuse a ledger document whose prerequisites do not support its status.

    Args:
        document: The parsed readiness ledger.

    Raises:
        PrerequisiteError: If a block is malformed, a required finding is
            missing or duplicated, or ``release_status`` is ``ready`` while
            any prerequisite is open.
    """
    entries = _parse_block(document)
    _parse_plant_findings(document)
    tracked = {entry.finding for entry in entries}
    missing = [finding for finding in REQUIRED_FINDINGS if finding not in tracked]
    if missing:
        raise PrerequisiteError(f"required prerequisites are missing: {missing}")
    still_open = open_findings(entries)
    if document.get("release_status") == "ready" and still_open:
        raise PrerequisiteError(
            f"release_status may not be 'ready' while {list(still_open)} are open"
        )
