"""Validate a matched-swing ``provenance.json`` and its regeneration check.

Issue #12642: the 2026-10-11 matched-swing run inputs were deleted and later
re-fit. This checker records, in one pure contract, whether a swing's
provenance is complete and whether its regeneration reproduced the recorded
fit.

Reproduction is judged on marker RMS metrics at a fixed tolerance (0.1 mm),
never on bundle hashes: the 2026-10-15 re-fit showed ``bundle.npz`` sha256
differs across hosts while a same-host repeat is bit-identical. A missing or
malformed hash fails closed (incomplete, therefore unrecoverable).

A record carrying a non-empty ``missing_for_regeneration`` note (inputs whose
originals are gone) is incomplete whatever its hashes say, so a swing with
lost inputs can never read as 100 %.

Exit status: 0 when every record is complete (a complete swing that did not
reproduce is reported but does not fail); 1 when any record is incomplete,
unreadable, or not a JSON object;
2 for a command-line usage error (argparse).

Usage::

    python3 -m scripts.check_swing_provenance path/to/provenance.json [...]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Final

DEFAULT_TOLERANCE_MM: Final[float] = 0.1
_SHA256_RE: Final = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_TEXT_FIELDS: Final[tuple[str, ...]] = ("swing_id", "commit", "command")
_NOTE_FIELD: Final[str] = "missing_for_regeneration"
# Metric slots counted toward completeness (recorded and regenerated).
_METRIC_FIELDS: Final[tuple[str, ...]] = (
    "recorded_metrics_mm",
    "regenerated_metrics_mm",
)


class RegenerationStatus(Enum):
    """Outcome of re-running a swing's recorded command."""

    REPRODUCED = "reproduced"
    NOT_REPRODUCED = "not_reproduced"
    INPUTS_LOST = "inputs_lost"


@dataclass(frozen=True)
class ProvenanceAssessment:
    """Result of :func:`assess_provenance`.

    Invariants: ``0.0 <= completeness <= 1.0``; ``completeness == 1.0`` iff
    ``missing`` is empty; ``unrecoverable`` is true unless the record is
    complete and its status is ``REPRODUCED``.
    """

    swing_id: str
    completeness: float
    missing: tuple[str, ...]
    status: RegenerationStatus

    @property
    def unrecoverable(self) -> bool:
        """True when the swing cannot be regenerated exactly from the record."""
        return bool(self.missing) or self.status is not RegenerationStatus.REPRODUCED


def _is_finite_real(value: Any) -> bool:
    # bool is an int subclass; reject it so ``True`` never stands in for 1.0 mm.
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_metric_mapping(value: Any) -> bool:
    """True iff ``value`` is a non-empty mapping of str to finite real (mm)."""
    return (
        isinstance(value, Mapping)
        and bool(value)
        and all(isinstance(k, str) and _is_finite_real(v) for k, v in value.items())
    )


def classify_regeneration(
    recorded: Mapping[str, float],
    regenerated: Mapping[str, float] | None,
    *,
    tolerance_mm: float = DEFAULT_TOLERANCE_MM,
) -> RegenerationStatus:
    """Compare recorded and regenerated marker RMS metrics (mm).

    Preconditions: ``tolerance_mm`` is finite and non-negative; ``recorded``
    is a non-empty mapping of metric name to finite real (``bool`` and ``str``
    rejected); when ``regenerated`` is given it satisfies the same and has
    exactly the keys of ``recorded``. Violations raise ``ValueError`` so an
    empty or non-numeric record can never read as ``REPRODUCED``.
    Postcondition: ``REPRODUCED`` iff every metric agrees within
    ``tolerance_mm``; ``INPUTS_LOST`` iff ``regenerated`` is ``None``.
    """
    if not math.isfinite(tolerance_mm) or tolerance_mm < 0.0:
        raise ValueError(f"tolerance_mm must be finite and >= 0, got {tolerance_mm}")
    if not _is_metric_mapping(recorded):
        raise ValueError(
            f"recorded_metrics_mm must be a non-empty mapping of finite reals, "
            f"got {recorded!r}"
        )
    if regenerated is None:
        return RegenerationStatus.INPUTS_LOST
    if not _is_metric_mapping(regenerated):
        raise ValueError(
            f"regenerated_metrics_mm must be a non-empty mapping of finite reals, "
            f"got {regenerated!r}"
        )
    if set(recorded) != set(regenerated):
        raise ValueError(
            "recorded and regenerated metric keys differ: "
            f"{sorted(recorded)} vs {sorted(regenerated)}"
        )
    # Small epsilon so a 0.1 mm difference stored as binary float still counts.
    limit = tolerance_mm + 1e-9
    agrees = all(abs(recorded[k] - regenerated[k]) <= limit for k in recorded)
    return (
        RegenerationStatus.REPRODUCED if agrees else RegenerationStatus.NOT_REPRODUCED
    )


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def _missing_fields(record: Mapping[str, Any]) -> list[str]:
    missing = [
        key
        for key in _REQUIRED_TEXT_FIELDS
        if not (isinstance(record.get(key), str) and record[key].strip())
    ]
    if not _is_sha256(record.get("inputs_sha256")):
        missing.append("inputs_sha256")
    artifacts = record.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        missing.append("artifacts")
        return missing
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, Mapping) or not _is_sha256(artifact.get("sha256")):
            missing.append(f"artifacts[{index}].sha256")
    return missing


def _note_entries(record: Mapping[str, Any]) -> list[str]:
    """Return one missing entry per ``missing_for_regeneration`` note.

    The note is the record's top-level ``missing_for_regeneration`` field,
    naming inputs whose originals are gone. Absent, ``None`` or empty means no
    notes. A non-empty sequence of non-empty strings yields one
    ``missing_for_regeneration: <name>`` entry per name; any other non-empty
    value (a bare string, mapping, number, bool or sequence holding
    non-strings) yields a single ``missing_for_regeneration`` entry, so a
    malformed note fails closed.
    """
    note = record.get(_NOTE_FIELD)
    if note is None or note == [] or note == ():
        return []
    if isinstance(note, (list, tuple)) and all(
        isinstance(entry, str) and entry.strip() for entry in note
    ):
        return [f"{_NOTE_FIELD}: {entry}" for entry in note]
    return [_NOTE_FIELD]


def _regeneration_status(
    record: Mapping[str, Any],
) -> tuple[RegenerationStatus, list[str]]:
    """Return the regeneration status and any malformed metric fields.

    Fails closed: a present but malformed ``recorded_metrics_mm`` or
    ``regenerated_metrics_mm`` (empty, non-mapping, bool/str/non-finite
    values, or mismatched keys) yields ``INPUTS_LOST`` and is reported in the
    returned list, never ``REPRODUCED``.
    """
    check = record.get("regeneration_check")
    if not isinstance(check, Mapping) or "recorded_metrics_mm" not in check:
        return RegenerationStatus.INPUTS_LOST, []
    recorded = check["recorded_metrics_mm"]
    regenerated = check.get("regenerated_metrics_mm")
    bad: list[str] = []
    if not _is_metric_mapping(recorded):
        bad.append(f"regeneration_check.{_METRIC_FIELDS[0]}")
    if regenerated is not None and not (
        _is_metric_mapping(regenerated) and (bad or set(regenerated) == set(recorded))
    ):
        bad.append(f"regeneration_check.{_METRIC_FIELDS[1]}")
    if bad:
        return RegenerationStatus.INPUTS_LOST, bad
    return classify_regeneration(recorded, regenerated), []


def assess_provenance(record: Mapping[str, Any]) -> ProvenanceAssessment:
    """Assess one provenance record.

    Precondition: ``record`` is a mapping (parsed ``provenance.json``).
    Postcondition: see :class:`ProvenanceAssessment` invariants. A
    ``missing_for_regeneration`` note counts as an expected slot that is
    missing, so any note keeps ``completeness`` below 1.0.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"provenance record must be a mapping, got {type(record)}")
    status, bad_metrics = _regeneration_status(record)
    notes_missing = _note_entries(record)
    missing = _missing_fields(record) + bad_metrics + notes_missing
    artifacts = record.get("artifacts")
    n_artifacts = len(artifacts) if isinstance(artifacts, list) else 0
    # Fields checked: text fields + inputs hash + one per artifact (at least 1)
    # + the two metric slots + one per named missing input. len(missing) never
    # exceeds this, so completeness stays in [0, 1] and equals 1.0 only when
    # nothing is missing.
    checked = (
        len(_REQUIRED_TEXT_FIELDS)
        + 1
        + max(1, n_artifacts)
        + len(_METRIC_FIELDS)
        + len(notes_missing)
    )
    return ProvenanceAssessment(
        swing_id=str(record.get("swing_id", "<unknown>")),
        completeness=(checked - len(missing)) / checked,
        missing=tuple(missing),
        status=status,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: exit 1 if any record is incomplete or unreadable, else 0.

    A complete record whose swing did not reproduce is reported but does not
    fail the check: accepting it as unrecoverable is an owner decision.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    exit_code = 0
    for path in args.paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            result = assess_provenance(record)
        except (OSError, ValueError, TypeError) as exc:
            # One unreadable or malformed file must not abort a multi-file run.
            print(f"{path}: error: {exc}")
            exit_code = 1
            continue
        print(
            f"{path}: swing={result.swing_id} completeness={result.completeness:.2f} "
            f"status={result.status.value} unrecoverable={result.unrecoverable}"
        )
        if result.missing:
            print(f"  missing: {', '.join(result.missing)}")
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
