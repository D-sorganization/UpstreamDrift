"""Find ledger runs by the raw C3D identity declared by an intact receipt."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from threading import Event
from typing import Never

from src.shared.python.contracts import postcondition, precondition
from src.shared.python.motion_matching.evidence_integrity import is_real_sha256
from src.shared.python.motion_matching.ledger_schema import LedgerRow

_RECEIPT_LIMIT = 4 * 1024 * 1024


class LookupCancelled(Exception):
    """The caller discarded this scan before it completed."""


@dataclass(frozen=True)
class CaptureLookup:
    """Disjoint outcomes for one snapshot, retaining only matching ledger rows."""

    reference: str
    matches: tuple[LedgerRow, ...]
    different: int
    unspecified: int
    unverified: int

    @property
    def total(self) -> int:
        """Number of ledger rows considered, including absent receipts."""
        return len(self.matches) + self.different + self.unspecified + self.unverified


def _check_stop(stop: Event) -> None:
    if stop.is_set():
        raise LookupCancelled


def _capture_digest(recording: Path, stop: Event) -> str:
    if recording.suffix.lower() != ".c3d" or not recording.is_file():
        raise ValueError("Choose a local C3D file.")
    initial = recording.stat()
    digest = hashlib.sha256()
    with recording.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            _check_stop(stop)
            if block.startswith(
                b"version https://git-lfs.github.com/spec/v1"
            ) and stream.tell() == len(block):
                raise ValueError("Download the recording before searching.")
            digest.update(block)
    final = recording.stat()
    if (
        not initial.st_size
        or initial.st_size != final.st_size
        or initial.st_mtime_ns != final.st_mtime_ns
        or initial.st_ino != final.st_ino
    ):
        raise ValueError("Empty or changing recording.")
    return digest.hexdigest()


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate receipt field.")
    return fields


def _reject_constant(_value: str) -> Never:
    raise ValueError("Invalid JSON number.")


def _declared_capture(root: Path, row: LedgerRow) -> str | None:
    path = (root / row.receipt_path).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Receipt outside the local ledger workspace.")
    with path.open("rb") as stream:
        raw = stream.read(_RECEIPT_LIMIT + 1)
    if (
        len(raw) > _RECEIPT_LIMIT
        or hashlib.sha256(raw).hexdigest() != row.sha256.lower()
    ):
        raise ValueError("Unable to verify receipt.")
    doc = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_fields,
        parse_constant=_reject_constant,
    )
    if not isinstance(doc, dict):
        raise ValueError("Expected a receipt object.")
    if "capture_sha256" not in doc:
        return None
    value = doc["capture_sha256"]
    if not isinstance(value, str) or not is_real_sha256(value):
        raise ValueError("Invalid capture identity.")
    return value.strip().lower()


@precondition(
    lambda root, recording, rows, stop: (
        isinstance(root, Path) and isinstance(recording, Path)
    )
)
@postcondition(lambda result: isinstance(result, CaptureLookup))
def find_capture(
    root: Path, recording: Path, rows: Sequence[LedgerRow], stop: Event
) -> CaptureLookup:
    """Match raw bytes, never labels, nested model hashes or approximate motion."""
    _check_stop(stop)
    workspace = root.resolve(strict=True)
    target = _capture_digest(recording, stop)
    matches = []
    different = unspecified = unverified = 0
    for row in rows:
        _check_stop(stop)
        try:
            declared = _declared_capture(workspace, row)
        except (OSError, ValueError, RuntimeError, OverflowError):
            unverified += 1
            continue
        if declared is None:
            unspecified += 1
        elif declared == target:
            matches.append(row)
        else:
            different += 1
    _check_stop(stop)
    result = CaptureLookup(
        target[:10], tuple(matches), different, unspecified, unverified
    )
    if result.total != len(rows):
        raise RuntimeError("Ledger changed during lookup.")
    return result
