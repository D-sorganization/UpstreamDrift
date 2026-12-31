"""Log of every reading of held-out outcomes by the open-data rung (#17184).

The rung takes whole-swing exclusions from its caller, so it could be rerun with
exclusions chosen after the outcomes were seen. The log beside the run makes that
visible: a reading is recorded before the outcome source is called, and a run is
exploratory when the log already holds a reading of another dataset manifest,
exclusion list or prediction seal.

It is not :func:`~..sealing.record_unblinding`, which needs a sealed study
manifest with a study plan; this rung has none, and its record has no place for
the exclusion list. It is a guard rail only: deleting the log, or pointing a
rerun at another directory, hides the earlier readings.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.log_lock import (
    HeldLock,
    exclusive_log,
)
from src.shared.python.prediction_validation.open_data.rung2_records import (
    WHOLE_SWING_RULES,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    record_digest,
    require_records,
    require_sha256,
)

__all__ = [
    "READING_LOG_NAME",
    "Reading",
    "ReadingLog",
    "exclusion_digest",
    "record_reading",
]

READING_LOG_NAME: Final = "open-data-reading-log.json"


def exclusion_digest(declared: Mapping[str, Iterable[str]]) -> str:
    """Return the digest of the declared whole-swing exclusions.

    Every rule is listed, so a rule left out and an empty one agree, and the
    order of the swings does not matter.
    """
    return record_digest(
        {rule: sorted(set(declared.get(rule, ()))) for rule in WHOLE_SWING_RULES}
    )


@dataclass(frozen=True)
class Reading(ContractRecord):
    """What one reading of the held-out outcomes was made under.

    Attributes:
        manifest_digest: Digest of the dataset manifest.
        exclusion_digest: Digest of the declared exclusions.
        seal_digest: Digest of the sealed predictions.
    """

    manifest_digest: str
    exclusion_digest: str
    seal_digest: str

    def __post_init__(self) -> None:
        """Validate the digests."""
        for name in ("manifest_digest", "exclusion_digest", "seal_digest"):
            require_sha256(getattr(self, name), name)


@dataclass(frozen=True)
class ReadingLog(ContractRecord):
    """Every distinct reading made from one run directory, oldest first."""

    schema: ClassVar[str] = "ud-open-data-reading-log/v1"

    readings: tuple[Reading, ...]

    def __post_init__(self) -> None:
        """Refuse an empty log or a foreign record."""
        readings = require_records(self.readings, Reading, "readings")
        if not readings:
            raise ContractError("a reading log needs at least one reading")
        self._normalise(readings=readings)

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {"readings": Reading._decode_many(values["readings"], "readings")}


def _earlier(path: Path) -> tuple[Reading, ...]:
    """Return the logged readings, refusing a log that cannot be read."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        return ReadingLog.from_dict(document).readings
    except FileNotFoundError:
        return ()
    except (OSError, ValueError) as exc:
        raise ScoringRefusedError(f"cannot read the reading log {path}: {exc}") from exc


def record_reading(directory: Path, reading: Reading) -> int:
    """Log ``reading`` and return how many logged readings differ from it.

    Call it before the outcomes are read, so that a run which fails afterwards
    still leaves its trace. An identical reading is not logged twice.

    Raises:
        ScoringRefusedError: If the log exists but cannot be read, or stays locked
            by another run.
        OSError: If the log cannot be written; the old one is then intact.
    """
    path = directory / READING_LOG_NAME
    with exclusive_log(path) as held:
        return _add_reading(path, reading, held)


def _add_reading(path: Path, reading: Reading, held: HeldLock) -> int:
    earlier = _earlier(path)
    others = sum(item != reading for item in earlier)
    if reading not in earlier:
        log = ReadingLog((*earlier, reading))
        # Replaced in one step: a crash leaves the old log or the new one.
        staged = path.with_name(f".{READING_LOG_NAME}.{os.getpid()}")
        staged.write_text(
            json.dumps(log.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            held.require_held()
        except ScoringRefusedError:
            staged.unlink()
            raise
        staged.replace(path)
    return others
