"""Predict, seal, then unblind (epic #17175, MPL-12).

A seal is one digest over the plan, the rules, the calibration data, the raw
export digests and every receipt. It is made before held-out data is read. Each
reading of held-out data is appended to one log per study directory. Data that
was read before under another seal can only be scored as exploratory.

What this cannot detect: a deleted log together with a new seal, held-out files
opened outside this software, or a consistently invented set of records. The
seal and the log prove an order only to someone who received the manifest digest
before the unblinding.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Final, Self

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    record_digest,
    require_enum,
    require_records,
    require_sha256,
    require_text,
)

__all__ = [
    "SEALING_SCHEMA_NAME",
    "UNBLINDING_LOG_NAME",
    "EvidenceUse",
    "SealedPredictions",
    "UnblindingLog",
    "UnblindingRecord",
    "current_log_digest",
    "read_unblinding_log",
    "record_unblinding",
    "require_consistent_log",
]

SEALING_SCHEMA_NAME: Final = "prediction-sealing-v1"
#: File name of the log, beside the manifest.
UNBLINDING_LOG_NAME: Final = "prediction-unblinding-log.json"


class EvidenceUse(StrEnum):
    """Whether held-out data tests a prediction or only explores it."""

    CONFIRMATORY = "confirmatory"
    EXPLORATORY = "exploratory"


def _digests(value: object, name: str, *, minimum: int) -> tuple[str, ...]:
    if not isinstance(value, list | tuple) or len(value) < minimum:
        raise ContractError(f"{name} needs at least {minimum} digests, got {value!r}")
    return tuple(require_sha256(item, name) for item in value)


@dataclass(frozen=True)
class _SealingRecord(ContractRecord):
    """Record of the shared sealing schema."""

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the record after validating it against the JSON schema.

        Raises:
            ContractError: If the document violates the schema or a rule here.
        """
        validate_document(SEALING_SCHEMA_NAME, document)
        return super().from_dict(document)


@dataclass(frozen=True)
class SealedPredictions(_SealingRecord):
    """Everything that was fixed before held-out data was read.

    Attributes:
        study_id: Study of the plan.
        plan_digest: Body digest of the signed study plan.
        preregistration_digest: Body digest of the signed pre-registration.
        software_rung_digest: Scorecard digest of the synthetic self-check.
        data_manifest_digest: Digest of the raw exports and the exclusions.
        calibration_digest: Digest of the calibration records and kinematics.
        receipt_digests: One digest per golfer and held-out shaft, in plan order.
        prior_unblinding_digest: Digest of the unblinding log as it was at
            sealing, or ``None`` if there was none.
        manifest_digest: Digest of all fields above.

    Raises:
        ContractError: If ``manifest_digest`` is not that of the other fields.
    """

    schema: ClassVar[str] = "ud-sealed-predictions/v1"

    study_id: str
    plan_digest: str
    preregistration_digest: str
    software_rung_digest: str
    data_manifest_digest: str
    calibration_digest: str
    receipt_digests: tuple[str, ...]
    prior_unblinding_digest: str | None
    manifest_digest: str

    def __post_init__(self) -> None:
        """Validate the fields and the digest over them."""
        require_text(self.study_id, "study_id")
        for name in (
            "plan_digest",
            "preregistration_digest",
            "software_rung_digest",
            "data_manifest_digest",
            "calibration_digest",
            "manifest_digest",
        ):
            require_sha256(getattr(self, name), name)
        if self.prior_unblinding_digest is not None:
            require_sha256(self.prior_unblinding_digest, "prior_unblinding_digest")
        self._normalise(
            receipt_digests=_digests(self.receipt_digests, "receipt_digests", minimum=1)
        )
        body = self.to_dict()
        del body["manifest_digest"]
        if self.manifest_digest != record_digest(body):
            raise ContractError("the manifest digest does not match the sealed fields")

    @classmethod
    def seal(cls, **fields: Any) -> Self:
        """Return the sealed record of every field but ``manifest_digest``."""
        body = {"schema": cls.schema, **fields}
        body["receipt_digests"] = list(fields["receipt_digests"])
        return cls(**fields, manifest_digest=record_digest(body))


@dataclass(frozen=True)
class UnblindingRecord(_SealingRecord):
    """One reading of held-out data.

    Attributes:
        study_id: Study the data belongs to.
        manifest_digest: Seal the predictions were made under.
        plan_digest: Body digest of the study plan.
        preregistration_digest: Body digest of the pre-registration.
        held_out_digest: Digest of the records and kinematics that were read.
        held_out_sources: Raw export digests those records name, sorted.
        evidence_use: ``confirmatory`` or ``exploratory``.
    """

    schema: ClassVar[str] = "ud-unblinding-record/v1"

    study_id: str
    manifest_digest: str
    plan_digest: str
    preregistration_digest: str
    held_out_digest: str
    held_out_sources: tuple[str, ...]
    evidence_use: EvidenceUse

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_text(self.study_id, "study_id")
        for name in (
            "manifest_digest",
            "plan_digest",
            "preregistration_digest",
            "held_out_digest",
        ):
            require_sha256(getattr(self, name), name)
        sources = _digests(self.held_out_sources, "held_out_sources", minimum=0)
        self._normalise(
            held_out_sources=tuple(sorted(set(sources))),
            evidence_use=require_enum(EvidenceUse, self.evidence_use, "evidence_use"),
        )

    def is_same_reading(self, other: UnblindingRecord) -> bool:
        """Whether both read the same data under the same seal."""
        return (self.manifest_digest, self.held_out_digest) == (
            other.manifest_digest,
            other.held_out_digest,
        )

    def shares_data_with(self, other: UnblindingRecord) -> bool:
        """Whether both read data of one study, one content or one raw export."""
        return (
            self.study_id == other.study_id
            or self.held_out_digest == other.held_out_digest
            or not set(self.held_out_sources).isdisjoint(other.held_out_sources)
        )


@dataclass(frozen=True)
class UnblindingLog(_SealingRecord):
    """Every reading of held-out data in one directory, oldest first."""

    schema: ClassVar[str] = "ud-unblinding-log/v1"

    records: tuple[UnblindingRecord, ...]

    def __post_init__(self) -> None:
        """Validate the fields."""
        records = require_records(self.records, UnblindingRecord, "records")
        if not records:
            raise ContractError("an unblinding log needs at least one record")
        self._normalise(records=records)

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        records = UnblindingRecord._decode_many(values["records"], "records")
        return {"records": records}


def read_unblinding_log(directory: Path) -> UnblindingLog | None:
    """Return the log of ``directory``, or ``None`` if there is none.

    Raises:
        ScoringRefusedError: If the file exists but cannot be read.
    """
    path = directory / UNBLINDING_LOG_NAME
    try:
        return UnblindingLog.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ScoringRefusedError(
            f"cannot read the unblinding log {path}: {exc}"
        ) from exc


def current_log_digest(directory: Path) -> str | None:
    """Return the digest a new seal records for the log, or ``None``."""
    log = read_unblinding_log(directory)
    return None if log is None else log.digest()


def require_consistent_log(directory: Path, manifest: SealedPredictions) -> None:
    """Refuse a log that lost the readings the manifest was sealed after.

    Raises:
        ScoringRefusedError: If the manifest names an earlier unblinding and the
            log is missing or no longer starts with it.
    """
    claimed = manifest.prior_unblinding_digest
    log = read_unblinding_log(directory)
    if claimed is None:
        return
    if log is None:
        raise ScoringRefusedError(
            "the manifest names an earlier unblinding, but there is no "
            f"{UNBLINDING_LOG_NAME} beside it"
        )
    prefixes = (
        UnblindingLog(log.records[: count + 1]).digest()
        for count in range(len(log.records))
    )
    if claimed not in prefixes:
        raise ScoringRefusedError(
            "the unblinding log does not contain the readings that the manifest names"
        )


def record_unblinding(
    directory: Path,
    manifest: SealedPredictions,
    held_out_digest: str,
    held_out_sources: tuple[str, ...],
) -> UnblindingRecord:
    """Append one reading to the log and return it with its evidence use.

    Reading the same data again under the same seal changes nothing and returns
    the first record. A reading is exploratory if any earlier one was of the same
    study, the same content or one of the same raw exports.

    Raises:
        ScoringRefusedError: If the log cannot be read, or lacks a reading the
            manifest names.
        OSError: If the log cannot be written; the old one is then intact.
    """
    require_consistent_log(directory, manifest)
    log = read_unblinding_log(directory)
    earlier = () if log is None else log.records
    reading = UnblindingRecord(
        study_id=manifest.study_id,
        manifest_digest=manifest.manifest_digest,
        plan_digest=manifest.plan_digest,
        preregistration_digest=manifest.preregistration_digest,
        held_out_digest=held_out_digest,
        held_out_sources=held_out_sources,
        evidence_use=EvidenceUse.CONFIRMATORY,
    )
    for record in earlier:
        if record.is_same_reading(reading):
            return record
    if any(record.shares_data_with(reading) for record in earlier):
        reading = replace(reading, evidence_use=EvidenceUse.EXPLORATORY)
    _write_log(directory, UnblindingLog((*earlier, reading)))
    return reading


def _write_log(directory: Path, log: UnblindingLog) -> None:
    """Replace the log in one step, so a crash leaves the old or the new one."""
    text = json.dumps(log.to_dict(), indent=2, sort_keys=True, allow_nan=False)
    handle, name = tempfile.mkstemp(prefix=".unblinding-", dir=directory)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, directory / UNBLINDING_LOG_NAME)
    except OSError:
        Path(name).unlink(missing_ok=True)
        raise
