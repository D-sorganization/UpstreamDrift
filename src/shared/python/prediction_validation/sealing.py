"""Predict, seal, then unblind (epic #17175, MPL-12).

A seal is one digest over the plan, the rules, the calibration data, the raw
export digests, the plant with its configuration, its conditions and fit settings,
the fitted regression baselines, the software versions and every receipt. It is
made before held-out data is read. One log per study
directory holds three lists, to which this module only adds, one process at a time
(:mod:`~.log_lock`). The log is a plain file that somebody can edit or delete. Every
run of the sealing that got to see the calibration noise writes the rules it used
(:mod:`~.sealed_rules`). An opening is written before held-out data is loaded, so a
load that fails still leaves its trace; a reading is written once the content is known.
Data that was opened before under another seal can only be scored as exploratory, and
the log refuses a stated evidence use or a stated change of the rules that its own
entries contradict.

What this cannot detect: a deleted log together with a new seal, a second attempt
in a new directory, held-out files opened outside this software, or a consistently
invented set of records. A load that failed may also be repeated under the same
seal and stays confirmatory: the predictions were fixed before either, and the log
and the report count the failed one. The seal and the log prove an order only to
someone who received the manifest digest before the unblinding.
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self

from src.shared.python.prediction_validation.baselines import KinematicRegression
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.log_lock import (
    HeldLock,
    exclusive_log,
)
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.shared.python.prediction_validation.sealed_rules import (
    RuleChange,
    SealEntry,
    rule_changes,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    record_digest,
    require_enum,
    require_records,
    require_sha256,
    require_text,
    unique_keys,
)

__all__ = [
    "SEALING_SCHEMA_NAME",
    "UNBLINDING_LOG_NAME",
    "EvidenceUse",
    "SealedPredictions",
    "UnblindingLog",
    "UnblindingOpening",
    "UnblindingRecord",
    "completed_reading",
    "current_log_digest",
    "open_unblinding",
    "read_unblinding_log",
    "record_seal",
    "record_unblinding",
    "require_consistent_log",
    "require_logged",
    "require_sealed_rules",
    "sealed_rule_changes",
    "software_versions",
]

SEALING_SCHEMA_NAME: Final = "prediction-sealing-v1"
#: Distributions besides Python whose version can change the last digits.
_NUMERICAL_DISTRIBUTIONS: Final = ("numpy", "scipy")
#: File name of the log, beside the manifest.
UNBLINDING_LOG_NAME: Final = "prediction-unblinding-log.json"


class EvidenceUse(StrEnum):
    """Whether held-out data tests a prediction or only explores it."""

    CONFIRMATORY = "confirmatory"
    EXPLORATORY = "exploratory"


def software_versions() -> dict[str, str]:
    """Return the versions of Python, NumPy and SciPy that run here."""
    return {
        "python": platform.python_version(),
        **{name: version(name) for name in _NUMERICAL_DISTRIBUTIONS},
    }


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


def _checked_versions(value: object) -> Mapping[str, str]:
    names = {"python", *_NUMERICAL_DISTRIBUTIONS}
    if not isinstance(value, Mapping) or set(value) != names:
        raise ContractError(f"software_versions must name exactly {sorted(names)}")
    return MappingProxyType(
        {name: require_text(value[name], f"{name} version") for name in sorted(names)}
    )


def _checked_regressions(value: object) -> Mapping[str, KinematicRegression]:
    if not isinstance(value, Mapping) or not value:
        raise ContractError("baseline_regressions must map quantities to models")
    for quantity, model in value.items():
        require_text(quantity, "baseline_regressions quantity")
        if not isinstance(model, KinematicRegression):
            raise ContractError(f"baseline_regressions[{quantity!r}] is not a model")
    return MappingProxyType(dict(value))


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
        plant_identity: :func:`~.plant.plant_identity` of the plant that predicted.
        conditions_digest: Digest of the condition parameters of every shaft.
        settings_digest: Digest of the fit settings and the number of draws.
        software_versions: Versions of Python, NumPy and SciPy that predicted.
        baseline_regressions: Fitted kinematic regression of each quantity, from
            which the scorecard computes the baseline of every scored unit.
        plant_rules_digest: Digest of what the readiness ledger says about the plant
            and the findings on its path, see
            :func:`~.prerequisites.plant_rules_digest`.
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
    plant_identity: str
    conditions_digest: str
    settings_digest: str
    software_versions: Mapping[str, str] = field(hash=False)
    baseline_regressions: Mapping[str, KinematicRegression] = field(hash=False)
    plant_rules_digest: str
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
            "plant_identity",
            "conditions_digest",
            "settings_digest",
            "plant_rules_digest",
            "manifest_digest",
        ):
            require_sha256(getattr(self, name), name)
        if self.prior_unblinding_digest is not None:
            require_sha256(self.prior_unblinding_digest, "prior_unblinding_digest")
        self._normalise(
            receipt_digests=_digests(
                self.receipt_digests, "receipt_digests", minimum=1
            ),
            software_versions=_checked_versions(self.software_versions),
            baseline_regressions=_checked_regressions(self.baseline_regressions),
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
        body["software_versions"] = dict(fields["software_versions"])
        models = _checked_regressions(fields["baseline_regressions"])
        body["baseline_regressions"] = {q: m.to_dict() for q, m in models.items()}
        return cls(**fields, manifest_digest=record_digest(body))

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        models = {
            quantity: KinematicRegression.from_dict(document)
            for quantity, document in values["baseline_regressions"].items()
        }
        return {**values, "baseline_regressions": models}


@dataclass(frozen=True)
class UnblindingOpening(ContractRecord):
    """Held-out data is about to be loaded under one seal.

    Attributes:
        study_id: Study the data belongs to.
        manifest_digest: Seal the predictions were made under.
        data_manifest_digest: Digest of the study's data manifest.
        export_digests: Digest of every raw export in that manifest, sorted. Which
            of them hold held-out data is not known before they are read, so two
            studies that share any export count as sharing data.
    """

    study_id: str
    manifest_digest: str
    data_manifest_digest: str
    export_digests: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_text(self.study_id, "study_id")
        require_sha256(self.manifest_digest, "manifest_digest")
        require_sha256(self.data_manifest_digest, "data_manifest_digest")
        exports = _digests(self.export_digests, "export_digests", minimum=1)
        self._normalise(export_digests=tuple(sorted(set(exports))))

    def shares_data_with(self, other: UnblindingOpening) -> bool:
        """Whether both may load data of one study or of one raw export."""
        return (
            self.study_id == other.study_id
            or self.data_manifest_digest == other.data_manifest_digest
            or not set(self.export_digests).isdisjoint(other.export_digests)
        )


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
    """Every seal, opening and reading of held-out data in one directory.

    Attributes:
        seals: Runs of the sealing that reported calibration noise, oldest first.
        openings: Announced loads, oldest first.
        records: Completed readings, oldest first.

    Raises:
        ContractError: If an opening was never sealed or a reading never opened, or if
            an entry states another evidence use or other changes of the rules than
            the entries before it give.
    """

    schema: ClassVar[str] = "ud-unblinding-log/v1"

    seals: tuple[SealEntry, ...]
    openings: tuple[UnblindingOpening, ...]
    records: tuple[UnblindingRecord, ...]

    def __post_init__(self) -> None:
        """Validate the fields and derive every conclusion of the entries again."""
        seals = require_records(self.seals, SealEntry, "seals")
        openings = require_records(self.openings, UnblindingOpening, "openings")
        records = require_records(self.records, UnblindingRecord, "records")
        if not seals:
            raise ContractError("an unblinding log needs at least one seal")
        self._normalise(seals=seals, openings=openings, records=records)
        for index, seal in enumerate(seals):
            if seal.rule_changes != rule_changes(seal, seals[:index]):
                raise ContractError(
                    f"seal {index} of the log states other changes of the rules than "
                    "the entries before it give"
                )
        sealed = {seal.manifest_digest for seal in seals}
        if any(item.manifest_digest not in sealed for item in openings):
            raise ContractError("an opening of the log has no seal in it")
        for index, record in enumerate(records):
            if record.evidence_use is not self._use_of(record, records[:index]):
                raise ContractError(
                    f"reading {index} of the log is not {record.evidence_use.value} "
                    "by the entries before it"
                )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            "seals": SealEntry._decode_many(values["seals"], "seals"),
            "openings": UnblindingOpening._decode_many(values["openings"], "openings"),
            "records": UnblindingRecord._decode_many(values["records"], "records"),
        }

    def evidence_use(self, reading: UnblindingRecord) -> EvidenceUse:
        """Return what a reading appended to this log may be used for.

        It is exploratory if data it shares was opened earlier under another seal,
        or read earlier with any other content.

        Raises:
            ContractError: If the log has no opening under the reading's seal.
        """
        return self._use_of(reading, self.records)

    def _use_of(
        self, reading: UnblindingRecord, earlier: tuple[UnblindingRecord, ...]
    ) -> EvidenceUse:
        seals = [item.manifest_digest for item in self.openings]
        if reading.manifest_digest not in seals:
            raise ContractError("a reading of the log was never opened")
        first = seals.index(reading.manifest_digest)
        seen = any(
            item.shares_data_with(self.openings[first])
            for item in self.openings[:first]
        ) or any(item.shares_data_with(reading) for item in earlier)
        return EvidenceUse.EXPLORATORY if seen else EvidenceUse.CONFIRMATORY

    def failed_openings(self, manifest_digest: str) -> int:
        """Return how many loads under this seal ended without a reading."""
        opened = sum(o.manifest_digest == manifest_digest for o in self.openings)
        completed = any(r.manifest_digest == manifest_digest for r in self.records)
        return opened - int(completed)

    def holds(self, digest: str) -> bool:
        """Whether ``digest`` is that of this log now or at an earlier time."""
        return any(
            UnblindingLog(
                self.seals[:sealed], self.openings[:opened], self.records[:read]
            ).digest()
            == digest
            for sealed in range(1, len(self.seals) + 1)
            for opened in range(len(self.openings) + 1)
            for read in range(len(self.records) + 1)
            if self._is_state(sealed, opened, read)
        )

    def _is_state(self, sealed: int, opened: int, read: int) -> bool:
        """Whether the first entries of each list need none of the later ones."""
        seals = {item.manifest_digest for item in self.seals[:sealed]}
        opens = {item.manifest_digest for item in self.openings[:opened]}
        reads = {item.manifest_digest for item in self.records[:read]}
        return opens <= seals and reads <= opens


def _log_document(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return json.loads(text, object_pairs_hook=unique_keys)


def read_unblinding_log(directory: Path) -> UnblindingLog | None:
    """Return the log of ``directory``, or ``None`` if there is none.

    Raises:
        ScoringRefusedError: If the file exists but cannot be read.
    """
    path = directory / UNBLINDING_LOG_NAME
    try:
        return UnblindingLog.from_dict(_log_document(path))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as exc:
        raise ScoringRefusedError(
            f"cannot read the unblinding log {path}: {exc}"
        ) from exc


def current_log_digest(directory: Path) -> str | None:
    """Return the digest a new seal records for the log, or ``None``."""
    log = read_unblinding_log(directory)
    return None if log is None else log.digest()


def require_consistent_log(directory: Path, manifest: SealedPredictions) -> None:
    """Refuse a log that lost this seal or an entry it was sealed after.

    Raises:
        ScoringRefusedError: If the log is missing, has no entry of this seal, or no
            longer starts with the entries that the manifest names.
    """
    _logged(directory, manifest)


def _logged(directory: Path, manifest: SealedPredictions) -> UnblindingLog:
    """Return the log that the manifest was sealed into, or refuse as above."""
    log = read_unblinding_log(directory)
    if log is None:
        raise ScoringRefusedError(
            f"there is no {UNBLINDING_LOG_NAME} beside the manifest; sealing writes it"
        )
    claimed = manifest.prior_unblinding_digest
    if claimed is not None and not log.holds(claimed):
        raise ScoringRefusedError(
            "the unblinding log does not contain the entries that the manifest names"
        )
    if all(item.manifest_digest != manifest.manifest_digest for item in log.seals):
        raise ScoringRefusedError(
            f"{UNBLINDING_LOG_NAME} has no entry of this seal, which sealing writes"
        )
    return log


def record_seal(directory: Path, entry: SealEntry) -> SealEntry:
    """Log the rules a run of the sealing used, with what changed since earlier ones.

    Args:
        directory: Directory of the log; it is made if it does not exist.
        entry: The run, see :meth:`~.sealed_rules.SealEntry.of`.

    Raises:
        ScoringRefusedError: If the log cannot be read or stays locked.
        OSError: If the log cannot be written; the old one is then intact.
    """
    directory.mkdir(parents=True, exist_ok=True)
    with exclusive_log(directory / UNBLINDING_LOG_NAME) as held:
        log = read_unblinding_log(directory)
        seals = () if log is None else log.seals
        openings = () if log is None else log.openings
        records = () if log is None else log.records
        entry = replace(entry, rule_changes=rule_changes(entry, seals))
        _write_log(directory, UnblindingLog((*seals, entry), openings, records), held)
    return entry


def sealed_rule_changes(
    directory: Path, manifest: SealedPredictions
) -> tuple[RuleChange, ...]:
    """Return what the log says was changed in the rules before this seal.

    Raises:
        ScoringRefusedError: As :func:`require_consistent_log`.
    """
    return _own_seal(directory, manifest).rule_changes


def _own_seal(directory: Path, manifest: SealedPredictions) -> SealEntry:
    seals = _logged(directory, manifest).seals
    return next(s for s in seals if s.manifest_digest == manifest.manifest_digest)


def require_sealed_rules(
    directory: Path, manifest: SealedPredictions, expected: SealEntry
) -> None:
    """Refuse a log whose entry of this seal states other rules than the study has.

    Args:
        directory: Directory of the log.
        manifest: Seal of the predictions.
        expected: The entry that the signed documents of the study give.

    Raises:
        ScoringRefusedError: If they differ, or as :func:`require_consistent_log`.
    """
    own = replace(_own_seal(directory, manifest), rule_changes=())
    if own != expected:
        raise ScoringRefusedError(
            f"{UNBLINDING_LOG_NAME} states other rules for this seal than the study "
            "documents"
        )


def open_unblinding(
    directory: Path, manifest: SealedPredictions, export_digests: tuple[str, ...]
) -> None:
    """Log that held-out data is about to be loaded under ``manifest``.

    Call it before the first byte is read. Another load after a completed reading
    under the same seal adds nothing, because the data is known to be seen.

    Args:
        directory: Directory of the log.
        manifest: Seal of the predictions.
        export_digests: Digest of every raw export of the study.

    Raises:
        ScoringRefusedError: If the log cannot be read, lacks an entry the manifest
            names, or stays locked by another scoring.
        OSError: If the log cannot be written; nothing may be loaded then.
    """
    opening = _opening(manifest, export_digests)
    with exclusive_log(directory / UNBLINDING_LOG_NAME) as held:
        log = _logged(directory, manifest)
        records = log.records
        if any(item.manifest_digest == manifest.manifest_digest for item in records):
            return
        _write_log(directory, replace(log, openings=(*log.openings, opening)), held)


def _opening(
    manifest: SealedPredictions, export_digests: tuple[str, ...]
) -> UnblindingOpening:
    return UnblindingOpening(
        study_id=manifest.study_id,
        manifest_digest=manifest.manifest_digest,
        data_manifest_digest=manifest.data_manifest_digest,
        export_digests=export_digests,
    )


def record_unblinding(
    directory: Path,
    manifest: SealedPredictions,
    held_out_digest: str,
    held_out_sources: tuple[str, ...],
) -> UnblindingRecord:
    """Complete an opening: log what was read, with its evidence use.

    Reading the same data again under the same seal changes nothing and returns
    the first record.

    Raises:
        ScoringRefusedError: If the log cannot be read, lacks an entry the manifest
            names, has no opening under this seal, or stays locked by another scoring.
        OSError: If the log cannot be written; the old one is then intact.
    """
    reading = UnblindingRecord(
        study_id=manifest.study_id,
        manifest_digest=manifest.manifest_digest,
        plan_digest=manifest.plan_digest,
        preregistration_digest=manifest.preregistration_digest,
        held_out_digest=held_out_digest,
        held_out_sources=held_out_sources,
        evidence_use=EvidenceUse.CONFIRMATORY,
    )
    with exclusive_log(directory / UNBLINDING_LOG_NAME) as held:
        log = _logged(directory, manifest)
        if not log.openings:
            raise ScoringRefusedError("held-out data was read without opening the log")
        for record in log.records:
            if record.is_same_reading(reading):
                return record
        reading = replace(reading, evidence_use=log.evidence_use(reading))
        _write_log(directory, replace(log, records=(*log.records, reading)), held)
    return reading


def completed_reading(
    directory: Path, manifest: SealedPredictions, held_out_digest: str | None = None
) -> UnblindingRecord:
    """Return the first logged reading under ``manifest``, without writing anything.

    Args:
        directory: Directory of the log.
        manifest: Seal of the predictions.
        held_out_digest: Content the reading must have had; any by default.

    Raises:
        ScoringRefusedError: If the log cannot be read, lacks an entry the manifest
            names, or holds no such reading. Computing a result again is then not
            possible, because it would be a new reading.
    """
    for record in _logged(directory, manifest).records:
        if record.manifest_digest == manifest.manifest_digest and (
            held_out_digest in (None, record.held_out_digest)
        ):
            return record
    what = "" if held_out_digest is None else " of this held-out data"
    raise ScoringRefusedError(
        f"{UNBLINDING_LOG_NAME} holds no completed reading{what} under this seal, so "
        "there is no result to compute again"
    )


def require_logged(
    directory: Path,
    manifest: SealedPredictions,
    record: UnblindingRecord,
    export_digests: tuple[str, ...],
) -> None:
    """Refuse a record of a reading that the log on disk does not hold.

    Args:
        directory: Directory of the log.
        manifest: Seal the reading is said to be made under.
        record: Statement about the reading, evidence use included.
        export_digests: Digest of every raw export of the study.

    Raises:
        ScoringRefusedError: If the record names another seal, study, plan or
            document than ``manifest``, or is not in the log exactly as given, or
            the opening behind it names other raw exports.
    """
    for name in (
        "manifest_digest",
        "study_id",
        "plan_digest",
        "preregistration_digest",
    ):
        if getattr(record, name) != getattr(manifest, name):
            raise ScoringRefusedError(f"the unblinding record has another {name}")
    log = _logged(directory, manifest)
    if record not in log.records:
        raise ScoringRefusedError(
            f"the unblinding record is not in {UNBLINDING_LOG_NAME} of the study"
        )
    if _opening(manifest, export_digests) not in log.openings:
        raise ScoringRefusedError("the log has no opening of the study's raw exports")


def _write_log(directory: Path, log: UnblindingLog, held: HeldLock) -> None:
    """Replace the log in one step, so a crash leaves the old or the new one.

    Raises:
        ScoringRefusedError: If the lock is no longer held; the log is then unchanged.
    """
    text = json.dumps(log.to_dict(), indent=2, sort_keys=True, allow_nan=False)
    handle, name = tempfile.mkstemp(prefix=".unblinding-", dir=directory)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        held.require_held()
        os.replace(name, directory / UNBLINDING_LOG_NAME)
    except (OSError, ScoringRefusedError):
        Path(name).unlink(missing_ok=True)
        raise
