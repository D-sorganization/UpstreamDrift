"""Records of a paired study checked against its plan (epic #17175, MPL-12).

The plan says which shots must exist. Every one of them is either present for
every scored quantity or carries a registered exclusion that was written down at
collection time, before unblinding. Anything else is refused with the list of
missing shots, so a subset of the data cannot pass for all of it.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.schema_validation import (
    validate_document,
)
from src.shared.python.prediction_validation.study_plan import BlockPlan, StudyPlan
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    SplitRole,
    is_synthetic_dataset,
    record_digest,
    require_finite_mapping,
    require_records,
    require_sha256,
    require_text,
)

__all__ = [
    "MISSING_QUANTITY",
    "SHOT_EXCLUSION_RULES",
    "STUDY_DATA_SCHEMA_NAME",
    "RawExport",
    "ShotExclusion",
    "StudyDataManifest",
    "StudyRecords",
    "VisitRecords",
    "check_study_records",
    "listed",
    "verify_raw_exports",
]

STUDY_DATA_SCHEMA_NAME: Final = "prediction-study-data-v1"
#: Rule that excludes one quantity of a shot; the others exclude the whole shot.
MISSING_QUANTITY: Final = "missing_quantity"
#: Pre-registered rules that can remove a single shot. Each is decided from the
#: instrument's status or the capture gates, never from an outcome value.
SHOT_EXCLUSION_RULES: Final[frozenset[str]] = frozenset(
    {MISSING_QUANTITY, "unregistered_shot", "capture_not_admitted"}
)
_LISTED: Final = 10
_CHUNK_BYTES: Final = 1 << 20


def listed(names: Iterable[str]) -> str:
    """Return the first names in order and how many more there are."""
    ordered = sorted(set(names))
    more = len(ordered) - _LISTED
    return ", ".join(ordered[:_LISTED]) + (f" and {more} more" if more > 0 else "")


@dataclass(frozen=True)
class RawExport(ContractRecord):
    """One raw instrument export file and its SHA-256 at collection time."""

    name: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.name, "name")
        require_sha256(self.sha256, "sha256")


@dataclass(frozen=True)
class ShotExclusion(ContractRecord):
    """One planned shot without a usable record.

    Attributes:
        shot_id: Planned shot, see :meth:`~.study_plan.BlockPlan.shot_ids`.
        quantity: The missing quantity for ``missing_quantity``, else ``None``.
        rule: Id of a pre-registered rule in :data:`SHOT_EXCLUSION_RULES`.
    """

    shot_id: str
    quantity: str | None
    rule: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.shot_id, "shot_id")
        if self.rule not in SHOT_EXCLUSION_RULES:
            raise ContractError(
                f"{self.rule!r} cannot exclude a shot; allowed: "
                f"{sorted(SHOT_EXCLUSION_RULES)}"
            )
        if (self.rule == MISSING_QUANTITY) != (self.quantity is not None):
            raise ContractError(f"only {MISSING_QUANTITY} names a quantity")


@dataclass(frozen=True)
class StudyDataManifest(ContractRecord):
    """What was collected, written down at collection time and before sealing.

    It holds no outcome value. The seal pins its digest, so neither an export
    nor an exclusion can change once predictions exist.

    Attributes:
        plan_digest: Body digest of the signed plan that was followed.
        exports: Raw instrument export files of both split roles.
        exclusions: Planned shots without a usable record.
    """

    schema: ClassVar[str] = "ud-study-data-manifest/v1"

    plan_digest: str
    exports: tuple[RawExport, ...]
    exclusions: tuple[ShotExclusion, ...]

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_sha256(self.plan_digest, "plan_digest")
        exports = require_records(self.exports, RawExport, "exports")
        exclusions = require_records(self.exclusions, ShotExclusion, "exclusions")
        if not exports or len({item.name for item in exports}) != len(exports):
            raise ContractError("exports must be non-empty with unique names")
        if len({(e.shot_id, e.quantity) for e in exclusions}) != len(exclusions):
            raise ContractError("a shot is excluded twice")
        self._normalise(exports=exports, exclusions=exclusions)

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the record after validating it against the JSON schema.

        Raises:
            ContractError: If the document violates the schema or a rule here.
        """
        validate_document(STUDY_DATA_SCHEMA_NAME, document)
        return super().from_dict(document)

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return values | {
            "exports": RawExport._decode_many(values["exports"], "exports"),
            "exclusions": ShotExclusion._decode_many(
                values["exclusions"], "exclusions"
            ),
        }

    def excludes(self, shot_id: str, quantity: str) -> bool:
        """Whether this quantity of this shot was declared unusable."""
        return bool({(shot_id, None), (shot_id, quantity)} & self._excluded)

    @cached_property
    def _excluded(self) -> set[tuple[str, str | None]]:
        return {(item.shot_id, item.quantity) for item in self.exclusions}

    def counts(self) -> dict[str, int]:
        """Return the number of exclusions per rule."""
        found = Counter(item.rule for item in self.exclusions)
        return {rule: found[rule] for rule in sorted(SHOT_EXCLUSION_RULES)}


def verify_raw_exports(manifest: StudyDataManifest, directory: Path) -> None:
    """Hash the export files again and compare them with the manifest.

    Raises:
        ScoringRefusedError: If a file is missing or its content changed.
    """
    wrong = []
    for export in manifest.exports:
        digest = hashlib.sha256()
        try:
            with (directory / export.name).open("rb") as stream:
                while chunk := stream.read(_CHUNK_BYTES):
                    digest.update(chunk)
        except OSError as exc:
            raise ScoringRefusedError(f"cannot read export {export.name}") from exc
        if digest.hexdigest() != export.sha256:
            wrong.append(export.name)
    if wrong:
        raise ScoringRefusedError(f"raw exports changed: {listed(wrong)}")


@dataclass(frozen=True)
class StudyRecords:
    """Measurement records of one split role with the kinematics of each shot.

    Attributes:
        measurements: One record per shot and quantity.
        kinematics: Pre-registered kinematic features by shot id.
    """

    measurements: tuple[OutcomeMeasurement, ...]
    kinematics: Mapping[str, Mapping[str, float]] = field(hash=False)

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        records = require_records(self.measurements, OutcomeMeasurement, "measurements")
        if not isinstance(self.kinematics, Mapping):
            raise ContractError("kinematics must map shot ids to features")
        features = {
            shot: require_finite_mapping(values, f"kinematics of {shot}")
            for shot, values in self.kinematics.items()
        }
        object.__setattr__(self, "measurements", records)
        object.__setattr__(self, "kinematics", MappingProxyType(features))

    def digest(self) -> str:
        """Return the identity of the content, in any order.

        A repeated record is part of the identity, not an error: what was read
        must be recorded even when it turns out to be malformed.
        """
        return record_digest(
            {
                "measurements": sorted(item.digest() for item in self.measurements),
                "kinematics": {
                    shot: dict(self.kinematics[shot]) for shot in self.kinematics
                },
            }
        )

    @property
    def sources(self) -> tuple[str, ...]:
        """Raw export digests the records name, sorted."""
        return tuple(sorted({item.source_sha256 for item in self.measurements}))

    def require_role(self, role: SplitRole) -> None:
        """Refuse records of the other split role.

        Raises:
            SplitLeakError: If any record has another role.
        """
        foreign = [m.measurement_id for m in self.measurements if m.split_role != role]
        if foreign:
            raise SplitLeakError(
                f"records that are not {role.value} data: {listed(foreign)}"
            )

    def require_measured(self) -> None:
        """Refuse generated records.

        Raises:
            ScoringRefusedError: If a record's dataset is the synthetic one.
        """
        generated = [
            m.measurement_id
            for m in self.measurements
            if is_synthetic_dataset(m.dataset_id)
        ]
        if generated:
            raise ScoringRefusedError(
                "synthetic data is not evidence on the paired-study rung: "
                f"{listed(generated)}"
            )


@dataclass(frozen=True)
class VisitRecords:
    """Records of one quantity in one visit to a shaft, by planned shot order."""

    block: BlockPlan
    shaft_id: str
    quantity: str
    shots: tuple[tuple[OutcomeMeasurement, ...], ...]

    @property
    def is_ambiguous(self) -> bool:
        """Whether two records claim the same shot."""
        return any(len(matches) > 1 for matches in self.shots)

    @property
    def values(self) -> tuple[OutcomeMeasurement, ...]:
        """The record of every valid shot, in the order they were hit."""
        return tuple(matches[0] for matches in self.shots if matches)


VisitKey = tuple[str, str, str]


def check_study_records(
    plan: StudyPlan,
    preregistration: PreRegistration,
    manifest: StudyDataManifest,
    records: StudyRecords,
    role: SplitRole,
) -> Mapping[VisitKey, VisitRecords]:
    """Match the records of one role to the planned shots.

    Two records of one shot, and an epoch or instrument other than the planned
    one, are kept for the caller to judge.

    Returns:
        Visits by ``(block id, shaft id, quantity)``.

    Raises:
        SplitLeakError: If a record has the other role.
        ContractError: If a record is not planned, contradicts the plan, an
            exclusion or the raw exports, or lacks a study field or kinematics.
        ScoringRefusedError: If a planned shot is missing without an exclusion.
    """
    records.require_role(role)
    _check_manifest(plan, preregistration, manifest)
    planned = {
        shot: (block, shaft)
        for block in plan.blocks_of(role)
        for shaft in block.shaft_sequence
        for shot in block.shot_ids(shaft)
    }
    warm_up = {
        shot
        for block in plan.blocks_of(role)
        for shaft in block.shaft_sequence
        for shot in block.warm_up_ids(shaft)
    }
    quantities = preregistration.scored_quantities
    found: dict[tuple[str, str], list[OutcomeMeasurement]] = defaultdict(list)
    sources = {export.sha256 for export in manifest.exports}
    for record in records.measurements:
        if record.shot_id in warm_up:
            continue
        problem = _record_problem(record, planned, quantities, manifest, sources)
        if problem is not None:
            raise ContractError(f"{record.measurement_id}: {problem}")
        found[record.shot_id, record.quantity].append(record)
    missing = [
        f"{shot}#{quantity}"
        for shot in planned
        for quantity in quantities
        if (shot, quantity) not in found and not manifest.excludes(shot, quantity)
    ]
    if missing:
        raise ScoringRefusedError(
            f"{len(missing)} planned values are missing without a registered "
            f"exclusion: {listed(missing)}"
        )
    _check_kinematics(
        {shot for shot, _ in found},
        records,
        preregistration.kinematic_regression.features,
    )
    return {
        (block.block_id, shaft, quantity): VisitRecords(
            block,
            shaft,
            quantity,
            tuple(
                tuple(found.get((shot, quantity), ())) for shot in block.shot_ids(shaft)
            ),
        )
        for block in plan.blocks_of(role)
        for shaft in block.shaft_sequence
        for quantity in quantities
    }


def _check_manifest(
    plan: StudyPlan, preregistration: PreRegistration, manifest: StudyDataManifest
) -> None:
    if manifest.plan_digest != plan.body_digest():
        raise ContractError("the data manifest belongs to another study plan")
    registered = {rule.id for rule in preregistration.exclusions}
    shots = {
        shot
        for block in plan.blocks
        for shaft in block.shaft_sequence
        for shot in block.shot_ids(shaft)
    }
    for item in manifest.exclusions:
        if item.rule not in registered:
            raise ContractError(f"exclusion rule {item.rule!r} is not registered")
        if item.shot_id not in shots:
            raise ContractError(f"excluded shot {item.shot_id!r} was not planned")


def _record_problem(
    record: OutcomeMeasurement,
    planned: Mapping[str, tuple[BlockPlan, str]],
    quantities: Sequence[str],
    manifest: StudyDataManifest,
    sources: set[str],
) -> str | None:
    """Return why a record does not fit the plan, or ``None``."""
    unset = [
        name
        for name in ("block_id", "epoch_id", "instrument_id")
        if getattr(record, name) is None
    ]
    if unset:
        return f"a paired study needs {unset}"
    if record.shot_id not in planned or record.quantity not in quantities:
        return "not a planned shot and quantity"
    block, shaft = planned[record.shot_id]
    stated = (record.block_id, record.subject_id, record.condition_id)
    if stated != (block.block_id, block.golfer_id, shaft):
        return f"block, golfer and shaft {stated} are not the planned ones"
    if manifest.excludes(record.shot_id, record.quantity):
        return "excluded at collection, yet it has a value"
    if record.source_sha256 not in sources:
        return "its raw export is not in the data manifest"
    return None


def _check_kinematics(
    shots: Iterable[str], records: StudyRecords, features: Sequence[str]
) -> None:
    absent = [
        shot
        for shot in shots
        if not set(features) <= set(records.kinematics.get(shot, {}))
    ]
    if absent:
        raise ContractError(
            "shots without every registered kinematic feature must be excluded as "
            f"capture_not_admitted: {listed(absent)}"
        )
