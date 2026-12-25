"""Records of a paired study checked against its plan (epic #17175, MPL-12).

The plan says which shots must exist. Every one of them is either present for
every scored quantity or carries a registered exclusion that was written down at
collection time, before unblinding. Anything else is refused with the list of
missing shots, so a subset of the data cannot pass for all of it.

A visit that was measured in another epoch, or a shot that two records claim, takes
its pairs out of the study. Both facts have to be in the data manifest, which the
seal pins. A record that shows one the manifest does not state is an error: whoever
could add it after seeing the outcomes could choose which pairs count.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Final, Self

from src.shared.python.prediction_validation.canonical import (
    json_copy,
    rebuilt,
    require_exact,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.plausible_values import (
    require_plausible,
)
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
    require_text_tuple,
    require_unit_mapping,
)

__all__ = [
    "MISSING_QUANTITY",
    "OPEN_DATASET_IDS",
    "SHOT_EXCLUSION_RULES",
    "STUDY_DATA_SCHEMA_NAME",
    "RawExport",
    "RelocatedVisit",
    "ShotExclusion",
    "StudyDataManifest",
    "StudyRecords",
    "VisitRecords",
    "check_data_manifest",
    "check_study_records",
    "is_open_dataset",
    "listed",
    "rebuilt_records",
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
#: Manifest fields that documents without any deviation may leave out.
_DEVIATIONS: Final = ("relocated_visits", "ambiguous_shots")
#: Registered open data sets. None contains an equipment change, so none can be a
#: paired study.
OPEN_DATASET_IDS: Final[frozenset[str]] = frozenset({"multisense_golf"})
_CONTROL: Final = re.compile(r"[\x00-\x1f\x7f]")
_LISTED: Final = 10
_CHUNK_BYTES: Final = 1 << 20


#: Epoch and instrument a visit was measured in.
Measured = tuple[str, str]


def listed(names: Iterable[str]) -> str:
    """Return the first names in order and how many more there are."""
    ordered = sorted(set(names))
    more = len(ordered) - _LISTED
    return ", ".join(ordered[:_LISTED]) + (f" and {more} more" if more > 0 else "")


def is_open_dataset(dataset_id: str) -> bool:
    """Return whether records of ``dataset_id`` come from a registered open data set.

    Spelling variants and parts such as ``multisense_golf:content`` count as well.
    """
    name = dataset_id.strip().casefold().partition(":")[0].strip()
    return name.replace("-", "_").replace(" ", "_") in OPEN_DATASET_IDS


@dataclass(frozen=True)
class RawExport(ContractRecord):
    """One raw instrument export file and its SHA-256 at collection time."""

    name: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.name, "name")
        if _CONTROL.search(self.name):
            raise ContractError(f"export name {self.name!r} has a control character")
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
class RelocatedVisit(ContractRecord):
    """One scored visit that was not measured in its planned epoch.

    Attributes:
        block_id: Scored block of the plan.
        shaft_id: Shaft of the visit.
        epoch_id: Epoch it was measured in; a new instrument starts a new epoch.
        instrument_id: Instrument it was measured with.
    """

    block_id: str
    shaft_id: str
    epoch_id: str
    instrument_id: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        for name in ("block_id", "shaft_id", "epoch_id", "instrument_id"):
            require_text(getattr(self, name), name)


@dataclass(frozen=True)
class StudyDataManifest(ContractRecord):
    """What was collected, written down at collection time and before sealing.

    It holds no outcome value. The seal pins its digest, so neither an export, an
    exclusion nor a deviation can change once predictions exist.

    Attributes:
        plan_digest: Body digest of the signed plan that was followed.
        exports: Raw instrument export files of both split roles.
        exclusions: Planned shots without a usable record.
        relocated_visits: Scored visits outside their planned epoch.
        ambiguous_shots: Scored shots that more than one record claims.
    """

    schema: ClassVar[str] = "ud-study-data-manifest/v1"

    plan_digest: str
    exports: tuple[RawExport, ...]
    exclusions: tuple[ShotExclusion, ...]
    relocated_visits: tuple[RelocatedVisit, ...] = ()
    ambiguous_shots: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_sha256(self.plan_digest, "plan_digest")
        exports = require_records(self.exports, RawExport, "exports")
        exclusions = require_records(self.exclusions, ShotExclusion, "exclusions")
        if not exports or len({item.name for item in exports}) != len(exports):
            raise ContractError("exports must be non-empty with unique names")
        if len({(e.shot_id, e.quantity) for e in exclusions}) != len(exclusions):
            raise ContractError("a shot is excluded twice")
        relocated = require_records(
            self.relocated_visits, RelocatedVisit, "relocated_visits"
        )
        if len({(v.block_id, v.shaft_id) for v in relocated}) != len(relocated):
            raise ContractError("a visit is relocated twice")
        ambiguous = require_text_tuple(self.ambiguous_shots, "ambiguous_shots")
        if len(set(ambiguous)) != len(ambiguous):
            raise ContractError("ambiguous_shots repeats a shot")
        self._normalise(
            exports=exports,
            exclusions=exclusions,
            relocated_visits=relocated,
            ambiguous_shots=ambiguous,
        )

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> Self:
        """Build the record after validating it against the JSON schema.

        The two lists of deviations may be absent, which states that there are
        none.

        Raises:
            ContractError: If the document violates the schema or a rule here.
        """
        validate_document(STUDY_DATA_SCHEMA_NAME, document)
        return super().from_dict({name: [] for name in _DEVIATIONS} | dict(document))

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return values | {
            "exports": RawExport._decode_many(values["exports"], "exports"),
            "exclusions": ShotExclusion._decode_many(
                values["exclusions"], "exclusions"
            ),
            "relocated_visits": RelocatedVisit._decode_many(
                values["relocated_visits"], "relocated_visits"
            ),
        }

    @property
    def export_digests(self) -> tuple[str, ...]:
        """SHA-256 of every raw export."""
        return tuple(export.sha256 for export in self.exports)

    def excludes(self, shot_id: str, quantity: str) -> bool:
        """Whether this quantity of this shot was declared unusable."""
        return bool({(shot_id, None), (shot_id, quantity)} & self._excluded)

    def is_ambiguous(self, shot_id: str) -> bool:
        """Whether more than one record claims this shot."""
        return shot_id in self._ambiguous

    def measured_in(self, plan: StudyPlan, block: BlockPlan, shaft: str) -> Measured:
        """Return the epoch and the instrument a visit was measured with."""
        planned = (block.epoch_id, plan.instrument_of(block).instrument_id)
        return self._relocated.get((block.block_id, shaft), planned)

    @cached_property
    def _ambiguous(self) -> frozenset[str]:
        return frozenset(self.ambiguous_shots)

    @cached_property
    def _relocated(self) -> dict[tuple[str, str], Measured]:
        return {
            (v.block_id, v.shaft_id): (v.epoch_id, v.instrument_id)
            for v in self.relocated_visits
        }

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
        except (OSError, ValueError) as exc:
            # A name the file system cannot encode is a ValueError.
            raise ScoringRefusedError(f"cannot read export {export.name!r}") from exc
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
        kinematic_units: Unit of every feature in ``kinematics``, as recorded.
    """

    measurements: tuple[OutcomeMeasurement, ...]
    kinematics: Mapping[str, Mapping[str, float]] = field(hash=False)
    kinematic_units: Mapping[str, str] = field(hash=False)

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        records = require_records(self.measurements, OutcomeMeasurement, "measurements")
        if not isinstance(self.kinematics, Mapping):
            raise ContractError("kinematics must map shot ids to features")
        features = {
            shot: require_finite_mapping(values, f"kinematics of {shot}")
            for shot, values in self.kinematics.items()
        }
        named = {name for values in features.values() for name in values}
        if isinstance(self.kinematic_units, Mapping):
            named |= set(self.kinematic_units)
        units = require_unit_mapping(self.kinematic_units, named, "kinematic_units")
        object.__setattr__(self, "kinematic_units", units)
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
                "kinematic_units": dict(self.kinematic_units),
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

    def require_units(self, registered: Mapping[str, str]) -> None:
        """Refuse kinematics in another unit than the registered one.

        Args:
            registered: Unit by registered feature.

        Raises:
            ContractError: If a feature has another unit or none.
        """
        wrong = [
            f"{name} is recorded in {self.kinematic_units.get(name)!r}, "
            f"the pre-registration registers {unit!r}"
            for name, unit in registered.items()
            if self.kinematic_units.get(name) != unit
        ]
        if wrong:
            raise ContractError(f"kinematic features in another unit: {listed(wrong)}")

    def require_measured(self) -> None:
        """Refuse generated records and open data.

        Raises:
            ScoringRefusedError: If a record's dataset is the synthetic one, or a
                registered open data set, which contains no equipment change.
        """
        opened = [
            m.dataset_id for m in self.measurements if is_open_dataset(m.dataset_id)
        ]
        if opened:
            raise ScoringRefusedError(
                f"open data is not evidence on the paired-study rung: {listed(opened)}"
            )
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


def rebuilt_records(records: StudyRecords) -> StudyRecords:
    """Return ``records`` rebuilt from their documents, see :mod:`~.canonical`.

    Raises:
        ContractError: If anything in them has another type than the library's.
    """
    require_exact(records, StudyRecords, "study records")
    kinematics = {shot: dict(values) for shot, values in records.kinematics.items()}
    return StudyRecords(
        tuple(rebuilt(item, OutcomeMeasurement) for item in records.measurements),
        json_copy(kinematics, "kinematics"),
        json_copy(dict(records.kinematic_units), "kinematic_units"),
    )


@dataclass(frozen=True)
class VisitRecords:
    """Records of one quantity in one visit to a shaft, by planned shot order."""

    block: BlockPlan
    shaft_id: str
    quantity: str
    shots: tuple[tuple[OutcomeMeasurement, ...], ...]

    @property
    def values(self) -> tuple[OutcomeMeasurement, ...]:
        """The record of every valid shot, in the order they were hit."""
        return tuple(matches[0] for matches in self.shots if matches)


#: Block, shaft, visit to it within the block, quantity.
VisitKey = tuple[str, str, int, str]


def check_study_records(
    plan: StudyPlan,
    preregistration: PreRegistration,
    manifest: StudyDataManifest,
    records: StudyRecords,
    role: SplitRole,
) -> Mapping[VisitKey, VisitRecords]:
    """Match the records of one role to the planned shots and the manifest.

    Returns:
        Visits by ``(block id, shaft id, visit, quantity)``.

    Raises:
        SplitLeakError: If a record has the other role.
        ContractError: If the kinematics are in another unit than registered, a value
            lies outside its registered plausible range, or a record is not planned,
            contradicts the plan or anything the manifest states, claims a shot
            another record claims without the manifest saying so, or lacks a study
            field or kinematics.
        ScoringRefusedError: If a planned shot is missing without an exclusion.
    """
    records.require_role(role)
    records.require_units(preregistration.kinematic_regression.feature_units)
    require_plausible(
        plan, preregistration, records.measurements, records.kinematics, role
    )
    check_data_manifest(plan, preregistration, manifest)
    planned = {
        shot: (block, shaft)
        for block in plan.blocks_of(role)
        for shaft, visit in block.visits
        for shot in block.shot_ids(shaft, visit)
    }
    warm_up = plan.warm_up_ids
    quantities = preregistration.scored_quantities
    found: dict[tuple[str, str], list[OutcomeMeasurement]] = defaultdict(list)
    sources = {export.sha256 for export in manifest.exports}
    for record in records.measurements:
        if record.shot_id in warm_up:
            continue
        problem = _record_problem(plan, record, planned, quantities, manifest, sources)
        if problem is not None:
            raise ContractError(f"{record.measurement_id}: {problem}")
        found[record.shot_id, record.quantity].append(record)
    _check_repeats(found, manifest)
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
        (block.block_id, shaft, visit, quantity): VisitRecords(
            block,
            shaft,
            quantity,
            tuple(
                tuple(found.get((shot, quantity), ()))
                for shot in block.shot_ids(shaft, visit)
            ),
        )
        for block in plan.blocks_of(role)
        for shaft, visit in block.visits
        for quantity in quantities
    }


def _check_repeats(
    found: Mapping[tuple[str, str], Sequence[OutcomeMeasurement]],
    manifest: StudyDataManifest,
) -> None:
    """Refuse two records of one shot unless the manifest names the shot."""
    repeated = {
        f"{shot}#{quantity}"
        for (shot, quantity), records in found.items()
        if len(records) > 1 and not manifest.is_ambiguous(shot)
    }
    if repeated:
        raise ContractError(
            "two records claim one shot that the data manifest does not name as "
            f"ambiguous: {listed(repeated)}"
        )


def check_data_manifest(
    plan: StudyPlan, preregistration: PreRegistration, manifest: StudyDataManifest
) -> None:
    """Check what the manifest states against the plan and the registered rules.

    Raises:
        ContractError: If it belongs to another plan, uses an unregistered rule,
            names something that was not planned, or states a deviation of a
            calibration visit, which must be complete, or one that is none.
    """
    if manifest.plan_digest != plan.body_digest():
        raise ContractError("the data manifest belongs to another study plan")
    registered = {rule.id for rule in preregistration.exclusions}
    shots = {
        shot
        for block in plan.blocks
        for shaft, visit in block.visits
        for shot in block.shot_ids(shaft, visit)
    }
    for item in manifest.exclusions:
        if item.rule not in registered:
            raise ContractError(f"exclusion rule {item.rule!r} is not registered")
        if item.shot_id not in shots:
            raise ContractError(f"excluded shot {item.shot_id!r} was not planned")
    visits = {
        (block.block_id, shaft): block
        for block in plan.scored_blocks
        for shaft in block.shaft_sequence
    }
    scored = {s for (_, shaft), block in visits.items() for s in block.shot_ids(shaft)}
    unknown = set(manifest.ambiguous_shots) - scored
    if unknown:
        raise ContractError(
            f"ambiguous shots outside a scored block: {listed(unknown)}"
        )
    for visit in manifest.relocated_visits:
        name = f"{visit.block_id}, {visit.shaft_id}"
        block = visits.get((visit.block_id, visit.shaft_id))
        if block is None:
            raise ContractError(f"relocated visit {name} is not a planned scored visit")
        planned = (block.epoch_id, plan.instrument_of(block).instrument_id)
        if (visit.epoch_id, visit.instrument_id) == planned:
            raise ContractError(f"relocated visit {name} is in its planned epoch")


def _record_problem(
    plan: StudyPlan,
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
    measured = manifest.measured_in(plan, block, shaft)
    if (record.epoch_id, record.instrument_id) != measured:
        return f"not measured in epoch and with instrument {measured}, as stated"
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
