"""Everything a paired study rests on, and its check from the records (MPL-12).

:class:`StudyEvidence` carries the sealed inputs, the seal, the receipts and the
held-out records of one study, and names the directory of its unblinding log.
:func:`evidence_problems` derives from these whatever a scorecard on the
paired-study rung depends on: the predictions, the calibration shots, the reading
and its evidence use, the exclusions and the scored units. A scored unit, a
calibration shot or a log entry that a caller changed therefore stops the scoring.

The predictions are computed again with the plant, which costs about as much as
sealing did. They must come out bit for bit, so seal, score and promote with the
same software on the same kind of machine.

What cannot be found out: a study that was invented consistently, from the raw
exports to a seal and a log made for them, or a second attempt in a new directory.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from src.shared.python.prediction_validation.comparability import ExcludedPair
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.paired_units import (
    RegressionBaseline,
    comparable_pairs,
    scored_unit,
)
from src.shared.python.prediction_validation.plant import (
    PredictionPlant,
    plant_identity,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.scoring import ScoredUnit
from src.shared.python.prediction_validation.sealing import (
    SealedPredictions,
    UnblindingRecord,
    require_logged,
)
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_records import (
    StudyDataManifest,
    StudyRecords,
    check_study_records,
    listed,
)
from src.shared.python.prediction_validation.vocabulary import (
    SplitRole,
    record_digest,
    require_count,
    require_finite_mapping,
    require_records,
)

if TYPE_CHECKING:
    from src.shared.python.prediction_validation.calibration import (
        CalibrationSettings,
    )

__all__ = [
    "PairedStudyInputs",
    "StudyEvidence",
    "calibration_measurements",
    "derive_units",
    "evidence_problems",
]


@dataclass(frozen=True, kw_only=True)
class PairedStudyInputs:
    """What sealing and scoring share. None of it holds a held-out outcome.

    Attributes:
        plan: Signed study plan.
        preregistration: Signed pre-registration the plan cites.
        plant: Plant that predicts.
        data_manifest: Raw exports, exclusions and deviations written at
            collection.
        calibration: Every record of the plan's calibration blocks.
        conditions: The plant's condition parameters by shaft id.
        settings: Start point and bounds of every golfer's fit. The weights come
            from the calibration shots, so ``noise_sd`` must be ``None``.
        n_samples: Parameter draws per prediction.
    """

    plan: StudyPlan
    preregistration: PreRegistration
    plant: PredictionPlant
    data_manifest: StudyDataManifest
    calibration: StudyRecords
    conditions: Mapping[str, Mapping[str, float]]
    settings: CalibrationSettings
    n_samples: int

    def __post_init__(self) -> None:
        """Validate the types, the conditions and the role of the records.

        Raises:
            SplitLeakError: If a calibration record is held-out data.
            ContractError: If a field has the wrong type, the conditions are not
                those of the planned shafts, or a held-out shaft has the condition
                of a calibrated one.
        """
        # Imported on use: the calibration loads SciPy.
        from src.shared.python.prediction_validation.calibration import (
            CalibrationSettings,
        )

        for name, expected in (
            ("plan", StudyPlan),
            ("preregistration", PreRegistration),
            ("plant", PredictionPlant),
            ("data_manifest", StudyDataManifest),
            ("calibration", StudyRecords),
            ("settings", CalibrationSettings),
        ):
            if not isinstance(getattr(self, name), expected):
                raise ContractError(f"{name} must be a {expected.__name__}")
        if not isinstance(self.plant, Hashable):
            raise ContractError("plant must be hashable; its predictions are kept")
        self.calibration.require_role(SplitRole.CALIBRATION)
        if self.settings.noise_sd is not None:
            raise ContractError(
                "noise_sd is estimated from calibration shots, not given"
            )
        object.__setattr__(
            self, "n_samples", require_count(self.n_samples, "n_samples", 1)
        )
        conditions = _checked_conditions(self.plan, self.conditions)
        object.__setattr__(self, "conditions", conditions)

    def __hash__(self) -> int:
        """Hash the parts that can be; equality still compares every field."""
        return hash((self.plant, self.data_manifest, self.n_samples))

    def sealed_digests(self) -> dict[str, str]:
        """Return the fields of a seal that follow from these inputs directly."""
        settings = {
            item.name: _plain(getattr(self.settings, item.name))
            for item in fields(self.settings)
        }
        return {
            "study_id": self.plan.study_id,
            "plan_digest": self.plan.body_digest(),
            "preregistration_digest": self.preregistration.body_digest(),
            "data_manifest_digest": self.data_manifest.digest(),
            "calibration_digest": self.calibration.digest(),
            "plant_identity": plant_identity(self.plant),
            "conditions_digest": record_digest(_plain(self.conditions)),
            "settings_digest": record_digest(
                {"fit": settings, "n_samples": self.n_samples}
            ),
        }

    def require_signed(self) -> None:
        """Refuse unsigned documents and a plan of other rules.

        Raises:
            PreRegistrationError: If a document is not signed and pinned, or the
                plan does not follow the pre-registration.
        """
        self.preregistration.require_signed()
        self.plan.require_signed()
        self.plan.verify_against(self.preregistration)


def _plain(value: Any) -> Any:
    """Return nested mappings and tuples as plain JSON types."""
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    return [_plain(item) for item in value] if isinstance(value, tuple) else value


def _checked_conditions(
    plan: StudyPlan, conditions: object
) -> Mapping[str, Mapping[str, float]]:
    """Refuse a held-out shaft the model cannot tell from a calibrated one."""
    if not isinstance(conditions, Mapping):
        raise ContractError("conditions must map shaft ids to parameters")
    planned = {shaft.shaft_id for shaft in plan.shafts}
    if set(conditions) != planned:
        raise ContractError(
            "conditions and planned shafts differ: "
            f"{listed(str(name) for name in set(conditions) ^ planned)}"
        )
    checked = {
        shaft: require_finite_mapping(conditions[shaft], f"conditions[{shaft!r}]")
        for shaft in sorted(planned)
    }
    for shaft in plan.held_out_shaft_ids:
        for seen in sorted(planned - set(plan.held_out_shaft_ids)):
            if checked[shaft] == checked[seen]:
                raise ContractError(
                    f"held-out shaft {shaft!r} has the condition of {seen!r}; a no-op "
                    "or a seen condition must not be scored"
                )
    return MappingProxyType(checked)


@dataclass(frozen=True, kw_only=True)
class StudyEvidence:
    """The records behind the scored units of one paired study.

    Attributes:
        study: The inputs the predictions were sealed with.
        manifest: The seal.
        receipts: The sealed receipts, in their sealed order.
        held_out: The held-out records that were read.
        directory: Study directory, which holds the unblinding log.
    """

    study: PairedStudyInputs
    manifest: SealedPredictions
    receipts: tuple[PredictionReceipt, ...]
    held_out: StudyRecords
    directory: Path

    def __post_init__(self) -> None:
        """Validate the types; :func:`evidence_problems` checks the content."""
        for name, expected in (
            ("study", PairedStudyInputs),
            ("manifest", SealedPredictions),
            ("held_out", StudyRecords),
            ("directory", Path),
        ):
            if not isinstance(getattr(self, name), expected):
                raise ContractError(f"{name} must be a {expected.__name__}")
        receipts = require_records(self.receipts, PredictionReceipt, "receipts")
        object.__setattr__(self, "receipts", receipts)


def calibration_measurements(
    study: PairedStudyInputs,
) -> tuple[OutcomeMeasurement, ...]:
    """Return every valid calibration record after checking all of them.

    Raises:
        PredictionValidationError: If a record is generated, open data, missing,
            unplanned, repeated or measured outside its planned epoch.
    """
    study.calibration.require_measured()
    visits = check_study_records(
        study.plan,
        study.preregistration,
        study.data_manifest,
        study.calibration,
        SplitRole.CALIBRATION,
    )
    return tuple(m for visit in visits.values() for m in visit.values)


def derive_units(
    evidence: StudyEvidence,
    calibration: tuple[OutcomeMeasurement, ...],
    protocol: ScoringProtocol,
) -> tuple[tuple[ScoredUnit, ...], tuple[ExcludedPair, ...]]:
    """Return the scored units and the excluded pairs of the held-out records.

    Args:
        evidence: Seal, receipts and records.
        calibration: Result of :func:`calibration_measurements`.
        protocol: Resolved rules.

    Raises:
        PredictionValidationError: If a held-out record is generated, open data,
            missing, unplanned, or contradicts the plan or the data manifest.
    """
    study, held_out = evidence.study, evidence.held_out
    plan, rules = study.plan, study.preregistration
    held_out.require_measured()
    visits = check_study_records(
        plan, rules, study.data_manifest, held_out, SplitRole.HELD_OUT
    )
    pairs, excluded = comparable_pairs(
        plan, study.data_manifest, evidence.receipts, visits, protocol
    )
    baseline = RegressionBaseline(
        plan.reference_shaft_id,
        calibration,
        study.calibration.kinematics,
        held_out,
        rules.kinematic_regression.features,
        protocol,
    )
    return tuple(scored_unit(pair, baseline, protocol) for pair in pairs), excluded


def evidence_problems(
    evidence: StudyEvidence,
    unblinding: UnblindingRecord,
    units: tuple[ScoredUnit, ...],
    calibration: tuple[OutcomeMeasurement, ...],
    protocol: ScoringProtocol,
) -> list[str]:
    """Return why the units may not be scored as this study, or an empty list.

    Everything is checked against the records in ``evidence``: signatures, the
    seal with the predictions behind it, the unblinding log on disk, the digest of
    the held-out records, the calibration shots and every scored unit.

    Args:
        evidence: Sealed inputs, seal, receipts, held-out records and directory.
        unblinding: Statement about the reading, evidence use included.
        units: Units that somebody wants scored.
        calibration: Calibration shots the thresholds were derived from.
        protocol: Resolved rules.
    """
    # Imported on use: the module loads SciPy, and it builds scorecards itself.
    from src.shared.python.prediction_validation.study_predictions import check_seal

    study, manifest = evidence.study, evidence.manifest
    exports = study.data_manifest.export_digests
    try:
        study.require_signed()
        check_seal(study, manifest, evidence.receipts)
        require_logged(evidence.directory, manifest, unblinding, exports)
        if evidence.held_out.digest() != unblinding.held_out_digest:
            raise ScoringRefusedError(
                "the held-out records are not those of the unblinding record"
            )
        expected_shots = calibration_measurements(study)
        expected, _ = derive_units(evidence, expected_shots, protocol)
    except PredictionValidationError as exc:
        return [str(exc)]
    problems = []
    if calibration != expected_shots:
        problems.append("the calibration shots are not those of the sealed records")
    changed = {_facts(unit) for unit in expected} ^ {_facts(unit) for unit in units}
    if changed or len(units) != len(expected):
        names = {f"{unit_id}#{quantity}" for unit_id, quantity, *_ in changed}
        problems.append(
            "the units are not those the sealed receipts and the held-out records "
            f"give: {listed(names)}"
        )
    return problems


def _facts(unit: ScoredUnit) -> tuple[str, str, str, str, str]:
    """Return what the records fix about a unit.

    The baseline changes are left out. They still are the caller's statement, as
    :func:`derive_units` already computes them; compare them here once the baselines
    of this rung are settled.
    """
    return (
        unit.unit_id,
        unit.quantity,
        unit.cluster_id,
        unit.receipt.digest(),
        unit.measured.digest(),
    )
