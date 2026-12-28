"""Everything a paired study rests on, and its check from the records (MPL-12).

:class:`StudyEvidence` carries the sealed inputs, the seal, the receipts and the
held-out records of one study, and names the directory of its unblinding log.
:func:`evidence_problems` derives from these whatever a scorecard on the
paired-study rung depends on: the predictions, the calibration shots, the reading
and its evidence use, the exclusions and the scored units. A scored unit, a
calibration shot or a log entry that a caller changed therefore stops the scoring.

The predictions are computed again with the plant, which costs about as much as
sealing did. They must agree with the sealed ones within a small declared share of
their intervals (:data:`~.study_predictions.INTERVAL_SHARE`), so another machine or
library version does not stop a study. The numbers that are scored are the sealed
ones, whose digests must match exactly.

:func:`rebuilt_study` and :func:`rebuilt_evidence` give the same content as library
records that no caller holds, see :mod:`~.canonical`.

What cannot be found out: a study that was invented consistently, kinematics and
outcomes alike, from the raw exports to a seal and a log made for them, a second
attempt in a new directory, or a process whose code was changed.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from src.shared.python.prediction_validation.canonical import (
    json_copy,
    rebuilt,
    require_exact,
)
from src.shared.python.prediction_validation.comparability import ExcludedPair
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    PreRegistrationError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.measurement import OutcomeMeasurement
from src.shared.python.prediction_validation.paired_units import (
    ComparablePair,
    comparable_pairs,
    scored_unit,
)
from src.shared.python.prediction_validation.plant import (
    PredictionPlant,
    plant_identity,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.prerequisites import (
    plant_rules_digest,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.scoring import ScoredUnit
from src.shared.python.prediction_validation.sealed_rules import (
    RuleChange,
    SealEntry,
)
from src.shared.python.prediction_validation.sealing import (
    SealedPredictions,
    UnblindingRecord,
    require_logged,
    require_sealed_rules,
    sealed_rule_changes,
)
from src.shared.python.prediction_validation.study_baseline import (
    Spread,
    far_features,
    feature_spreads,
    unchanged_features,
)
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_records import (
    StudyDataManifest,
    StudyRecords,
    check_study_records,
    listed,
    rebuilt_records,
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
    "DerivedUnits",
    "PairedStudyInputs",
    "StudyEvidence",
    "calibration_measurements",
    "calibration_spreads",
    "derive_units",
    "evidence_problems",
    "ledger_digest",
    "logged_rule_changes",
    "rebuilt_evidence",
    "rebuilt_study",
    "stage_models",
]

#: Rounding allowed in a baseline change, relative to it and to one shot's noise.
_BASELINE_TOLERANCE: Final = 1e-9


def stage_models(plant: PredictionPlant) -> tuple[str, ...]:
    """Return the model id of every stage that ``plant`` runs."""
    return tuple(stage.model_id for stage in plant.stage_provenance())


def ledger_digest(plant: PredictionPlant) -> str:
    """Return the digest of what the readiness ledger says about ``plant`` now."""
    declared = tuple(plant.required_prerequisites)
    return plant_rules_digest(plant.plant_id, declared, stage_models(plant))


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
            "plant_rules_digest": ledger_digest(self.plant),
        }

    def seal_entry(self, manifest_digest: str | None) -> SealEntry:
        """Return the rules a seal of these inputs logs, not yet compared."""
        return SealEntry.of(
            self.plan.study_id,
            self.preregistration,
            self.data_manifest.export_digests,
            manifest_digest,
        )

    def require_signed(self) -> None:
        """Refuse unsigned documents, other rules, a looser fit check and pilot data.

        Raises:
            PreRegistrationError: If a document is not signed and pinned, the
                plan does not follow the pre-registration, or the design check of
                the golfer fits is looser than registered.
            ContractError: If the calibration records are those of the pilot that the
                noise ceilings were computed from.
        """
        self.preregistration.require_signed()
        self.plan.require_signed()
        self.plan.verify_against(self.preregistration)
        rules, settings = self.preregistration.paired_study, self.settings
        pilot = rules.noise_ceiling_basis.pilot_digest
        if pilot is not None and pilot == self.calibration.digest():
            raise ContractError(
                "the calibration records are those of the pilot that the noise "
                "ceilings were computed from; a study needs data of its own"
            )
        if (
            settings.linearity_probe_sds < rules.min_linearity_probe_sds
            or settings.linearity_design_tolerance
            > rules.max_linearity_design_tolerance
        ):
            raise PreRegistrationError(
                "the design check of the golfer fits is looser than registered: it "
                f"probes at {settings.linearity_probe_sds:g} standard deviations and "
                f"tolerates {settings.linearity_design_tolerance:g}, registered are "
                f"at least {rules.min_linearity_probe_sds:g} and at most "
                f"{rules.max_linearity_design_tolerance:g}"
            )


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


def rebuilt_study(study: PairedStudyInputs) -> PairedStudyInputs:
    """Return ``study`` with every record rebuilt from its document.

    The plant is code of the caller and is used as given; its id, version and
    configuration are in the seal.

    Raises:
        ContractError: If a record has another type than the library's.
    """
    # Imported on use: the calibration loads SciPy.
    from src.shared.python.prediction_validation.calibration import (
        CalibrationSettings,
    )

    require_exact(study, PairedStudyInputs, "study")
    require_exact(study.settings, CalibrationSettings, "settings")
    conditions = {shaft: dict(values) for shaft, values in study.conditions.items()}
    settings = json_copy(CalibrationSettings.to_document(study.settings), "settings")
    return PairedStudyInputs(
        plan=rebuilt(study.plan, StudyPlan),
        preregistration=rebuilt(study.preregistration, PreRegistration),
        plant=study.plant,
        data_manifest=rebuilt(study.data_manifest, StudyDataManifest),
        calibration=rebuilt_records(study.calibration),
        conditions=json_copy(conditions, "conditions"),
        settings=CalibrationSettings(**settings),
        n_samples=json_copy(study.n_samples, "n_samples"),
    )


def rebuilt_evidence(evidence: StudyEvidence) -> StudyEvidence:
    """Return ``evidence`` with every record rebuilt from its document.

    Raises:
        ContractError: If a record has another type than the library's.
    """
    require_exact(evidence, StudyEvidence, "evidence")
    return StudyEvidence(
        study=rebuilt_study(evidence.study),
        manifest=rebuilt(evidence.manifest, SealedPredictions),
        receipts=tuple(rebuilt(r, PredictionReceipt) for r in evidence.receipts),
        held_out=rebuilt_records(evidence.held_out),
        directory=Path(os.fspath(evidence.directory)),
    )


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


def calibration_spreads(study: PairedStudyInputs) -> dict[str, Spread]:
    """Return mean and spread of every registered feature by golfer.

    Raises:
        PredictionValidationError: As :func:`calibration_measurements`.
    """
    rule = study.preregistration.kinematic_regression
    records = calibration_measurements(study)
    return feature_spreads(records, study.calibration.kinematics, rule.features)


class DerivedUnits(NamedTuple):
    """What the held-out records of a study give.

    Attributes:
        units: One unit per comparable pair.
        excluded: Planned pairs that are not comparable.
        out_of_range: By quantity, every visit with a kinematic feature further from
            the golfer's calibration swings than registered. Its units have no
            regression baseline, so the quantity cannot be scored.
        unchanged: By quantity, the kinematic features whose visit means differ in no
            scored pair of a golfer, see
            :func:`~.study_baseline.unchanged_features`.
    """

    units: tuple[ScoredUnit, ...]
    excluded: tuple[ExcludedPair, ...]
    out_of_range: Mapping[str, tuple[str, ...]]
    unchanged: Mapping[str, tuple[str, ...]]


def derive_units(
    evidence: StudyEvidence,
    protocol: ScoringProtocol,
) -> DerivedUnits:
    """Return the scored units and the excluded pairs of the held-out records.

    The baseline of every unit comes from the regression in the seal.

    Args:
        evidence: Seal, receipts and records.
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
    regressions = evidence.manifest.baseline_regressions
    absent = set(protocol.scored_quantities) - set(regressions)
    if absent:
        raise ScoringRefusedError(f"the seal has no regression for {listed(absent)}")
    limit = rules.paired_study.max_feature_distance
    spreads = calibration_spreads(study)
    far: dict[str, dict[str, None]] = defaultdict(dict)
    units = []
    for pair in pairs:
        quantity = pair.held_out[0].quantity
        beyond = {
            f"{name} of block {pair.block.block_id}, shaft {visit[0].condition_id}": None
            for visit in (pair.reference, pair.held_out)
            for name in far_features(
                regressions[quantity],
                visit,
                held_out.kinematics,
                spreads[pair.block.golfer_id],
                limit,
            )
        }
        if beyond:
            far[quantity].update(beyond)
        units.append(
            scored_unit(
                pair,
                regressions,
                held_out.kinematics,
                protocol,
                in_range=not beyond,
            )
        )
    return DerivedUnits(
        tuple(units),
        excluded,
        {name: tuple(found) for name, found in far.items()},
        _unchanged(pairs, held_out, rules.kinematic_regression.features),
    )


def _unchanged(
    pairs: Sequence[ComparablePair], held_out: StudyRecords, names: Sequence[str]
) -> dict[str, tuple[str, ...]]:
    """Return the features that differ in no scored pair of a golfer, by quantity."""
    visits = defaultdict(list)
    for pair in pairs:
        visits[pair.held_out[0].quantity].append((pair.reference, pair.held_out))
    found = {
        quantity: unchanged_features(own, held_out.kinematics, names)
        for quantity, own in visits.items()
    }
    return {
        quantity: tuple(
            f"{name} of golfer {golfer}"
            for golfer, features in still.items()
            for name in features
        )
        for quantity, still in found.items()
        if still
    }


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
        rules = study.seal_entry(manifest.manifest_digest)
        require_sealed_rules(evidence.directory, manifest, rules)
        if evidence.held_out.digest() != unblinding.held_out_digest:
            raise ScoringRefusedError(
                "the held-out records are not those of the unblinding record"
            )
        expected_shots = calibration_measurements(study)
        expected = derive_units(evidence, protocol).units
    except PredictionValidationError as exc:
        return [str(exc)]
    problems = []
    if calibration != expected_shots:
        problems.append("the calibration shots are not those of the sealed records")
    names = _changed_units(units, expected, protocol)
    if names or len(units) != len(expected):
        problems.append(
            "the units are not those the sealed receipts and the held-out records "
            f"give: {listed(names)}"
        )
    return problems


def logged_rule_changes(
    evidence: StudyEvidence | None,
) -> tuple[RuleChange, ...] | None:
    """Return what was changed in the rules since earlier seals of the study.

    ``None`` if no record of it can be read: without evidence, and with a log that
    :func:`evidence_problems` refuses. Nothing can be scored then.
    """
    if evidence is None:
        return None
    directory, manifest = evidence.directory, evidence.manifest
    try:
        rules = evidence.study.seal_entry(manifest.manifest_digest)
        require_sealed_rules(directory, manifest, rules)
        return sealed_rule_changes(directory, manifest)
    except PredictionValidationError:
        return None


def _facts(unit: ScoredUnit) -> tuple[str, str, str, str, str]:
    """Return what the records fix about a unit, its baselines apart."""
    return (
        unit.unit_id,
        unit.quantity,
        unit.cluster_id,
        unit.receipt.digest(),
        unit.measured.digest(),
    )


def _changed_units(
    units: tuple[ScoredUnit, ...],
    expected: tuple[ScoredUnit, ...],
    protocol: ScoringProtocol,
) -> set[str]:
    """Return the names of the units that differ from what the records give."""
    changed = {_facts(unit) for unit in expected} ^ {_facts(unit) for unit in units}
    names = {f"{unit_id}#{quantity}" for unit_id, quantity, *_ in changed}
    stated = {_facts(unit): unit.baseline_changes for unit in units}
    for unit in expected:
        given = stated.get(_facts(unit))
        if given is None:
            continue
        noise = protocol.threshold_for(unit.quantity).repeatability_sd
        if set(given) != set(unit.baseline_changes) or any(
            not math.isclose(
                given[name],
                value,
                rel_tol=_BASELINE_TOLERANCE,
                abs_tol=_BASELINE_TOLERANCE * noise,
            )
            for name, value in unit.baseline_changes.items()
        ):
            names.add(f"{unit.unit_id}#{unit.quantity}")
    return names
