"""Two-phase driver of the paired shaft study (epic #17175, MPL-12).

:func:`seal_predictions` calibrates each golfer on calibration data, predicts
every held-out shaft and seals the receipts. :func:`score_study` checks the seal,
reads the held-out data once, logs the reading and scores it on the paired-study
rung. Between the two nothing can be chosen: shots, clusters, noise and
exclusions follow from the signed plan, the signed pre-registration and the data
manifest written at collection time.

What is checked: signatures and digests of both documents, bench-record digests,
the software self-check, every planned shot, the role and dataset of every
record, and that each record names a raw export listed in the data manifest. With
an export directory the raw files are hashed again.

What cannot be checked: records that were invented consistently, together with
their raw exports, look the same as measured ones. Nor can software see that
held-out data was opened elsewhere before sealing, or that the log was deleted.
The signatures of the plan and the document stand for that part.
"""

from __future__ import annotations

import logging
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np

from src.shared.python.prediction_validation.baselines import (
    KinematicRecord,
    KinematicRegression,
    fit_kinematic_regression,
    kinematic_regression_change,
    no_change_prediction,
)
from src.shared.python.prediction_validation.bench_record import (
    ShaftBenchRecord,
    require_bench_evidence,
)
from src.shared.python.prediction_validation.calibration import (
    CalibrationSettings,
    calibrate_subject,
)
from src.shared.python.prediction_validation.comparability import (
    ExcludedPair,
    PairMetadata,
    VisitMetadata,
    count_by_code,
    exclusion_code,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.measurement import (
    OutcomeMeasurement,
    cell_unit_id,
    measured_change,
)
from src.shared.python.prediction_validation.paired_units import (
    RegressionBaseline,
    comparable_pairs,
    scored_unit,
)
from src.shared.python.prediction_validation.study_report import render_study_report
from src.shared.python.prediction_validation.plant import PredictionPlant
from src.shared.python.prediction_validation.prediction import (
    PredictionSettings,
    predict_sweep,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
)
from src.shared.python.prediction_validation.prerequisites import blockers_for
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import (
    NoiseModel,
    PredictionReceipt,
)
from src.shared.python.prediction_validation.report import render_scorecard_markdown
from src.shared.python.prediction_validation.scorecard import (
    Scorecard,
    ScorecardInputs,
    build_scorecard,
)
from src.shared.python.prediction_validation.scorecard_inputs import resolve_protocol
from src.shared.python.prediction_validation.scoring import ScoredUnit
from src.shared.python.prediction_validation.sealing import (
    EvidenceUse,
    SealedPredictions,
    UnblindingRecord,
    current_log_digest,
    record_unblinding,
    require_consistent_log,
)
from src.shared.python.prediction_validation.study_plan import (
    BLOCK_CLUSTER,
    BlockPlan,
    Observation,
    StudyPlan,
)
from src.shared.python.prediction_validation.study_records import (
    StudyDataManifest,
    StudyRecords,
    VisitKey,
    VisitRecords,
    check_study_records,
    listed,
    verify_raw_exports,
)
from src.shared.python.prediction_validation.synthetic_validation import (
    reference_synthetic_config,
    require_software_rung_passed,
    run_synthetic_validation,
)
from src.shared.python.prediction_validation.vocabulary import (
    AdaptationAssumption,
    EvidenceRung,
    PredictionStatus,
    SplitRole,
)

__all__ = [
    "DEFAULT_SAMPLES",
    "PairedStudyInputs",
    "SealingResult",
    "StudyResult",
    "score_study",
    "seal_predictions",
]

logger = logging.getLogger(__name__)

#: Parameter draws per prediction unless the caller asks for another number.
DEFAULT_SAMPLES: Final = 1000
_SEED_WORDS: Final = 4
_SEED_HEX: Final = 8


@dataclass(frozen=True, kw_only=True)
class PairedStudyInputs:
    """What both phases share. None of it holds a held-out outcome.

    Attributes:
        plan: Signed study plan.
        preregistration: Signed pre-registration the plan cites.
        plant: Plant that predicts.
        data_manifest: Raw exports and shot exclusions written at collection.
        calibration: Every record of the plan's calibration blocks.
    """

    plan: StudyPlan
    preregistration: PreRegistration
    plant: PredictionPlant
    data_manifest: StudyDataManifest
    calibration: StudyRecords

    def __post_init__(self) -> None:
        """Validate the types and refuse held-out records.

        Raises:
            SplitLeakError: If a calibration record is held-out data.
        """
        for name, expected in (
            ("plan", StudyPlan),
            ("preregistration", PreRegistration),
            ("plant", PredictionPlant),
            ("data_manifest", StudyDataManifest),
            ("calibration", StudyRecords),
        ):
            if not isinstance(getattr(self, name), expected):
                raise ContractError(f"{name} must be a {expected.__name__}")
        self.calibration.require_role(SplitRole.CALIBRATION)


@dataclass(frozen=True)
class SealingResult:
    """Outcome of :func:`seal_predictions`.

    Attributes:
        manifest: The seal, or ``None`` when ``blockers`` is not empty.
        receipts: One per golfer and held-out shaft, in the order of
            :attr:`~.study_plan.StudyPlan.targets`. A failed fit gives blocked
            receipts, which lower the yield.
        blockers: Why nothing was sealed: open prerequisite findings, or that no
            golfer could be fitted. The held-out data is then still unread.
    """

    manifest: SealedPredictions | None
    receipts: tuple[PredictionReceipt, ...]
    blockers: tuple[str, ...]


@dataclass(frozen=True)
class StudyResult:
    """Outcome of :func:`score_study`.

    Attributes:
        scorecard: Verdict, tier decision and claims. The population of a claim is
            exactly the golfers, head and shafts of the plan.
        scorecard_inputs: What was scored; :func:`~.scorecard.promote_receipt`
            takes it.
        excluded_pairs: Planned pairs that were not scored, each with its code.
        unblinding: Log entry of this reading.
        report: Markdown report.
    """

    scorecard: Scorecard
    scorecard_inputs: ScorecardInputs = field(hash=False)
    excluded_pairs: tuple[ExcludedPair, ...]
    unblinding: UnblindingRecord
    report: str


def seal_predictions(
    study: PairedStudyInputs,
    bench_records: Sequence[ShaftBenchRecord],
    conditions: Mapping[str, Mapping[str, float]],
    settings: CalibrationSettings,
    directory: Path,
    *,
    n_samples: int = DEFAULT_SAMPLES,
) -> SealingResult:
    """Predict every held-out shaft and seal the predictions.

    Args:
        study: Plan, rules, plant and calibration data.
        bench_records: Measured bench record of every shaft of the plan.
        conditions: The plant's condition parameters by shaft id.
        settings: Start point and bounds of every golfer's fit. The weights come
            from the calibration shots, so ``noise_sd`` must be ``None``.
        directory: Where the manifest and the unblinding log are kept. An
            existing log is named in the seal; nothing is written.
        n_samples: Parameter draws per prediction.

    Raises:
        PredictionValidationError: If a document is not signed, a digest does not
            match, a bench record is not measured evidence, a record is held out,
            generated, missing or unplanned, or the software rung did not pass.
    """
    plan = study.plan
    _require_signed(study)
    blockers = blockers_for(tuple(study.plant.required_prerequisites))
    if blockers:
        return SealingResult(None, (), blockers)
    _check_bench_records(plan, bench_records)
    _check_conditions(plan, conditions)
    _check_outcomes(study)
    if settings.noise_sd is not None:
        raise ContractError("noise_sd is estimated from calibration shots, not given")
    calibration = _calibration_measurements(study)
    protocol = _resolve(study, calibration)
    prior = current_log_digest(directory)
    software = run_synthetic_validation(
        reference_synthetic_config(study.preregistration)
    )
    require_software_rung_passed(software)
    receipts = _predict(
        study,
        _fit_records(plan, calibration),
        conditions,
        settings,
        protocol,
        n_samples,
    )
    if all(receipt.status is PredictionStatus.BLOCKED for receipt in receipts):
        # Reading the held-out data now would spend it without testing anything.
        reasons = dict.fromkeys(b for receipt in receipts for b in receipt.blockers)
        return SealingResult(None, receipts, tuple(reasons))
    manifest = SealedPredictions.seal(
        study_id=plan.study_id,
        plan_digest=plan.body_digest(),
        preregistration_digest=study.preregistration.body_digest(),
        software_rung_digest=software.scorecard.digest(),
        data_manifest_digest=study.data_manifest.digest(),
        calibration_digest=study.calibration.digest(),
        receipt_digests=tuple(receipt.digest() for receipt in receipts),
        prior_unblinding_digest=prior,
    )
    logger.info("sealed %d predictions of study %s", len(receipts), plan.study_id)
    return SealingResult(manifest, receipts, ())


def score_study(
    study: PairedStudyInputs,
    manifest: SealedPredictions,
    receipts: Sequence[PredictionReceipt],
    load_held_out: Callable[[], StudyRecords],
    directory: Path,
    *,
    export_directory: Path | None = None,
) -> StudyResult:
    """Check the seal, read the held-out data once and score it.

    Args:
        study: The same plan, rules, plant and calibration data as at sealing.
        manifest: The seal.
        receipts: The sealed receipts, in their sealed order.
        load_held_out: Reads the held-out records. It is called once, after every
            check that does not need its result has passed.
        directory: Directory of the unblinding log, beside the manifest.
        export_directory: Directory of the raw exports. If given, every file is
            hashed again before the held-out data is read.

    Raises:
        PredictionValidationError: If a check fails. After the held-out data was
            read, the reading is logged before anything else can fail.
        OSError: If the unblinding log cannot be written.
    """
    _require_signed(study)
    _check_seal(study, manifest, receipts)
    blockers = blockers_for(tuple(study.plant.required_prerequisites))
    if blockers:
        raise ScoringRefusedError(f"open prerequisites: {'; '.join(blockers)}")
    calibration = _calibration_measurements(study)
    protocol = _resolve(study, calibration)
    require_consistent_log(directory, manifest)
    if export_directory is not None:
        verify_raw_exports(study.data_manifest, export_directory)

    held_out = load_held_out()
    if not isinstance(held_out, StudyRecords):
        raise ContractError("load_held_out must return StudyRecords")
    unblinding = record_unblinding(
        directory, manifest, held_out.digest(), held_out.sources
    )
    held_out.require_measured()
    visits = check_study_records(
        study.plan,
        study.preregistration,
        study.data_manifest,
        held_out,
        SplitRole.HELD_OUT,
    )
    pairs, excluded = comparable_pairs(study.plan, receipts, visits, protocol)
    regression = study.preregistration.kinematic_regression
    baseline = RegressionBaseline(
        study.plan.reference_shaft_id,
        calibration,
        study.calibration.kinematics,
        held_out,
        regression.features,
        protocol,
    )
    units = tuple(scored_unit(pair, baseline, protocol) for pair in pairs)
    inputs = _scorecard_inputs(study, calibration, units, unblinding, manifest)
    scorecard = build_scorecard(inputs)
    logger.info("paired study verdict: %s", scorecard.verdict.value)
    return StudyResult(
        scorecard=scorecard,
        scorecard_inputs=inputs,
        excluded_pairs=excluded,
        unblinding=unblinding,
        report=render_study_report(
            study.plan,
            study.data_manifest,
            scorecard,
            unblinding,
            excluded,
            planned_pairs=(study.plan.planned_units * len(protocol.scored_quantities)),
            exports_hashed=export_directory is not None,
        ),
    )


def _require_signed(study: PairedStudyInputs) -> None:
    study.preregistration.require_signed()
    study.plan.require_signed()
    study.plan.verify_against(study.preregistration)


def _check_bench_records(plan: StudyPlan, records: Sequence[ShaftBenchRecord]) -> None:
    """Refuse a missing, foreign, changed or generated bench record."""
    by_shaft = {require_bench_evidence(item).shaft_id: item for item in records}
    planned = {shaft.shaft_id: shaft.bench_record_digest for shaft in plan.shafts}
    if set(by_shaft) != set(planned) or len(records) != len(planned):
        raise ContractError(
            "bench records and planned shafts differ: "
            f"{listed(set(by_shaft) ^ set(planned)) or 'a shaft is repeated'}"
        )
    changed = [s for s, digest in planned.items() if by_shaft[s].digest() != digest]
    if changed:
        raise ContractError(
            f"bench records are not the ones the plan names: {listed(changed)}"
        )


def _check_conditions(
    plan: StudyPlan, conditions: Mapping[str, Mapping[str, float]]
) -> None:
    """Refuse a held-out shaft the model cannot tell from a calibrated one."""
    planned = {shaft.shaft_id for shaft in plan.shafts}
    if set(conditions) != planned:
        raise ContractError(
            f"conditions and planned shafts differ: {listed(set(conditions) ^ planned)}"
        )
    held_out = set(plan.held_out_shaft_ids)
    for shaft in plan.held_out_shaft_ids:
        for seen in sorted(planned - held_out):
            if dict(conditions[shaft]) == dict(conditions[seen]):
                raise ContractError(
                    f"held-out shaft {shaft!r} has the condition of {seen!r}; a no-op "
                    "or a seen condition must not be scored"
                )


def _check_outcomes(study: PairedStudyInputs) -> None:
    scored = set(study.preregistration.scored_quantities)
    absent = scored - set(study.plant.outcome_quantities)
    if absent:
        raise ContractError(f"the plant does not predict {sorted(absent)}")


def _calibration_measurements(
    study: PairedStudyInputs,
) -> tuple[OutcomeMeasurement, ...]:
    """Return every valid calibration record after checking all of them."""
    study.calibration.require_measured()
    visits = check_study_records(
        study.plan,
        study.preregistration,
        study.data_manifest,
        study.calibration,
        SplitRole.CALIBRATION,
    )
    epochs = {epoch.epoch_id: epoch.instrument_id for epoch in study.plan.epochs}
    for visit in visits.values():
        name = f"{visit.block.block_id}, {visit.shaft_id}, {visit.quantity}"
        if visit.is_ambiguous:
            raise ContractError(f"{name}: two records claim one calibration shot")
        planned = (visit.block.epoch_id, epochs[visit.block.epoch_id])
        if any((m.epoch_id, m.instrument_id) != planned for m in visit.values):
            raise ContractError(f"{name}: not measured in the planned epoch")
    return tuple(m for visit in visits.values() for m in visit.values)


def _scorecard_inputs(
    study: PairedStudyInputs,
    calibration: tuple[OutcomeMeasurement, ...],
    units: tuple[ScoredUnit, ...],
    unblinding: UnblindingRecord,
    manifest: SealedPredictions,
) -> ScorecardInputs:
    plan = study.plan
    return ScorecardInputs(
        preregistration=study.preregistration,
        evidence_rung=EvidenceRung.PAIRED_STUDY,
        split=plan.split,
        units=units,
        calibration=calibration,
        plant=study.plant,
        population=plan.population,
        plan=plan,
        unblinding=unblinding,
        seal=manifest,
    )


def _resolve(
    study: PairedStudyInputs, calibration: tuple[OutcomeMeasurement, ...]
) -> ScoringProtocol:
    """Resolve the rules the way the scorecard will, before any unit exists."""
    plan = study.plan
    digest = plan.body_digest()
    # Only the noise resolution is read here; nothing is scored under this seal.
    placeholder_seal = SealedPredictions.seal(
        study_id=plan.study_id,
        plan_digest=digest,
        preregistration_digest=study.preregistration.body_digest(),
        software_rung_digest=digest,
        data_manifest_digest=digest,
        calibration_digest=digest,
        receipt_digests=(digest,),
        prior_unblinding_digest=None,
    )
    placeholder = UnblindingRecord(
        study_id=plan.study_id,
        manifest_digest=placeholder_seal.manifest_digest,
        plan_digest=digest,
        preregistration_digest=study.preregistration.body_digest(),
        held_out_digest=digest,
        held_out_sources=(),
        evidence_use=EvidenceUse.EXPLORATORY,
    )
    return resolve_protocol(
        _scorecard_inputs(study, calibration, (), placeholder, placeholder_seal)
    )


def _fit_records(
    plan: StudyPlan, calibration: Iterable[OutcomeMeasurement]
) -> tuple[OutcomeMeasurement, ...]:
    """Drop quantities the instrument derives; they would fit its model."""
    direct = {
        (block.block_id, quantity)
        for block in plan.calibration_blocks
        for quantity, channel in plan.instrument_of(block).channels.items()
        if channel.observation is Observation.DIRECT
    }
    return tuple(m for m in calibration if (m.block_id, m.quantity) in direct)


def _noise_model(plan: StudyPlan, protocol: ScoringProtocol) -> NoiseModel:
    shots = plan.scored_shots_per_shaft
    repeatability = {t.quantity: t.repeatability_sd for t in protocol.thresholds}
    return NoiseModel(shots, shots, repeatability)


def _predict(
    study: PairedStudyInputs,
    calibration: tuple[OutcomeMeasurement, ...],
    conditions: Mapping[str, Mapping[str, float]],
    settings: CalibrationSettings,
    protocol: ScoringProtocol,
    n_samples: int,
) -> tuple[PredictionReceipt, ...]:
    """Fit every golfer and answer every held-out shaft."""
    plan, plant = study.plan, study.plant
    digest = plan.body_digest()
    words = [
        int(digest[i * _SEED_HEX : (i + 1) * _SEED_HEX], 16) for i in range(_SEED_WORDS)
    ]
    receipts: list[PredictionReceipt] = []
    for index, golfer in enumerate(plan.golfers):
        specs = [
            _intervention(plan, golfer, s, conditions) for s in plan.held_out_shaft_ids
        ]
        own = [m for m in calibration if m.subject_id == golfer]
        try:
            estimate = calibrate_subject(plant, own, conditions, settings)
        except ContractError as exc:
            logger.warning("the fit of golfer %s failed: %s", golfer, exc)
            receipts += [_failed_fit(plant, spec, exc) for spec in specs]
            continue
        # One stream per golfer keeps their Monte Carlo errors independent.
        stream = np.random.SeedSequence([*words, index])
        prediction = PredictionSettings(
            n_samples=n_samples,
            seed=int(stream.generate_state(1)[0]),
            interval_level=protocol.interval_level,
            population=plan.population,
            noise_model=_noise_model(plan, protocol),
        )
        receipts += predict_sweep(plant, estimate, specs, prediction)
    return tuple(receipts)


def _failed_fit(
    plant: PredictionPlant, spec: InterventionSpec, reason: ContractError
) -> PredictionReceipt:
    return PredictionReceipt.blocked(
        intervention=spec,
        plant_id=plant.plant_id,
        plant_version=plant.plant_version,
        blockers=(f"the calibration failed: {reason}",),
    )


def _intervention(
    plan: StudyPlan,
    golfer: str,
    shaft: str,
    conditions: Mapping[str, Mapping[str, float]],
) -> InterventionSpec:
    reference = plan.reference_shaft_id
    return InterventionSpec(
        intervention_id=cell_unit_id(golfer, shaft),
        kind="shaft_swap",
        description=(
            f"Golfer {golfer} plays shaft {shaft} instead of {reference} with head "
            f"{plan.head_id}"
        ),
        baseline_condition=conditions[reference],
        intervention_condition=conditions[shaft],
        adaptation_assumption=AdaptationAssumption.FIXED_HAND_MOTION,
    )


def _check_seal(
    study: PairedStudyInputs,
    manifest: SealedPredictions,
    receipts: Sequence[PredictionReceipt],
) -> None:
    """Refuse a seal of other inputs and any receipt that is not the sealed one."""
    if not isinstance(manifest, SealedPredictions):
        raise ContractError("manifest must be a SealedPredictions record")
    plan = study.plan
    current = {
        "study_id": plan.study_id,
        "plan_digest": plan.body_digest(),
        "preregistration_digest": study.preregistration.body_digest(),
        "data_manifest_digest": study.data_manifest.digest(),
        "calibration_digest": study.calibration.digest(),
    }
    changed = [name for name, v in current.items() if getattr(manifest, name) != v]
    if changed:
        raise ScoringRefusedError(f"the manifest was sealed for another {changed}")
    if tuple(item.digest() for item in receipts) != manifest.receipt_digests:
        raise ScoringRefusedError("the receipts are not exactly the sealed ones")
    questions = [item.intervention for item in receipts]
    expected = [cell_unit_id(golfer, shaft) for golfer, shaft in plan.targets]
    if [question.intervention_id for question in questions] != expected:
        raise ScoringRefusedError("the receipts do not answer the planned targets")
    plant = (study.plant.plant_id, study.plant.plant_version)
    if any((item.plant_id, item.plant_version) != plant for item in receipts):
        raise ScoringRefusedError(f"a receipt is not from plant {plant}")
