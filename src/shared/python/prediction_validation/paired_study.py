"""Two-phase driver of the paired shaft study (epic #17175, MPL-12).

:func:`seal_predictions` calibrates each golfer on calibration data, predicts
every held-out shaft and seals the receipts. :func:`score_study` checks the seal,
opens the unblinding log, reads the held-out data once, logs the reading and
scores it on the paired-study rung. Between the two nothing can be chosen: shots,
clusters, noise and exclusions follow from the signed plan, the signed
pre-registration and the data manifest written at collection time.

What is checked: signatures and digests of both documents, bench-record digests,
the condition of every shaft against its bench record, the software self-check, the
predictions themselves, every planned shot, the unit of every kinematic feature, the role
and dataset of every record, and that each record names a raw export listed in the
data manifest. With an export directory the raw files are hashed again.
:func:`~.scorecard.build_scorecard` repeats these checks, except the bench records
and the raw files, so calling it directly gains nothing. Every record is rebuilt from
its own document first (:mod:`~.canonical`), so an altered object gains nothing either.

What cannot be checked: records that were invented consistently, kinematics as well as
outcomes, together with their raw exports, look the same as measured ones. Nor can
software see that held-out data was opened elsewhere before sealing, that the log was
deleted, that a second attempt was made in a new directory, that a plant runs other
models than its stages name, or that code in the same process replaced this library. A
tier is therefore only as good as the process that computed it; a claim is checked by
computing it again from the study files with ``ud-sim predict study verify``. The
signatures of the plan and the document stand for the rest.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from src.shared.python.prediction_validation.bench_conditions import (
    check_bench_conditions,
)
from src.shared.python.prediction_validation.bench_record import (
    ShaftBenchRecord,
    require_bench_evidence,
)
from src.shared.python.prediction_validation.canonical import rebuilt
from src.shared.python.prediction_validation.comparability import ExcludedPair
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.noise_basis import (
    RepeatBlockBasis,
    joined_reasons,
    noise_blockers,
    repeat_block_basis,
)
from src.shared.python.prediction_validation.plausible_values import (
    require_plausible,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.repeat_blocks import NullChangeNoise
from src.shared.python.prediction_validation.scorecard import (
    Scorecard,
    ScorecardInputs,
    build_scorecard,
)
from src.shared.python.prediction_validation.scorecard_inputs import (
    physical_blockers,
)
from src.shared.python.prediction_validation.sealed_rules import RuleChange
from src.shared.python.prediction_validation.sealing import (
    SealedPredictions,
    UnblindingRecord,
    completed_reading,
    current_log_digest,
    open_unblinding,
    read_unblinding_log,
    record_seal,
    record_unblinding,
    require_sealed_rules,
    software_versions,
)
from src.shared.python.prediction_validation.study_evidence import (
    PairedStudyInputs,
    StudyEvidence,
    calibration_measurements,
    calibration_spreads,
    derive_units,
    rebuilt_study,
)
from src.shared.python.prediction_validation.study_baseline import (
    unusable_features,
)
from src.shared.python.prediction_validation.study_noise import (
    lost_repeat_blocks,
    study_noise,
)
from src.shared.python.prediction_validation.study_plan import StudyPlan
from src.shared.python.prediction_validation.study_predictions import (
    check_seal,
    fitted_baselines,
    paired_protocol,
    predict_targets,
    software_rung_digest,
)
from src.shared.python.prediction_validation.study_records import (
    StudyRecords,
    check_data_manifest,
    listed,
    rebuilt_records,
    verify_raw_exports,
)
from src.shared.python.prediction_validation.study_report import (
    ReportFacts,
    render_study_report,
)
from src.shared.python.prediction_validation.vocabulary import (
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


@dataclass(frozen=True)
class SealingResult:
    """Outcome of :func:`seal_predictions`.

    Attributes:
        manifest: The seal, or ``None`` when ``blockers`` is not empty.
        receipts: One per golfer and held-out shaft, in the order of
            :attr:`~.study_plan.StudyPlan.targets`. A failed fit gives blocked
            receipts, which lower the yield.
        blockers: Why nothing was sealed: open prerequisite findings, a reason for
            every quantity (too few usable repeat blocks, noise above its ceiling, a
            kinematic feature that cannot be used or has no spread), or that no golfer could be fitted.
            The held-out data is then still unread.
        repeat_blocks: Null change and excluded shots of every repeat block, from
            calibration data alone. Empty if open findings stopped the sealing.
        rule_changes: What was changed in the rules since earlier seals of the study in
            the same directory, all of which had reported the calibration noise.
    """

    manifest: SealedPredictions | None
    receipts: tuple[PredictionReceipt, ...]
    blockers: tuple[str, ...]
    repeat_blocks: tuple[RepeatBlockBasis, ...] = ()
    rule_changes: tuple[RuleChange, ...] = ()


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
    directory: Path,
) -> SealingResult:
    """Predict every held-out shaft and seal the predictions.

    Unsigned documents and a plant with open findings stop the sealing first. The
    software self-check comes next, before any bench record or calibration value is
    examined. If it does not pass, nothing is logged, because no noise was computed.

    Args:
        study: Plan, rules, plant, calibration data, conditions and fit settings.
        bench_records: Measured bench record of every shaft of the plan.
        directory: Where the manifest and the unblinding log are kept. An
            existing log is named in the seal. The rules that were used are added to
            the log, with what changed in them since earlier seals, before anything
            of the calibration noise is shown: before the first warning about a
            quantity that will not be scored, whatever fails after it, and again with
            the digest of a completed seal. Nothing else is written.

    Raises:
        OSError: If the log cannot be written. The noise has then not been shown.
        PredictionValidationError: If a document is not signed, a digest does not
            match, a bench record is not measured evidence or not the shaft that the
            conditions describe, a record is held out,
            generated, open data, missing or unplanned.
        ScoringRefusedError: If the software self-check did not pass, whatever is
            wrong with the measured records.
    """
    study = rebuilt_study(study)
    plan = study.plan
    study.require_signed()
    blockers = physical_blockers(study.plant)
    if blockers:
        return SealingResult(None, (), blockers)
    software = software_rung_digest(study.preregistration)
    benched = _check_bench_records(plan, bench_records)
    check_bench_conditions(
        study.plant, plan.reference_shaft_id, benched, study.conditions
    )
    _check_outcomes(study)
    check_data_manifest(plan, study.preregistration, study.data_manifest)
    current_log_digest(directory)  # An unreadable log is refused before the work.
    basis = _repeat_block_basis(study)
    regressions = fitted_baselines(study)
    unscored = joined_reasons(
        noise_blockers(
            plan,
            calibration_measurements(study),
            study.data_manifest,
            study.preregistration,
        ),
        unusable_features(regressions, calibration_spreads(study)),
    )
    # The reasons state the noise, so the entry comes before every use of them.
    entry = record_seal(directory, study.seal_entry(None)) if unscored else None
    if entry and set(unscored) == set(study.preregistration.scored_quantities):
        blockers = tuple(unscored.values())
        return SealingResult(None, (), blockers, basis, entry.rule_changes)
    prior = current_log_digest(directory)
    for reason in unscored.values():
        logger.warning("will not be scored: %s", reason)
    receipts = predict_targets(study)
    if all(receipt.status is PredictionStatus.BLOCKED for receipt in receipts):
        # Reading the held-out data now would spend it without testing anything.
        reasons = dict.fromkeys(b for receipt in receipts for b in receipt.blockers)
        entry = entry or record_seal(directory, study.seal_entry(None))
        changes = entry.rule_changes
        return SealingResult(None, receipts, tuple(reasons), basis, changes)
    manifest = SealedPredictions.seal(
        **study.sealed_digests(),
        software_rung_digest=software,
        software_versions=software_versions(),
        baseline_regressions=regressions,
        receipt_digests=tuple(receipt.digest() for receipt in receipts),
        prior_unblinding_digest=prior,
    )
    entry = record_seal(directory, study.seal_entry(manifest.manifest_digest))
    logger.info("sealed %d predictions of study %s", len(receipts), plan.study_id)
    return SealingResult(manifest, receipts, (), basis, entry.rule_changes)


def score_study(
    study: PairedStudyInputs,
    manifest: SealedPredictions,
    receipts: Sequence[PredictionReceipt],
    load_held_out: Callable[[], StudyRecords],
    directory: Path,
    *,
    export_directory: Path | None = None,
    recompute: bool = False,
) -> StudyResult:
    """Check the seal, read the held-out data once and score it.

    Args:
        study: The same inputs as at sealing.
        manifest: The seal.
        receipts: The sealed receipts, in their sealed order.
        load_held_out: Reads the held-out records. It is called once, after every
            check that does not need its result has passed and the log says that
            the data is being opened.
        directory: Directory of the unblinding log, beside the manifest.
        export_directory: Directory of the raw exports. If given, every file is
            hashed again before the held-out data is read.
        recompute: Compute the result of a logged reading again. Nothing is written,
            and other data or another seal than the logged one is refused.

    Raises:
        PredictionValidationError: If a check fails. Once the held-out data may
            have been read, the log on disk says so, whatever fails afterwards.
        OSError: If the unblinding log cannot be written.
    """
    study = rebuilt_study(study)
    manifest = rebuilt(manifest, SealedPredictions)
    receipts = tuple(rebuilt(receipt, PredictionReceipt) for receipt in receipts)
    study.require_signed()
    plant = study.plant
    blockers = physical_blockers(plant)
    if blockers:
        raise ScoringRefusedError(f"open prerequisites: {'; '.join(blockers)}")
    check_seal(study, manifest, receipts)
    own_rules = study.seal_entry(manifest.manifest_digest)
    require_sealed_rules(directory, manifest, own_rules)
    if export_directory is not None:
        verify_raw_exports(study.data_manifest, export_directory)

    held_out, unblinding = _read_held_out(
        study, manifest, load_held_out, directory, recompute=recompute
    )
    evidence = StudyEvidence(
        study=study,
        manifest=manifest,
        receipts=receipts,
        held_out=held_out,
        directory=directory,
    )
    calibration = calibration_measurements(study)
    protocol = paired_protocol(study, calibration)
    derived = derive_units(evidence, protocol)
    plan = study.plan
    inputs = ScorecardInputs(
        preregistration=study.preregistration,
        evidence_rung=EvidenceRung.PAIRED_STUDY,
        split=plan.split,
        units=derived.units,
        calibration=calibration,
        plant=plant,
        population=plan.population,
        plan=plan,
        unblinding=unblinding,
        evidence=evidence,
    )
    scorecard = build_scorecard(inputs)
    logger.info("paired study verdict: %s", scorecard.verdict.value)
    facts = _report_facts(
        evidence, protocol, exports_hashed=export_directory is not None
    )
    return StudyResult(
        scorecard=scorecard,
        scorecard_inputs=inputs,
        excluded_pairs=derived.excluded,
        unblinding=unblinding,
        report=render_study_report(
            plan,
            study.data_manifest,
            scorecard,
            unblinding,
            derived.excluded,
            facts,
        ),
    )


def _read_held_out(
    study: PairedStudyInputs,
    manifest: SealedPredictions,
    load_held_out: Callable[[], StudyRecords],
    directory: Path,
    *,
    recompute: bool,
) -> tuple[StudyRecords, UnblindingRecord]:
    """Read the held-out data and return it with its log entry.

    The opening is logged before the data is loaded. With ``recompute`` nothing is
    written, and the log must hold a completed reading of the same data already.
    """
    if recompute:
        completed_reading(directory, manifest)
    else:
        open_unblinding(directory, manifest, study.data_manifest.export_digests)
    held_out = load_held_out()
    if not isinstance(held_out, StudyRecords):
        raise ContractError("load_held_out must return StudyRecords")
    held_out = rebuilt_records(held_out)
    # A wrong unit or an implausible value is a reading that failed, not one that was
    # completed.
    rules = study.preregistration
    held_out.require_units(rules.kinematic_regression.feature_units)
    require_plausible(
        study.plan,
        rules,
        held_out.measurements,
        held_out.kinematics,
        SplitRole.HELD_OUT,
    )
    digest = held_out.digest()
    if recompute:
        return held_out, completed_reading(directory, manifest, digest)
    return held_out, record_unblinding(directory, manifest, digest, held_out.sources)


def _repeat_block_basis(study: PairedStudyInputs) -> tuple[RepeatBlockBasis, ...]:
    """Return what the noise of every scored quantity is made of."""
    return repeat_block_basis(
        study.plan,
        calibration_measurements(study),
        study.data_manifest,
        study.preregistration.scored_quantities,
    )


def _report_facts(
    evidence: StudyEvidence, protocol: ScoringProtocol, *, exports_hashed: bool
) -> ReportFacts:
    """Collect what the report says besides the records themselves."""
    study, manifest = evidence.study, evidence.manifest
    plan, quantities = study.plan, protocol.scored_quantities
    log = read_unblinding_log(evidence.directory)
    shots = calibration_measurements(study)
    return ReportFacts(
        planned_pairs=plan.planned_units * len(quantities),
        exports_hashed=exports_hashed,
        failed_openings=log.failed_openings(manifest.manifest_digest) if log else 0,
        noise=_scored_noise(study, quantities),
        lost_repeat_blocks=tuple(
            lost
            for quantity in quantities
            for lost in lost_repeat_blocks(plan, shots, study.data_manifest, quantity)
        ),
        repeat_blocks=_repeat_block_basis(study),
        rules=study.preregistration.paired_study,
        probe_sds=study.settings.linearity_probe_sds,
        design_tolerance=study.settings.linearity_design_tolerance,
        sealed_versions=manifest.software_versions,
    )


def _scored_noise(
    study: PairedStudyInputs, quantities: Sequence[str]
) -> dict[str, NullChangeNoise]:
    """Return the noise of the repeat blocks with its published diagnostic."""
    rules = study.preregistration.paired_study
    minimum = rules.min_null_change_degrees_of_freedom
    found = study_noise(study.plan, calibration_measurements(study), minimum)
    return {name: found[name] for name in quantities}


def _check_bench_records(
    plan: StudyPlan, records: Sequence[ShaftBenchRecord]
) -> dict[str, ShaftBenchRecord]:
    """Return the records by shaft; refuse a missing, changed or generated one."""
    records = [rebuilt(item, ShaftBenchRecord) for item in records]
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
    return by_shaft


def _check_outcomes(study: PairedStudyInputs) -> None:
    scored = set(study.preregistration.scored_quantities)
    absent = scored - set(study.plant.outcome_quantities)
    if absent:
        raise ContractError(f"the plant does not predict {sorted(absent)}")
