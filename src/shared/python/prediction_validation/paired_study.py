"""Two-phase driver of the paired shaft study (epic #17175, MPL-12).

:func:`seal_predictions` calibrates each golfer on calibration data, predicts
every held-out shaft and seals the receipts. :func:`score_study` checks the seal,
opens the unblinding log, reads the held-out data once, logs the reading and
scores it on the paired-study rung. Between the two nothing can be chosen: shots,
clusters, noise and exclusions follow from the signed plan, the signed
pre-registration and the data manifest written at collection time.

What is checked: signatures and digests of both documents, bench-record digests,
the condition of every shaft against its bench record, the software self-check, the predictions themselves, every planned shot, the role
and dataset of every record, and that each record names a raw export listed in the
data manifest. With an export directory the raw files are hashed again.
:func:`~.scorecard.build_scorecard` repeats these checks, except the bench records
and the raw files, so calling it directly gains nothing.

What cannot be checked: records that were invented consistently, together with
their raw exports, look the same as measured ones. Nor can software see that
held-out data was opened elsewhere before sealing, that the log was deleted, or
that a second attempt was made in a new directory, or that a plant runs other models
than its stages name. The signatures of the plan and the document stand for that part.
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
from src.shared.python.prediction_validation.comparability import ExcludedPair
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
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
from src.shared.python.prediction_validation.sealing import (
    SealedPredictions,
    UnblindingRecord,
    current_log_digest,
    open_unblinding,
    read_unblinding_log,
    record_unblinding,
    require_consistent_log,
    software_versions,
)
from src.shared.python.prediction_validation.study_evidence import (
    PairedStudyInputs,
    StudyEvidence,
    calibration_measurements,
    derive_units,
)
from src.shared.python.prediction_validation.study_noise import study_noise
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
    verify_raw_exports,
)
from src.shared.python.prediction_validation.study_report import (
    ReportFacts,
    render_study_report,
)
from src.shared.python.prediction_validation.vocabulary import (
    EvidenceRung,
    PredictionStatus,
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
    directory: Path,
) -> SealingResult:
    """Predict every held-out shaft and seal the predictions.

    Args:
        study: Plan, rules, plant, calibration data, conditions and fit settings.
        bench_records: Measured bench record of every shaft of the plan.
        directory: Where the manifest and the unblinding log are kept. An
            existing log is named in the seal; nothing is written.

    Raises:
        PredictionValidationError: If a document is not signed, a digest does not
            match, a bench record is not measured evidence or not the shaft that the
            conditions describe, a record is held out,
            generated, open data, missing or unplanned, or the software rung did
            not pass.
    """
    plan = study.plan
    study.require_signed()
    blockers = physical_blockers(study.plant)
    if blockers:
        return SealingResult(None, (), blockers)
    benched = _check_bench_records(plan, bench_records)
    check_bench_conditions(
        study.plant, plan.reference_shaft_id, benched, study.conditions
    )
    _check_outcomes(study)
    check_data_manifest(plan, study.preregistration, study.data_manifest)
    calibration_measurements(study)
    prior = current_log_digest(directory)
    software = software_rung_digest(study.preregistration)
    receipts = predict_targets(study)
    if all(receipt.status is PredictionStatus.BLOCKED for receipt in receipts):
        # Reading the held-out data now would spend it without testing anything.
        reasons = dict.fromkeys(b for receipt in receipts for b in receipt.blockers)
        return SealingResult(None, receipts, tuple(reasons))
    manifest = SealedPredictions.seal(
        **study.sealed_digests(),
        software_rung_digest=software,
        software_versions=software_versions(),
        baseline_regressions=fitted_baselines(study),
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
        study: The same inputs as at sealing.
        manifest: The seal.
        receipts: The sealed receipts, in their sealed order.
        load_held_out: Reads the held-out records. It is called once, after every
            check that does not need its result has passed and the log says that
            the data is being opened.
        directory: Directory of the unblinding log, beside the manifest.
        export_directory: Directory of the raw exports. If given, every file is
            hashed again before the held-out data is read.

    Raises:
        PredictionValidationError: If a check fails. Once the held-out data may
            have been read, the log on disk says so, whatever fails afterwards.
        OSError: If the unblinding log cannot be written.
    """
    study.require_signed()
    plant = study.plant
    blockers = physical_blockers(plant)
    if blockers:
        raise ScoringRefusedError(f"open prerequisites: {'; '.join(blockers)}")
    check_seal(study, manifest, receipts)
    require_consistent_log(directory, manifest)
    if export_directory is not None:
        verify_raw_exports(study.data_manifest, export_directory)

    open_unblinding(directory, manifest, study.data_manifest.export_digests)
    held_out = load_held_out()
    if not isinstance(held_out, StudyRecords):
        raise ContractError("load_held_out must return StudyRecords")
    unblinding = record_unblinding(
        directory, manifest, held_out.digest(), held_out.sources
    )
    evidence = StudyEvidence(
        study=study,
        manifest=manifest,
        receipts=tuple(receipts),
        held_out=held_out,
        directory=directory,
    )
    calibration = calibration_measurements(study)
    protocol = paired_protocol(study, calibration)
    units, excluded = derive_units(evidence, protocol)
    plan = study.plan
    inputs = ScorecardInputs(
        preregistration=study.preregistration,
        evidence_rung=EvidenceRung.PAIRED_STUDY,
        split=plan.split,
        units=units,
        calibration=calibration,
        plant=plant,
        population=plan.population,
        plan=plan,
        unblinding=unblinding,
        evidence=evidence,
    )
    scorecard = build_scorecard(inputs)
    logger.info("paired study verdict: %s", scorecard.verdict.value)
    log = read_unblinding_log(directory)
    facts = ReportFacts(
        planned_pairs=plan.planned_units * len(protocol.scored_quantities),
        exports_hashed=export_directory is not None,
        failed_openings=log.failed_openings(manifest.manifest_digest) if log else 0,
        noise=_scored_noise(study, protocol.scored_quantities),
        sealed_versions=manifest.software_versions,
    )
    return StudyResult(
        scorecard=scorecard,
        scorecard_inputs=inputs,
        excluded_pairs=excluded,
        unblinding=unblinding,
        report=render_study_report(
            plan,
            study.data_manifest,
            scorecard,
            unblinding,
            excluded,
            facts,
        ),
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
