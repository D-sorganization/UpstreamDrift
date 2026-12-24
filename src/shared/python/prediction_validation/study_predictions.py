"""Predictions of a paired study, and the check of their seal (MPL-12).

The same functions make the predictions before sealing and make them again when a
seal is checked, so a receipt that anyone wrote or changed by hand is found: it is
not what the plant predicts from the sealed calibration data, conditions, settings
and seed. Both need the plant to be deterministic. Rounding differs between machines
and library versions, so numbers are compared within :data:`INTERVAL_SHARE` of the
predictive interval, and everything that is not a computed number exactly.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Final

import numpy as np

from src.shared.python.prediction_validation.baselines import KinematicRegression
from src.shared.python.prediction_validation.calibration import calibrate_subject
from src.shared.python.prediction_validation.canonical import rebuilt
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.intervention import InterventionSpec
from src.shared.python.prediction_validation.measurement import (
    OutcomeMeasurement,
    cell_unit_id,
)
from src.shared.python.prediction_validation.plant import PredictionPlant
from src.shared.python.prediction_validation.prediction import (
    PredictionSettings,
    predict_sweep,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import (
    NoiseModel,
    PredictedChange,
    PredictionReceipt,
)
from src.shared.python.prediction_validation.scorecard_inputs import resolve_rules
from src.shared.python.prediction_validation.sealing import (
    SealedPredictions,
    software_versions,
)
from src.shared.python.prediction_validation.study_baseline import (
    fit_study_regressions,
    regressions_agree,
)
from src.shared.python.prediction_validation.study_evidence import (
    PairedStudyInputs,
    calibration_measurements,
    rebuilt_study,
)
from src.shared.python.prediction_validation.study_plan import Observation, StudyPlan
from src.shared.python.prediction_validation.synthetic_validation import (
    reference_synthetic_config,
    require_software_rung_passed,
    run_synthetic_validation,
)
from src.shared.python.prediction_validation.vocabulary import (
    AdaptationAssumption,
    EvidenceRung,
    PredictionStatus,
)

__all__ = [
    "INTERVAL_SHARE",
    "check_seal",
    "fitted_baselines",
    "paired_protocol",
    "predict_targets",
    "software_rung_digest",
]

logger = logging.getLogger(__name__)

#: How far a repeated prediction may be from the sealed one, as a share of the width
#: of the sealed predictive interval. The interval ends themselves carry a Monte
#: Carlo error of some percent of that width, a hundred times more, so nothing that
#: is scored could turn on it. Rounding is many orders smaller.
INTERVAL_SHARE: Final = 1e-4
#: Relative rounding allowed in the noise that the receipt states.
_NOISE_TOLERANCE: Final = 1e-9
#: Relative rounding allowed in the fit quality, which is printed and not scored.
_FIT_TOLERANCE: Final = 1e-4

_SEED_WORDS: Final = 4
_SEED_HEX: Final = 8
#: Recent results kept, so that scoring and every promotion of one study do not
#: repeat the work. The key holds the digests of all inputs and the plant object.
_REMEMBERED: Final = 4


def software_rung_digest(preregistration: PreRegistration) -> str:
    """Run the software self-check of these rules and return its scorecard digest.

    Raises:
        ScoringRefusedError: If it did not pass.
    """
    return _software_rung(json.dumps(preregistration.to_dict(), sort_keys=True))


@lru_cache(maxsize=_REMEMBERED)
def _software_rung(document: str) -> str:
    """Run the self-check of a document given as text, which can be a cache key."""
    preregistration = PreRegistration.from_dict(json.loads(document))
    result = run_synthetic_validation(reference_synthetic_config(preregistration))
    require_software_rung_passed(result)
    return result.scorecard.digest()


def paired_protocol(
    study: PairedStudyInputs, calibration: tuple[OutcomeMeasurement, ...]
) -> ScoringProtocol:
    """Resolve the rules the way the scorecard will, before any unit exists."""
    plan = study.plan
    return resolve_rules(
        study.preregistration,
        EvidenceRung.PAIRED_STUDY,
        plan.split,
        calibration,
        plan=plan,
    )


def fitted_baselines(study: PairedStudyInputs) -> dict[str, KinematicRegression]:
    """Fit the regression baseline of every quantity on the calibration shots."""
    return fit_study_regressions(
        calibration_measurements(study),
        study.calibration.kinematics,
        study.preregistration.kinematic_regression,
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
    freedom = {
        t.quantity: t.degrees_of_freedom
        for t in protocol.thresholds
        if t.degrees_of_freedom is not None
    }
    return NoiseModel(shots, shots, repeatability, freedom)


@dataclass(frozen=True)
class _Question:
    """Inputs of a prediction, compared by the digests of the rebuilt records.

    The records themselves are not compared, because an altered one can say that it
    equals another.
    """

    plant: PredictionPlant
    digests: tuple[tuple[str, str], ...]
    study: PairedStudyInputs = field(compare=False)


def predict_targets(study: PairedStudyInputs) -> tuple[PredictionReceipt, ...]:
    """Fit every golfer and answer every held-out shaft, in the order of the plan.

    A failed fit gives blocked receipts. The result depends on ``study`` alone.

    Raises:
        PredictionValidationError: If a calibration record or the rules are refused.
    """
    given = rebuilt_study(study)
    digests = tuple(given.sealed_digests().items())
    kept = _predict(_Question(given.plant, digests, given))
    # Copies, so that nobody can alter what the cache holds.
    return tuple(rebuilt(receipt, PredictionReceipt) for receipt in kept)


@lru_cache(maxsize=_REMEMBERED)
def _predict(question: _Question) -> tuple[PredictionReceipt, ...]:
    """Predict once per question."""
    study = question.study
    plan, plant = study.plan, study.plant
    shots = calibration_measurements(study)
    protocol = paired_protocol(study, shots)
    calibration = _fit_records(plan, shots)
    digest = plan.body_digest()
    words = [
        int(digest[i * _SEED_HEX : (i + 1) * _SEED_HEX], 16) for i in range(_SEED_WORDS)
    ]
    receipts: list[PredictionReceipt] = []
    for index, golfer in enumerate(plan.golfers):
        specs = [
            _intervention(study, golfer, shaft) for shaft in plan.held_out_shaft_ids
        ]
        own = [m for m in calibration if m.subject_id == golfer]
        try:
            estimate = calibrate_subject(plant, own, study.conditions, study.settings)
        except ContractError as exc:
            logger.warning("the fit of golfer %s failed: %s", golfer, exc)
            receipts += [_failed_fit(plant, spec, exc) for spec in specs]
            continue
        # One stream per golfer keeps their Monte Carlo errors independent.
        stream = np.random.SeedSequence([*words, index])
        prediction = PredictionSettings(
            n_samples=study.n_samples,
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
    study: PairedStudyInputs, golfer: str, shaft: str
) -> InterventionSpec:
    plan, conditions = study.plan, study.conditions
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


def check_seal(
    study: PairedStudyInputs,
    manifest: SealedPredictions,
    receipts: Sequence[PredictionReceipt],
) -> None:
    """Refuse a seal of other inputs, and receipts the plant did not predict.

    The digests of the inputs come first and the predictions last, because only
    those take long.

    Raises:
        ScoringRefusedError: If the seal names other inputs or another software
            self-check, a receipt is not the sealed one, belongs to another plant or
            configuration, or a receipt or a baseline is not what the sealed inputs
            give, which include the calibration data. The self-check must pass
            again; its digest is compared only under the sealed software versions,
            because it changes with the last digit of any number.
    """
    if not isinstance(manifest, SealedPredictions):
        raise ContractError("manifest must be a SealedPredictions record")
    current = study.sealed_digests()
    changed = [name for name, v in current.items() if getattr(manifest, name) != v]
    if changed:
        raise ScoringRefusedError(f"the manifest was sealed for another {changed}")
    if tuple(item.digest() for item in receipts) != manifest.receipt_digests:
        raise ScoringRefusedError("the receipts are not exactly the sealed ones")
    _check_origin(study, receipts)
    software = software_rung_digest(study.preregistration)
    same_versions = dict(manifest.software_versions) == software_versions()
    if same_versions and software != manifest.software_rung_digest:
        raise ScoringRefusedError(
            "the manifest names another software self-check than these rules give"
        )
    protocol = paired_protocol(study, calibration_measurements(study))
    noise = {t.quantity: t.repeatability_sd for t in protocol.thresholds}
    sealed, fitted = manifest.baseline_regressions, fitted_baselines(study)
    if not regressions_agree(sealed, fitted, noise):
        raise ScoringRefusedError(
            "the sealed regression baselines are not what the calibration data give"
        )
    again = predict_targets(study)
    if any(
        not _receipts_agree(old, new) for old, new in zip(receipts, again, strict=True)
    ):
        raise ScoringRefusedError(
            "the receipts are not what the plant predicts from the sealed inputs"
        )


def _receipts_agree(sealed: PredictionReceipt, again: PredictionReceipt) -> bool:
    """Whether two receipts differ by no more than rounding."""
    first, second = sealed.noise_model, again.noise_model
    if first is not None and second is not None:
        if not _noise_agrees(first, second):
            return False
        again = replace(again, noise_model=first)
    fit, refit = sealed.reduced_chi_square, again.reduced_chi_square
    if fit is not None and refit is not None:
        if not math.isclose(fit, refit, rel_tol=_FIT_TOLERANCE):
            return False
        again = replace(again, reduced_chi_square=fit)
    if len(sealed.changes) != len(again.changes):
        return False
    pairs = zip(sealed.changes, again.changes, strict=True)
    if any(not _changes_agree(old, new) for old, new in pairs):
        return False
    return sealed == replace(again, changes=sealed.changes)


def _noise_agrees(sealed: NoiseModel, again: NoiseModel) -> bool:
    spread = again.repeatability_sd
    if set(sealed.repeatability_sd) != set(spread) or not all(
        math.isclose(value, spread[name], rel_tol=_NOISE_TOLERANCE)
        for name, value in sealed.repeatability_sd.items()
    ):
        return False
    return sealed == replace(again, repeatability_sd=sealed.repeatability_sd)


def _numbers(change: PredictedChange) -> tuple[float, ...]:
    predictive = change.predictive_interval or ()
    values = (change.baseline_value, change.predicted_value, change.change)
    return (*values, *change.expected_interval, *predictive)


def _changes_agree(sealed: PredictedChange, again: PredictedChange) -> bool:
    if sealed.predictive_interval is None or again.predictive_interval is None:
        return sealed == again
    low, high = sealed.predictive_interval
    allowed = INTERVAL_SHARE * (high - low)
    kept = replace(
        again,
        baseline_value=sealed.baseline_value,
        predicted_value=sealed.predicted_value,
        change=sealed.change,
        expected_interval=sealed.expected_interval,
        predictive_interval=sealed.predictive_interval,
    )
    return kept == sealed and all(
        abs(old - new) <= allowed
        for old, new in zip(_numbers(sealed), _numbers(again), strict=True)
    )


def _check_origin(
    study: PairedStudyInputs, receipts: Sequence[PredictionReceipt]
) -> None:
    """Refuse receipts of other targets, another plant or configuration."""
    plan, plant = study.plan, study.plant
    if len(receipts) != len(plan.targets):
        raise ScoringRefusedError("the receipts do not answer the planned targets")
    stages = plant.stage_provenance()
    for receipt in receipts:
        if (receipt.plant_id, receipt.plant_version) != (
            plant.plant_id,
            plant.plant_version,
        ):
            raise ScoringRefusedError(f"a receipt is not from plant {plant.plant_id}")
        # A golfer without a fit has a blocked receipt, which names no stage.
        if receipt.status is PredictionStatus.BLOCKED:
            continue
        if receipt.stages != stages:
            raise ScoringRefusedError(
                "a receipt was made with another configuration of the plant"
            )
