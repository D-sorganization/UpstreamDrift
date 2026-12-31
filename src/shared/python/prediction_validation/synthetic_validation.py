"""End-to-end software rung on a manufactured plant (MPL-6, issue #17181).

A study is drawn from a truth plant, a model plant is calibrated on its
calibration shots, and the held-out changes are predicted and scored by the same
components, gates and pre-registered rules as measured data. A pass shows that
the software recovers a known answer. It says nothing about golfers, and the
synthetic rung can never promote a claim.

This is the stop condition of epic #17175. The open-data driver, sealing and scoring
of a paired study, and the study commands that read calibration shots call
:func:`software_rung_digest` before they examine measured data. It runs the reference
self-check and applies :func:`require_software_rung_passed`. Functions that only read,
convert or fit records do not call it.

A study without a real effect fails on purpose. If the intervention barely moves
an outcome, no model can show that it beats ``no_change``, so there is nothing to
publish even when the prediction is exact.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import MappingProxyType
from typing import ClassVar, Final

import numpy as np

from src.shared.python.prediction_validation.baselines import (
    KINEMATIC_REGRESSION,
    NO_CHANGE,
    KinematicRecord,
    KinematicRegression,
    fit_kinematic_regression,
    kinematic_regression_change,
    no_change_prediction,
)
from src.shared.python.prediction_validation.calibration import (
    CalibrationSettings,
    calibrate_subject,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.manufactured_plant import (
    HAND_SPEED_FEATURE,
    REFERENCE_CONDITION,
    SUBJECT_PARAMETERS,
    ManufacturedPlant,
)
from src.shared.python.prediction_validation.measurement import cell_unit_id
from src.shared.python.prediction_validation.plant import PredictionPlant
from src.shared.python.prediction_validation.prediction import (
    PredictionSettings,
    predict_sweep,
)
from src.shared.python.prediction_validation.preregistration import (
    PreRegistration,
    SignOff,
    SignOffStatus,
)
from src.shared.python.prediction_validation.prerequisites import Prerequisite
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import (
    NoiseModel,
    PredictionReceipt,
)
from src.shared.python.prediction_validation.scorecard import (
    Scorecard,
    ScorecardInputs,
    build_scorecard,
)
from src.shared.python.prediction_validation.scorecard_inputs import (
    open_prerequisites,
    resolve_protocol,
)
from src.shared.python.prediction_validation.scoring import ScoredUnit
from src.shared.python.prediction_validation.split import SplitPlan, declared_split
from src.shared.python.prediction_validation.synthetic_study import (
    SyntheticStudy,
    SyntheticStudyDesign,
    generate_synthetic_study,
)
from src.shared.python.prediction_validation.vocabulary import (
    ContractRecord,
    EvidenceRung,
    ScorecardVerdict,
    require_count,
    require_sha256,
    require_text_tuple,
)

__all__ = [
    "SYNTHETIC_POPULATION",
    "PreRegistrationRestriction",
    "SyntheticValidationConfig",
    "SyntheticValidationResult",
    "reference_synthetic_config",
    "reference_synthetic_design",
    "require_software_rung_passed",
    "restrict_preregistration",
    "run_synthetic_validation",
    "score_receipt",
    "software_rung_digest",
]

logger = logging.getLogger(__name__)

#: Population on every receipt and scorecard of this rung.
SYNTHETIC_POPULATION: Final = "synthetic subjects of a manufactured study"
_VIEW_SUFFIX: Final = "/synthetic-rung-view"
#: Passed self-checks kept, so that every step of one study does not repeat it.
_REMEMBERED: Final = 4

UnitKey = tuple[str, str]


@dataclass(frozen=True, kw_only=True)
class SyntheticValidationConfig:
    """Inputs of one software-rung run.

    Attributes:
        truth_plant: Plant the shots are drawn from.
        model_plant: Plant that is calibrated and scored.
        design: Study design. It must observe at least one pre-registered
            kinematic feature, and no held-out condition may equal a calibration
            condition.
        preregistration: Loaded document; a draft is enough for this rung.
        calibration: Settings of every subject's fit.
        n_samples: Parameter draws per prediction.
        prediction_seed: Seed of the predictions. Each subject gets its own
            stream derived from it, separate from the study's noise.
        prerequisites: Audit findings to gate on; ``None`` reads the committed
            ledger.

    Raises:
        ContractError: If the design cannot be scored.
    """

    truth_plant: PredictionPlant
    model_plant: PredictionPlant
    design: SyntheticStudyDesign
    preregistration: PreRegistration
    calibration: CalibrationSettings
    n_samples: int
    prediction_seed: int
    prerequisites: tuple[Prerequisite, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse a design that would score a no-op or a seen condition."""
        require_count(self.n_samples, "n_samples", 1)
        require_count(self.prediction_seed, "prediction_seed", 0)
        held_out_conditions = self.design.held_out_conditions
        calibration_conditions = self.design.calibration_conditions
        for held_out, parameters in held_out_conditions.items():
            for seen, calibrated in calibration_conditions.items():
                if parameters == calibrated:
                    raise ContractError(
                        f"held-out condition {held_out!r} equals calibration "
                        f"condition {seen!r}; a no-op or a seen condition must not "
                        "be scored"
                    )
        if not self.features:
            raise ContractError(
                "the design observes no pre-registered kinematic feature, so the "
                f"{KINEMATIC_REGRESSION} baseline cannot be fitted"
            )

    @property
    def features(self) -> tuple[str, ...]:
        """Pre-registered kinematic features that the design observes."""
        observed = self.design.kinematic_noise_sd or {}
        rule = self.preregistration.kinematic_regression
        return tuple(name for name in rule.features if name in observed)


@dataclass(frozen=True)
class PreRegistrationRestriction(ContractRecord):
    """What the synthetic rung leaves out of the pre-registration.

    Attributes:
        source_digest: Body digest of the full pre-registration.
        scored_quantities: Registered quantities that are scored here.
        omitted_quantities: Registered quantities the model plant does not
            produce. They are untested by this rung.
        features: Registered kinematic features the study observes.
        omitted_features: Registered kinematic features it does not observe.
    """

    schema: ClassVar[str] = "ud-synthetic-preregistration-restriction/v1"

    source_digest: str
    scored_quantities: tuple[str, ...]
    omitted_quantities: tuple[str, ...]
    features: tuple[str, ...]
    omitted_features: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        require_sha256(self.source_digest, "source_digest")
        for name in (
            "scored_quantities",
            "omitted_quantities",
            "features",
            "omitted_features",
        ):
            values = require_text_tuple(getattr(self, name), name)
            self._normalise(**{name: values})

    @property
    def note(self) -> str:
        """The restriction in words."""

        def listed(names: Sequence[str]) -> str:
            return ", ".join(names) or "none"

        return (
            "The synthetic rung scores a restricted view of pre-registration "
            f"{self.source_digest}. Scored: {listed(self.scored_quantities)}. "
            "Registered but not produced by the model plant, hence not tested here: "
            f"{listed(self.omitted_quantities)}. Regression features used: "
            f"{listed(self.features)}; not observed: {listed(self.omitted_features)}."
        )


@dataclass(frozen=True)
class SyntheticValidationResult:
    """Outcome of one software-rung run.

    Attributes:
        scorecard: Scorecard of the synthetic rung.
        receipts: Prediction receipts by ``(subject_id, held_out_condition_id)``.
        scorecard_inputs: Exactly what was scored, for audit.
        study_digest: Identity of the synthetic study.
        protocol: Resolved rules the units were scored under.
        restriction: What was left out of the pre-registration.
        recovery: Per scored quantity, the root-mean-square difference between
            the predicted and the true change; empty when scoring was blocked.
    """

    scorecard: Scorecard
    receipts: Mapping[UnitKey, PredictionReceipt] = field(hash=False)
    scorecard_inputs: ScorecardInputs = field(hash=False)
    study_digest: str
    protocol: ScoringProtocol
    restriction: PreRegistrationRestriction
    recovery: Mapping[str, float] = field(hash=False)


def restrict_preregistration(
    preregistration: PreRegistration,
    outcomes: Sequence[str],
    features: Sequence[str],
) -> tuple[PreRegistration, PreRegistrationRestriction]:
    """Return the synthetic-rung view of a pre-registration and its record.

    A registered quantity the plant cannot produce would be scored as
    ``insufficient_data`` and make a pass impossible. It is left out of the view
    and named in the record instead. The view has its own ``protocol_id`` and
    digest and is always an unsigned draft, because nobody signed it; the
    synthetic rung needs no signature.

    Raises:
        PreRegistrationError: If the document's sign-off is invalid, or no
            registered quantity is produced.
    """
    preregistration.verify_pin()
    registered = preregistration.scored_quantities
    scored = tuple(name for name in registered if name in outcomes)
    if not scored:
        raise PreRegistrationError("the plant produces no pre-registered quantity")
    known_features = preregistration.kinematic_regression.features
    restriction = PreRegistrationRestriction(
        source_digest=preregistration.body_digest(),
        scored_quantities=scored,
        omitted_quantities=tuple(q for q in registered if q not in scored),
        features=tuple(f for f in known_features if f in features),
        omitted_features=tuple(f for f in known_features if f not in features),
    )
    basis = preregistration.paired_study.noise_ceiling_basis
    view = replace(
        preregistration,
        protocol_id=f"{preregistration.protocol_id}{_VIEW_SUFFIX}",
        status_note=restriction.note,
        scored_quantities=scored,
        plausible_ranges={q: preregistration.plausible_ranges[q] for q in scored},
        paired_study=replace(
            preregistration.paired_study,
            max_noise_sd={
                name: preregistration.paired_study.max_noise_sd[name] for name in scored
            },
            noise_ceiling_basis=basis.restricted(scored),
        ),
        thresholds={name: preregistration.thresholds[name] for name in scored},
        sign_off=SignOff(SignOffStatus.DRAFT, None, None, None),
    )
    return view, restriction


def _split_plan(design: SyntheticStudyDesign) -> SplitPlan:
    """Declare which conditions of each subject were calibrated and held out."""
    return declared_split(
        *(
            [cell_unit_id(subject, name) for subject in design.subjects for name in ids]
            for ids in (design.calibration_conditions, design.held_out_conditions)
        )
    )


def _known_noise(
    config: SyntheticValidationConfig, view: PreRegistration
) -> dict[str, float]:
    noise = config.design.noise_sd
    missing = [name for name in view.scored_quantities if name not in noise]
    if missing:
        raise ContractError(
            f"the design draws no {missing}, which the pre-registration scores and "
            "the model plant produces"
        )
    return dict(noise)


def _predict(
    config: SyntheticValidationConfig,
    study: SyntheticStudy,
    protocol: ScoringProtocol,
) -> dict[UnitKey, PredictionReceipt]:
    """Calibrate every subject and predict each held-out condition."""
    design = study.design
    noise = NoiseModel(
        design.held_out_shots,
        design.held_out_shots,
        {item.quantity: item.repeatability_sd for item in protocol.thresholds},
    )
    conditions = tuple(design.held_out_conditions)
    specs = [study.intervention(condition) for condition in conditions]
    receipts: dict[UnitKey, PredictionReceipt] = {}
    for index, subject in enumerate(design.subjects):
        estimate = calibrate_subject(
            config.model_plant,
            study.calibration_for(subject),
            design.calibration_conditions,
            config.calibration,
        )
        # A shared stream would give every subject the same Monte Carlo error in
        # its interval bounds, which the coverage gate assumes independent.
        stream = np.random.SeedSequence([config.prediction_seed, index])
        settings = PredictionSettings(
            n_samples=config.n_samples,
            seed=int(stream.generate_state(1)[0]),
            interval_level=protocol.interval_level,
            population=SYNTHETIC_POPULATION,
            noise_model=noise,
            prerequisites=config.prerequisites,
        )
        swept = predict_sweep(config.model_plant, estimate, specs, settings)
        for condition, receipt in zip(conditions, swept, strict=True):
            receipts[subject, condition] = receipt
    return receipts


def _fit_regressions(
    study: SyntheticStudy, protocol: ScoringProtocol, features: tuple[str, ...]
) -> dict[str, KinematicRegression]:
    """Fit the regression baseline on all subjects' calibration shots."""
    return {
        quantity: fit_kinematic_regression(
            [
                KinematicRecord(m, study.kinematics[m.measurement_id])
                for m in study.calibration
                if m.quantity == quantity
            ],
            features,
            protocol.ridge_lambda,
        )
        for quantity in protocol.scored_quantities
    }


def _regression_change(
    study: SyntheticStudy, key: UnitKey, quantity: str, model: KinematicRegression
) -> float:
    subject, condition = key
    # Calibration shots only: the held-out baseline mean is part of the
    # measured change, so using it here would show the baseline its answer.
    baseline = [
        m.value
        for m in study.calibration_for(subject)
        if (m.condition_id, m.quantity)
        == (study.design.baseline_condition_id, quantity)
    ]
    rows = [
        [shot[name] for name in model.feature_names]
        for shot in study.held_out_kinematics(subject, condition)
    ]
    return kinematic_regression_change(model, rows, statistics.fmean(baseline))


def score_receipt(
    study: SyntheticStudy,
    key: UnitKey,
    receipt: PredictionReceipt,
    protocol: ScoringProtocol,
    regressions: Mapping[str, KinematicRegression],
) -> tuple[ScoredUnit, ...]:
    """Pair one receipt with its held-out measurement, one unit per quantity.

    Args:
        study: Study with the held-out shots.
        key: ``(subject_id, held_out_condition_id)`` the receipt answers.
        receipt: Prediction for that unit.
        protocol: Resolved rules.
        regressions: Fitted regression baseline per scored quantity.

    Raises:
        ScoringRefusedError: If the receipt answers another intervention, or
            :class:`~.scoring.ScoredUnit` refuses it because it is blocked,
            answers a no-op, or lacks a predictive interval for a quantity.
    """
    subject, condition = key
    # A blocked receipt keeps its question, so it passes here and the unit refuses it.
    if receipt.intervention != study.intervention(condition):
        raise ScoringRefusedError(f"{key}: the receipt answers another intervention")
    return tuple(
        ScoredUnit(
            receipt=receipt,
            measured=study.held_out_change(subject, condition, quantity),
            cluster_id=subject,
            baseline_changes={
                NO_CHANGE: no_change_prediction(),
                KINEMATIC_REGRESSION: _regression_change(
                    study, key, quantity, regressions[quantity]
                ),
            },
        )
        for quantity in protocol.scored_quantities
    )


def _recovery(
    study: SyntheticStudy,
    receipts: Mapping[UnitKey, PredictionReceipt],
    quantities: Sequence[str],
) -> Mapping[str, float]:
    """Return the RMS difference of predicted and true changes per quantity."""
    squares: dict[str, list[float]] = {name: [] for name in quantities}
    for key, receipt in receipts.items():
        for change in receipt.changes:
            if change.quantity in squares:
                true = study.true_changes[(*key, change.quantity)]
                squares[change.quantity].append((change.change - true) ** 2)
    return MappingProxyType(
        {name: math.sqrt(statistics.fmean(values)) for name, values in squares.items()}
    )


def run_synthetic_validation(
    config: SyntheticValidationConfig,
) -> SyntheticValidationResult:
    """Generate, calibrate, predict and score one synthetic study.

    An open prerequisite of the model plant gives a ``blocked`` scorecard without
    numbers. Any other blocked receipt raises, because scoring only the remaining
    units would hide the ones the model could not answer.

    Args:
        config: Plants, design, pre-registration and settings.

    Raises:
        PredictionValidationError: If any component refuses its inputs, for
            example a fit that does not identify a subject.
    """
    model = config.model_plant
    view, restriction = restrict_preregistration(
        config.preregistration, model.outcome_quantities, config.features
    )
    study = generate_synthetic_study(config.truth_plant, config.design)
    inputs = ScorecardInputs(
        preregistration=view,
        evidence_rung=EvidenceRung.SYNTHETIC,
        split=_split_plan(study.design),
        units=(),
        calibration=study.calibration,
        plant=model,
        population=SYNTHETIC_POPULATION,
        known_noise=_known_noise(config, view),
        prerequisites=config.prerequisites,
    )
    protocol = resolve_protocol(inputs)
    receipts = _predict(config, study, protocol)
    recovery: Mapping[str, float] = MappingProxyType({})
    if not open_prerequisites(inputs):
        regressions = _fit_regressions(study, protocol, restriction.features)
        units = tuple(
            unit
            for key, receipt in receipts.items()
            for unit in score_receipt(study, key, receipt, protocol, regressions)
        )
        inputs = replace(inputs, units=units)
        recovery = _recovery(study, receipts, protocol.scored_quantities)
    scorecard = build_scorecard(inputs)
    logger.info("synthetic rung verdict: %s", scorecard.verdict.value)
    return SyntheticValidationResult(
        scorecard=scorecard,
        receipts=MappingProxyType(receipts),
        scorecard_inputs=inputs,
        study_digest=study.digest(),
        protocol=protocol,
        restriction=restriction,
        recovery=recovery,
    )


def require_software_rung_passed(result: SyntheticValidationResult) -> None:
    """Refuse to continue to measured data unless the software rung passed.

    Raises:
        ScoringRefusedError: If the scorecard is not synthetic or its verdict is
            anything but ``passed``. The message names the blockers or gates.
    """
    scorecard = result.scorecard
    if scorecard.evidence_rung is not EvidenceRung.SYNTHETIC:
        raise ScoringRefusedError(
            f"rung {scorecard.evidence_rung.value} is not the software rung"
        )
    if scorecard.verdict is ScorecardVerdict.PASSED:
        return
    failed = [
        f"{item.quantity} failed {gate.name}"
        for item in scorecard.quantities
        for gate in item.gates
        if not gate.passed
    ]
    raise ScoringRefusedError(
        f"the software rung is {scorecard.verdict.value}, so measured data may not "
        f"be scored: {'; '.join((*scorecard.blockers, *failed))}"
    )


#: Invented per-shot spread with launch-monitor-like magnitudes, in SI units.
_REFERENCE_NOISE: Final[Mapping[str, float]] = MappingProxyType(
    {
        "club_speed": 0.5,
        "ball_speed": 0.8,
        "launch_angle": 0.015,
        "back_spin": 15.0,
        "carry_distance": 5.0,
    }
)
_REFERENCE_HAND_SPEED_NOISE_MPS: Final = 0.1
_REFERENCE_SUBJECTS: Final = 16
#: Range the invented subjects are drawn from, in ``SUBJECT_PARAMETERS`` order.
_REFERENCE_SUBJECT_LOW: Final = (8.0, 3.7, -0.02)
_REFERENCE_SUBJECT_HIGH: Final = (11.0, 4.3, 0.04)
_REFERENCE_CALIBRATION_SHOTS: Final = 40
_REFERENCE_HELD_OUT_SHOTS: Final = 10
_REFERENCE_SAMPLES: Final = 1000
#: Issue number and its successor, so that neither seed was picked for its result.
_REFERENCE_SEED: Final = 17181
_REFERENCE_PREDICTION_SEED: Final = 17182


def reference_synthetic_design(seed: int = _REFERENCE_SEED) -> SyntheticStudyDesign:
    """Return the default design of the software self-check.

    Sixteen invented subjects are each scored under two held-out clubs, which
    gives 32 units in 16 clusters; the committed pre-registration asks for 12
    units in 6 clusters. The 40 calibration shots per subject give 39 degrees of
    freedom per quantity, above the 30 a fit needs to estimate its own weights.
    Both clubs change length, head mass, shaft stiffness and loft together so
    that every outcome moves clearly more than its noise.

    Because the coverage gate has a false-alarm rate by construction, a correct
    model does not pass for every seed.

    Args:
        seed: Seed of the shot noise. The subjects do not depend on it.
    """
    subjects = np.random.default_rng(_REFERENCE_SEED).uniform(
        _REFERENCE_SUBJECT_LOW,
        _REFERENCE_SUBJECT_HIGH,
        (_REFERENCE_SUBJECTS, len(SUBJECT_PARAMETERS)),
    )
    return SyntheticStudyDesign(
        subjects={
            f"synthetic-{index:02d}": dict(zip(SUBJECT_PARAMETERS, row, strict=True))
            for index, row in enumerate(subjects.tolist(), start=1)
        },
        calibration_conditions={"reference": REFERENCE_CONDITION},
        baseline_condition_id="reference",
        held_out_conditions={
            "long_soft_high_loft": {
                "club_length_m": 1.22,
                "head_mass_kg": 0.19,
                "shaft_stiffness_scale": 0.7,
                "static_loft_rad": 0.23,
            },
            "longer_strong_loft": {
                "club_length_m": 1.25,
                "head_mass_kg": 0.205,
                "shaft_stiffness_scale": 1.3,
                "static_loft_rad": 0.13,
            },
        },
        calibration_shots=_REFERENCE_CALIBRATION_SHOTS,
        held_out_shots=_REFERENCE_HELD_OUT_SHOTS,
        noise_sd=_REFERENCE_NOISE,
        seed=seed,
        kinematic_noise_sd={HAND_SPEED_FEATURE: _REFERENCE_HAND_SPEED_NOISE_MPS},
    )


def reference_synthetic_config(
    preregistration: PreRegistration,
) -> SyntheticValidationConfig:
    """Return the software self-check: a manufactured truth and the same model.

    The fit starts away from every subject and estimates its weights from the
    calibration shots, as it would have to with measured data.

    The bounds declare the range the calibration design is checked over: its middle
    half, here 7.5 to 12.5 m/s, a gain of 3.25 to 5.75 and -0.075 to 0.075 rad. That
    holds the range the subjects are drawn from with a margin on every side. Much
    wider bounds would ask 40 shots to support subjects the study does not have.
    """
    return SyntheticValidationConfig(
        truth_plant=ManufacturedPlant(),
        model_plant=ManufacturedPlant(),
        design=reference_synthetic_design(),
        preregistration=preregistration,
        calibration=CalibrationSettings(
            initial_guess=dict(zip(SUBJECT_PARAMETERS, (7.0, 3.5, 0.0), strict=True)),
            bounds=dict(
                zip(
                    SUBJECT_PARAMETERS,
                    ((5.0, 15.0), (2.0, 7.0), (-0.15, 0.15)),
                    strict=True,
                )
            ),
        ),
        n_samples=_REFERENCE_SAMPLES,
        prediction_seed=_REFERENCE_PREDICTION_SEED,
    )


def software_rung_digest(preregistration: PreRegistration) -> str:
    """Run the software self-check of these rules and return its scorecard digest.

    A driver calls this before it examines a measured record. A pass is remembered per
    document; a failure is not, so the check runs and refuses again each time.

    Raises:
        PreRegistrationError: If the sign-off is invalid, or the manufactured plant
            produces none of the registered quantities.
        ScoringRefusedError: If the self-check did not pass.
    """
    return _software_rung(json.dumps(preregistration.to_dict(), sort_keys=True))


@lru_cache(maxsize=_REMEMBERED)
def _software_rung(document: str) -> str:
    """Run the self-check of a document given as text, which can be a cache key."""
    preregistration = PreRegistration.from_dict(json.loads(document))
    result = run_synthetic_validation(reference_synthetic_config(preregistration))
    require_software_rung_passed(result)
    return result.scorecard.digest()
