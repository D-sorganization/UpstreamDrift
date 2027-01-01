"""Rung-2 driver: what MultiSenseGolf can support, and nothing more (MPL-9/10).

The dataset has shot outcomes and body kinematics per swing, but no club
tracking and no equipment change. The model scorecard of this rung is therefore
always ``blocked`` and carries no number. What remains possible is comparing the
two baselines with each other. That comparison supports no claim; it states how
hard a future physics model would have to work.

**Scored unit.** The pre-registered unit is one held-out swing against its
participant's calibration mean. The "change" is a deviation from the
participant's usual shot, not the effect of an intervention.

**Regression.** Because the unit is a deviation from the participant's mean, the
regression is pooled over participants on features and outcomes from which each
participant's calibration mean was subtracted. Differences between golfers (a
fast golfer also hits far) then cannot pass for skill at predicting one golfer's
swing-to-swing change. Held-out swings are centred with the same calibration
means, never with their own.

**Order.** The rules and the split come first, because they need no dataset
content. The software self-check of the same pre-registration must then pass, or the
run stops before it looks at a content digest, a kinematic feature or an outcome.
Everything else that is decidable without held-out data follows: copies across
roles, the calibration records and the exclusions. Held-out kinematics are
loaded only once the pre-registration is signed and pinned and no prerequisite is
open. From them and the calibration fit every prediction is computed and sealed
under one digest, the reading is logged in the run directory, and only then is
the held-out outcome source called. A logged earlier reading under another
exclusion list or seal makes the result exploratory; see ``reading_log.py``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from src.shared.python.prediction_validation.baselines import (
    KINEMATIC_REGRESSION,
    NO_CHANGE,
    KinematicRegression,
    kinematic_regression_change,
    no_change_prediction,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PreRegistrationError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import (
    MIN_SHOTS_PER_CONDITION,
    OutcomeMeasurement,
    measurement_set_digest,
)
from src.shared.python.prediction_validation.open_data.identifiability import (
    physics_plant_blockers,
)
from src.shared.python.prediction_validation.open_data.kinematic_features import (
    FEATURE_NAMES,
    FEATURE_UNITS,
    PEAK_PROMINENCE_FRACTION,
    feature_matrix,
)
from src.shared.python.prediction_validation.open_data.manifest import (
    DatasetManifest,
    manifest_digest,
)
from src.shared.python.prediction_validation.open_data.outcomes import (
    NATURAL_CONDITION_ID,
)
from src.shared.python.prediction_validation.open_data.reading_log import (
    Reading,
    exclusion_digest,
    record_reading,
)
from src.shared.python.prediction_validation.open_data.rung2_records import (
    CAPTURE_NOT_ADMITTED,
    MISSING_QUANTITY,
    NO_OUTCOME_TRIMMING,
    TOO_FEW_CALIBRATION_VALUES,
    UNREGISTERED_SHOT,
    WHOLE_SWING_RULES,
    FeatureTable,
    HeldOutPrediction,
    HeldOutSwingChange,
    HeldOutSwingUnit,
    PredictionManifest,
    Rung2Inputs,
    Rung2Result,
)
from src.shared.python.prediction_validation.plausible_values import (
    REMEDY_OPEN_DATA,
    require_admitted,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.prerequisites import blockers_for
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import StageProvenance
from src.shared.python.prediction_validation.repeatability import (
    calibration_repeatability,
    smallest_reference_count,
)
from src.shared.python.prediction_validation.scorecard import (
    Scorecard,
    ScorecardInputs,
    build_scorecard,
)
from src.shared.python.prediction_validation.scoring import (
    BaselineBenchmark,
    benchmark_baselines,
    noise_floor,
)
from src.shared.python.prediction_validation.split import (
    assert_disjoint,
    assert_no_duplicate_content,
    verify_plan,
)
from src.shared.python.prediction_validation.synthetic_validation import (
    software_rung_digest,
)
from src.shared.python.prediction_validation.vocabulary import (
    EvidenceRung,
    SplitRole,
)

__all__ = ["SCORED_UNIT", "run_rung2"]

#: The unit and cluster this driver implements for the open-data rung.
SCORED_UNIT: Final = "held_out_swing_against_participant_calibration_mean"
_CLUSTER: Final = "subject"

_IMPLEMENTED_RULES: Final = {
    *WHOLE_SWING_RULES,
    MISSING_QUANTITY,
    NO_OUTCOME_TRIMMING,
    TOO_FEW_CALIBRATION_VALUES,
}

# The two sides of the comparison. They are labels, not equipment conditions:
# both sides were hit under the one natural condition.
_REFERENCE_SIDE: Final = f"{NATURAL_CONDITION_ID}:participant_calibration_mean"
_HELD_OUT_SIDE: Final = f"{NATURAL_CONDITION_ID}:held_out_swing"

_POPULATION: Final = "MultiSenseGolf participants under their one natural condition"
#: Centred values below this share of the raw column are rounding residue.
_RELATIVE_ROUNDING: Final = 1e-12
_LISTED: Final = 5


class _NoPhysicsPlant:
    """Names, on the scorecard, that no plant can be driven from this dataset.

    It carries the findings on the path of the data, so that the scorecard names
    the open ones as well.
    """

    plant_id: str = "no_physics_plant"
    plant_version: str = "not_applicable"
    subject_parameter_names: tuple[str, ...] = ()
    condition_parameter_names: tuple[str, ...] = ()
    outcome_quantities: tuple[str, ...] = ()
    nuisance_parameters: Mapping[str, tuple[float, float]] = MappingProxyType({})

    def __init__(self, required_prerequisites: tuple[str, ...]) -> None:
        """Take the audit findings the run depends on."""
        self.required_prerequisites = required_prerequisites

    def simulate(
        self, subject: Mapping[str, float], condition: Mapping[str, float]
    ) -> Mapping[str, float]:
        """Refuse: there is no plant."""
        raise ContractError("this dataset cannot drive a physics plant")

    def stage_provenance(self) -> tuple[StageProvenance, ...]:
        """Return no stage: nothing was computed."""
        return ()


@dataclass(frozen=True)
class _Admitted:
    """Records of one role after exclusions, limited to scored quantities."""

    records: tuple[OutcomeMeasurement, ...]
    digest: str
    n_missing: int

    def of(self, quantity: str) -> list[OutcomeMeasurement]:
        """Return the records of one quantity, ordered by measurement id."""
        chosen = [r for r in self.records if r.quantity == quantity]
        return sorted(chosen, key=lambda record: record.measurement_id)


@dataclass(frozen=True)
class _Reference:
    """Calibration mean of one participant for one quantity."""

    outcome: float
    features: NDArray[np.float64]
    n_swings: int


@dataclass(frozen=True)
class _QuantityFit:
    """Regression on centred data, with the means that centred it."""

    model: KinematicRegression
    references: Mapping[str, _Reference]


def _listed(names: Iterable[str]) -> str:
    ordered = sorted(names)
    more = len(ordered) - _LISTED
    return ", ".join(ordered[:_LISTED]) + (f" and {more} more" if more > 0 else "")


def _check_rules(inputs: Rung2Inputs) -> None:
    """Refuse any difference between this run and the pre-registered rules."""
    rules, plan = inputs.preregistration, inputs.split
    rules.verify_pin()
    rung = rules.rungs[EvidenceRung.OPEN_DATA.value]
    registered = (rung.split_mode, rules.split.held_out_fraction, rules.split.seed)
    actual = (plan.mode, plan.held_out_fraction, plan.seed)
    if actual != registered:
        raise PreRegistrationError(
            f"split settings {actual} differ from the pre-registered {registered}"
        )
    if rules.kinematic_regression.features != FEATURE_NAMES:
        raise PreRegistrationError(
            f"pre-registered features {rules.kinematic_regression.features} are not "
            f"the implemented {FEATURE_NAMES}"
        )
    units = dict(rules.kinematic_regression.feature_units)
    if units != FEATURE_UNITS:
        raise PreRegistrationError(
            f"pre-registered feature units {units} are not the implemented "
            f"{FEATURE_UNITS}"
        )
    prominence = rules.kinematic_regression.peak_prominence_fraction
    if prominence != PEAK_PROMINENCE_FRACTION:
        raise PreRegistrationError(
            f"pre-registered peak prominence {prominence} is not the implemented "
            f"{PEAK_PROMINENCE_FRACTION}"
        )
    if (rung.scored_unit, rung.cluster) != (SCORED_UNIT, _CLUSTER):
        raise PreRegistrationError(
            f"this driver scores {SCORED_UNIT!r} by {_CLUSTER!r}, not "
            f"{rung.scored_unit!r} by {rung.cluster!r}"
        )
    exclusions = {rule.id for rule in rules.exclusions}
    if exclusions != _IMPLEMENTED_RULES:
        raise PreRegistrationError(
            f"pre-registered exclusions {sorted(exclusions)} are not the "
            f"implemented {sorted(_IMPLEMENTED_RULES)}"
        )
    assert_disjoint(plan)
    verify_plan(plan, inputs.swings_by_participant)


def _check_separation(inputs: Rung2Inputs) -> None:
    """Refuse content that sits in both roles, by digest or by feature table."""
    plan = inputs.split
    assert_no_duplicate_content(plan, inputs.content_digest_by_swing)
    leaked = set(inputs.calibration_features) & set(plan.held_out_ids)
    if leaked:
        raise SplitLeakError(
            f"calibration_features holds held-out swings: {_listed(leaked)}"
        )


def _admitted_swings(inputs: Rung2Inputs, role: SplitRole) -> dict[str, str]:
    """Return ``swing -> participant`` of one role without excluded swings."""
    plan = inputs.split
    members = set(
        plan.calibration_ids if role is SplitRole.CALIBRATION else plan.held_out_ids
    )
    for rule in WHOLE_SWING_RULES:
        members -= inputs.excluded(rule)
    return {
        swing: participant
        for participant, swings in inputs.swings_by_participant.items()
        for swing in swings
        if swing in members
    }


def _check_source(record: OutcomeMeasurement, manifest: DatasetManifest) -> None:
    """Refuse a record that the dataset manifest does not cover."""
    if record.condition_id != NATURAL_CONDITION_ID:
        raise ContractError(f"{record.measurement_id} is not a MultiSenseGolf outcome")
    for name in ("dataset_id", "rights_status"):
        expected = getattr(manifest, name)
        if getattr(record, name) != expected:
            raise ContractError(
                f"{record.measurement_id}: {name} {getattr(record, name)!r} differs "
                f"from the manifest's {expected!r}"
            )


def _swing_of(record: OutcomeMeasurement) -> str:
    """Return the swing id of a ``<swing id>#<quantity>`` measurement id."""
    swing, _, quantity = record.measurement_id.rpartition("#")
    if not swing or quantity != record.quantity:
        raise ContractError(
            f"measurement id {record.measurement_id!r} is not "
            f"'<swing id>#{record.quantity}'"
        )
    return swing


def _admit(
    inputs: Rung2Inputs, role: SplitRole, records: Iterable[OutcomeMeasurement]
) -> _Admitted:
    """Check every record of one role against the plan and apply exclusions.

    Raises:
        SplitLeakError: If a record has the other role, by its own label or by
            the split plan.
        ContractError: If a record is repeated, contradicts a declared exclusion
            or is not covered by the dataset manifest, a value lies outside its
            registered plausible range, or an admitted swing has no record at all.
    """
    plan = inputs.split
    calibration = role is SplitRole.CALIBRATION
    own = set(plan.calibration_ids if calibration else plan.held_out_ids)
    other = set(plan.held_out_ids if calibration else plan.calibration_ids)
    expected = _admitted_swings(inputs, role)
    unregistered = inputs.excluded(UNREGISTERED_SHOT)
    files = {entry.sha256 for entry in inputs.manifest.files}
    kept: list[OutcomeMeasurement] = []
    seen: set[str] = set()
    for record in records:
        swing = _swing_of(record)
        _check_source(record, inputs.manifest)
        if record.source_sha256 not in files:
            raise ContractError(
                f"{record.measurement_id}: its source file is not in the manifest"
            )
        if record.split_role is not role or swing in other:
            raise SplitLeakError(
                f"{record.measurement_id} does not belong to the {role.value} role"
            )
        if swing not in own:
            raise ContractError(f"swing {swing} is not part of the split plan")
        if swing in unregistered:
            raise ContractError(f"swing {swing} is declared unregistered but has data")
        if swing not in expected:
            continue
        if record.subject_id != expected[swing]:
            raise ContractError(f"swing {swing} is not by {record.subject_id}")
        seen.add(swing)
        kept.append(record)
    silent = set(expected) - seen
    if silent:
        # Dropping them quietly would be an exclusion nobody declared.
        raise ContractError(
            f"{role.value} swings without any record or declared exclusion: "
            f"{_listed(silent)}"
        )
    require_admitted(
        inputs.preregistration,
        ((f"swing {_swing_of(r)}", r.quantity, r.value) for r in kept),
        (),
        REMEDY_OPEN_DATA,
    )
    digest = measurement_set_digest(kept)
    quantities = inputs.preregistration.scored_quantities
    scored = tuple(record for record in kept if record.quantity in quantities)
    return _Admitted(
        records=scored,
        digest=digest,
        n_missing=len(expected) * len(quantities) - len(scored),
    )


def _centred(rows: NDArray[np.float64], mean: NDArray[np.float64]) -> NDArray:
    """Subtract ``mean``, removing residue that standardising would amplify."""
    difference = rows - mean
    scale = np.maximum(np.abs(rows).max(axis=0), np.abs(mean))
    return np.where(np.abs(difference) <= _RELATIVE_ROUNDING * scale, 0.0, difference)


def _fit_quantity(
    records: Sequence[OutcomeMeasurement], inputs: Rung2Inputs
) -> _QuantityFit:
    """Fit the pooled within-participant regression on calibration records.

    A participant with too few calibration values for a mean is left out, as the
    pre-registered ``too_few_calibration_values`` rule says.

    The records already passed :func:`_admit`. ``fit_kinematic_regression`` is
    not used because it takes measurements, and a centred value is not one.
    """
    by_participant: dict[str, list[OutcomeMeasurement]] = defaultdict(list)
    for record in records:
        by_participant[record.subject_id].append(record)
    references: dict[str, _Reference] = {}
    rows: list[NDArray[np.float64]] = []
    outcomes: list[NDArray[np.float64]] = []
    for participant in sorted(by_participant):
        own = by_participant[participant]
        if len(own) < MIN_SHOTS_PER_CONDITION:
            continue
        features = feature_matrix(
            inputs.calibration_features, [_swing_of(r) for r in own]
        )
        values = np.array([record.value for record in own], dtype=np.float64)
        reference = _Reference(float(values.mean()), features.mean(axis=0), len(own))
        references[participant] = reference
        rows.append(_centred(features, reference.features))
        outcomes.append(values - reference.outcome)
    rule = inputs.preregistration.kinematic_regression
    model = KinematicRegression.fit(
        np.concatenate(rows),
        np.concatenate(outcomes),
        rule.ridge_lambda,
        FEATURE_NAMES,
    )
    return _QuantityFit(model, references)


def _unreferenced(calibration: _Admitted, inputs: Rung2Inputs) -> list[tuple[str, str]]:
    """Return ``(participant, quantity)`` pairs without a calibration mean.

    It is decided from calibration records alone, before held-out data is read.
    """
    participants = sorted(set(_admitted_swings(inputs, SplitRole.HELD_OUT).values()))
    pairs = []
    for quantity in inputs.preregistration.scored_quantities:
        counts = Counter(record.subject_id for record in calibration.of(quantity))
        pairs += [
            (name, quantity)
            for name in participants
            if counts[name] < MIN_SHOTS_PER_CONDITION
        ]
    return pairs


def _require_features(
    swings: Iterable[str], features: FeatureTable, rules: PreRegistration
) -> None:
    """Refuse an absent feature and a value outside its registered range."""
    admitted = sorted(swings)
    absent = set(admitted) - set(features)
    if absent:
        raise ContractError(
            "swings without kinematic features must be declared under "
            f"{CAPTURE_NOT_ADMITTED!r}: {_listed(absent)}"
        )
    named = ((f"swing {swing}", features[swing]) for swing in admitted)
    require_admitted(rules, (), named, REMEDY_OPEN_DATA)


def _fit_all(
    inputs: Rung2Inputs, protocol: ScoringProtocol, calibration: _Admitted
) -> dict[str, _QuantityFit]:
    """Fit every quantity on the calibration records."""
    _require_features(
        _admitted_swings(inputs, SplitRole.CALIBRATION),
        inputs.calibration_features,
        inputs.preregistration,
    )
    return {
        quantity: _fit_quantity(calibration.of(quantity), inputs)
        for quantity in protocol.scored_quantities
    }


def _predict_all(
    inputs: Rung2Inputs, fits: Mapping[str, _QuantityFit]
) -> dict[tuple[str, str], HeldOutPrediction]:
    """Load the held-out kinematics and predict every ``(swing, quantity)``.

    A participant without a calibration mean for a quantity gets no prediction
    for it, as the ``too_few_calibration_values`` rule says.
    """
    swings = _admitted_swings(inputs, SplitRole.HELD_OUT)
    table = inputs.load_held_out_features()
    _require_features(swings, table, inputs.preregistration)
    predictions: dict[tuple[str, str], HeldOutPrediction] = {}
    for swing, participant in swings.items():
        features = feature_matrix(table, [swing])
        for quantity, fit in fits.items():
            reference = fit.references.get(participant)
            if reference is None:
                continue
            # Centred on the calibration mean, never on held-out swings.
            deviation = _centred(features, reference.features)
            predictions[swing, quantity] = HeldOutPrediction(
                unit_id=swing,
                subject_id=participant,
                quantity=quantity,
                reference_mean=reference.outcome,
                n_reference=reference.n_swings,
                baseline_changes={
                    NO_CHANGE: no_change_prediction(),
                    # The model predicts a deviation, so the reference is zero.
                    KINEMATIC_REGRESSION: kinematic_regression_change(
                        fit.model, deviation, 0.0
                    ),
                },
            )
    return predictions


def _held_out_unit(
    record: OutcomeMeasurement,
    prediction: HeldOutPrediction,
    protocol: ScoringProtocol,
) -> HeldOutSwingUnit:
    """Confront one sealed prediction with the outcome of its swing."""
    threshold = protocol.threshold_for(record.quantity)
    return HeldOutSwingUnit(
        unit_id=prediction.unit_id,
        cluster_id=prediction.subject_id,
        measured=HeldOutSwingChange(
            unit_id=prediction.unit_id,
            subject_id=prediction.subject_id,
            quantity=record.quantity,
            baseline_condition_id=_REFERENCE_SIDE,
            intervention_condition_id=_HELD_OUT_SIDE,
            change=record.value - prediction.reference_mean,
            standard_error=threshold.change_noise_sd(prediction.n_reference, 1),
            n_baseline=prediction.n_reference,
            n_intervention=1,
            split_role=record.split_role,
            dataset_id=record.dataset_id,
            rights_status=record.rights_status,
        ),
        baseline_changes=prediction.baseline_changes,
    )


@dataclass(frozen=True)
class _Comparison:
    """What the held-out data was used for."""

    seal: PredictionManifest
    held_out: _Admitted
    benchmarks: tuple[BaselineBenchmark, ...]
    noise_floors: Mapping[str, float]
    refusals: Mapping[str, str]
    earlier_other_readings: int


def _compare(
    inputs: Rung2Inputs, protocol: ScoringProtocol, calibration: _Admitted
) -> _Comparison:
    """Predict, seal, and only then read the held-out outcomes and compare.

    A quantity with too few units is refused by name; a leak stops the run.
    """
    predictions = _predict_all(inputs, _fit_all(inputs, protocol, calibration))
    seal = PredictionManifest(
        preregistration_digest=protocol.preregistration_digest,
        split_digest=protocol.split_digest,
        calibration_digest=calibration.digest,
        prediction_digests=tuple(item.digest() for item in predictions.values()),
    )
    reading = Reading(
        manifest_digest=manifest_digest(inputs.manifest),
        exclusion_digest=exclusion_digest(inputs.declared_exclusions),
        seal_digest=seal.digest(),
    )
    # Logged first: from here on the caller may have seen the outcomes.
    others = record_reading(inputs.run_directory, reading)
    held_out = _admit(inputs, SplitRole.HELD_OUT, inputs.load_held_out(seal))
    benchmarks: list[BaselineBenchmark] = []
    floors: dict[str, float] = {}
    refusals: dict[str, str] = {}
    calibration_ids = frozenset(inputs.split.calibration_ids)
    for quantity in protocol.scored_quantities:
        units = [
            _held_out_unit(record, predictions[_swing_of(record), quantity], protocol)
            for record in held_out.of(quantity)
            if (_swing_of(record), quantity) in predictions
        ]
        if not units:
            refusals[quantity] = "no held-out swing can be compared for this quantity"
            continue
        try:
            benchmarks.append(
                benchmark_baselines(units, protocol.gates, calibration_ids)
            )
        except ScoringRefusedError as exc:
            refusals[quantity] = str(exc)
            continue
        floors[quantity] = noise_floor(units, protocol.threshold_for(quantity))
    return _Comparison(seal, held_out, tuple(benchmarks), floors, refusals, others)


def _model_scorecard(inputs: Rung2Inputs, calibration: _Admitted) -> Scorecard:
    """Return the blocked scorecard of the physics model that cannot be run.

    No unit is supplied because no model prediction exists, so the scorecard also
    reports that there is nothing to score.
    """
    return build_scorecard(
        ScorecardInputs(
            preregistration=inputs.preregistration,
            evidence_rung=EvidenceRung.OPEN_DATA,
            split=inputs.split,
            units=(),
            calibration=calibration.records,
            plant=_NoPhysicsPlant(inputs.required_prerequisites),
            population=_POPULATION,
            unit_ids_by_subject=inputs.swings_by_participant,
            further_blockers=physics_plant_blockers(),
        )
    )


def _swing_counts(inputs: Rung2Inputs, role: SplitRole) -> dict[str, int]:
    counts = Counter(_admitted_swings(inputs, role).values())
    return {name: counts[name] for name in sorted(inputs.swings_by_participant)}


def run_rung2(inputs: Rung2Inputs) -> Rung2Result:
    """Run rung 2 in its fixed order, refusing at the first broken rule.

    Args:
        inputs: Rules, split, record and feature sources, dataset manifest.

    Returns:
        A result whose model scorecard is blocked. The baselines are compared
        only under a signed and pinned pre-registration without an open
        prerequisite; otherwise neither held-out source is called.

    Raises:
        PreRegistrationError: If the sign-off is invalid, or the split, features,
            unit or exclusions differ from the pre-registration, or the self-check
            can test none of its quantities.
        ScoringRefusedError: If the software self-check of the pre-registration did
            not pass; no source has then been called. Also if the log of earlier
            readings cannot be read.
        SplitLeakError: If calibration and held-out data mix, a swing's content
            sits in both roles, or a swing has no content digest.
        ContractError: If records or features are missing, malformed or not
            covered by the dataset manifest.
    """
    _check_rules(inputs)
    software_rung_digest(inputs.preregistration)
    _check_separation(inputs)
    calibration = _admit(inputs, SplitRole.CALIBRATION, inputs.load_calibration())
    protocol = inputs.preregistration.resolve(
        EvidenceRung.OPEN_DATA,
        inputs.split.split_digest,
        calibration_repeatability(calibration.records),
        smallest_reference_count=smallest_reference_count(calibration.records),
    )
    blockers = (
        *protocol.scoring_blockers(),
        *blockers_for(inputs.required_prerequisites),
    )
    compared = None if blockers else _compare(inputs, protocol, calibration)
    missing = calibration.n_missing
    if compared is not None:
        missing += compared.held_out.n_missing
    return Rung2Result(
        model_scorecard=_model_scorecard(inputs, calibration),
        baseline_benchmark=None if compared is None else compared.benchmarks,
        benchmark_refusals={} if compared is None else compared.refusals,
        noise_floors={} if compared is None else compared.noise_floors,
        held_out_blockers=blockers,
        sealed_predictions=None if compared is None else compared.seal,
        protocol=protocol,
        calibration_swings=_swing_counts(inputs, SplitRole.CALIBRATION),
        held_out_swings=_swing_counts(inputs, SplitRole.HELD_OUT),
        excluded_shots={
            MISSING_QUANTITY: missing,
            UNREGISTERED_SHOT: len(inputs.excluded(UNREGISTERED_SHOT)),
            CAPTURE_NOT_ADMITTED: len(inputs.excluded(CAPTURE_NOT_ADMITTED)),
            NO_OUTCOME_TRIMMING: 0,
            TOO_FEW_CALIBRATION_VALUES: len(_unreferenced(calibration, inputs)),
        },
        preregistration_digest=protocol.preregistration_digest,
        split_digest=inputs.split.split_digest,
        manifest_digest=manifest_digest(inputs.manifest),
        calibration_digest=calibration.digest,
        held_out_digest=None if compared is None else compared.held_out.digest,
        exclusion_digest=exclusion_digest(inputs.declared_exclusions),
        earlier_other_readings=(
            0 if compared is None else compared.earlier_other_readings
        ),
    )
