"""What a scorecard may be built from, and every reason to refuse it (MPL-10).

Nothing that could relax a gate or unlock promotion is taken from the caller's
word. The signature comes from the pre-registration's own pin, the accuracy
threshold from calibration records, the split from a plan that is rebuilt or
pinned, the prediction from its receipt, and the open findings from the readiness
ledger, to which a plant's own list can only add. On the paired-study rung the
planned targets, the clusters and the noise come from the signed study plan, and
:mod:`~.study_evidence` derives everything else again from the sealed records, the
sealed baselines and the unblinding log on disk.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from dataclasses import dataclass, replace
from typing import Final

from src.shared.python.prediction_validation.baselines import REQUIRED_BASELINES
from src.shared.python.prediction_validation.canonical import (
    json_copy,
    rebuilt,
    require_exact,
)
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    PreRegistrationError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import (
    MeasuredChange,
    OutcomeMeasurement,
    measurement_set_digest,
)
from src.shared.python.prediction_validation.noise_basis import (
    joined_reasons,
    noise_blockers,
)
from src.shared.python.prediction_validation.plant import (
    PredictionPlant,
    plant_identity,
)
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.prerequisites import (
    Prerequisite,
    blockers_for,
    path_blockers,
    plant_blockers,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.repeatability import (
    calibration_repeatability,
    smallest_reference_count,
)
from src.shared.python.prediction_validation.scoring import (
    CONSISTENCY_TOLERANCE,
    ScoredUnit,
    duplicate_unit_ids,
    leaked_unit_ids,
)
from src.shared.python.prediction_validation.sealing import (
    EvidenceUse,
    UnblindingRecord,
)
from src.shared.python.prediction_validation.split import SplitPlan, verify_plan
from src.shared.python.prediction_validation.study_evidence import (
    StudyEvidence,
    calibration_measurements,
    derive_units,
    evidence_problems,
    ledger_digest,
    rebuilt_evidence,
    stage_models,
)
from src.shared.python.prediction_validation.study_baseline import (
    constant_features,
    unusable_features,
)
from src.shared.python.prediction_validation.study_noise import study_noise
from src.shared.python.prediction_validation.study_plan import (
    BLOCK_CLUSTER,
    StudyPlan,
)
from src.shared.python.prediction_validation.study_records import (
    is_open_dataset,
    listed,
)
from src.shared.python.prediction_validation.vocabulary import (
    ADMITTED_ADAPTATION_ASSUMPTIONS,
    EvidenceRung,
    SplitMode,
    SplitRole,
    is_synthetic_dataset,
    record_digest,
    require_enum,
    require_records,
    require_text,
    require_text_tuple,
)

__all__ = [
    "SUBJECT_CLUSTER",
    "ScorecardInputs",
    "data_digest",
    "judged_by",
    "open_prerequisites",
    "physical_blockers",
    "planned_units",
    "promotion_limits",
    "quantity_blockers",
    "quantity_limits",
    "rebuilt_inputs",
    "resolve_protocol",
    "resolve_rules",
    "scoring_problems",
]

#: Registered cluster rule under which every subject is one cluster.
SUBJECT_CLUSTER: Final = "subject"
_LISTED_IDS: Final = 5


@dataclass(frozen=True, kw_only=True)
class ScorecardInputs:
    """Everything one scoring run may use.

    Attributes:
        preregistration: The rules, with their sign-off block.
        evidence_rung: Rung the units belong to.
        split: Plan that says which units were held out.
        units: Held-out units, each with its receipt.
        calibration: Calibration measurements; the accuracy thresholds are
            derived from their spread.
        plant: Plant behind the receipts.
        population: Who or what the units represent.
        known_noise: Shot noise a manufactured study was generated with. Needed
            on the synthetic rung and refused on every other.
        unit_ids_by_subject: Units a hash split was built from; it is rebuilt
            from them. Not needed for a declared split.
        prerequisites: Audit ledger; ``None`` reads the committed one. On a
            measured rung the committed ledger applies as well, so another
            ledger can add a blocker there but not remove one.
        further_blockers: Reasons the caller knows of that forbid scoring.
        plan: Signed study plan. Needed on the paired-study rung and refused on
            every other.
        unblinding: Log entry of the reading the units come from; as ``plan``. It
            counts only if the log on disk holds it.
        evidence: Sealed inputs, seal, receipts, held-out records and study
            directory that the units are checked against; as ``plan``.
    """

    preregistration: PreRegistration
    evidence_rung: EvidenceRung
    split: SplitPlan
    units: tuple[ScoredUnit, ...]
    calibration: tuple[OutcomeMeasurement, ...]
    plant: PredictionPlant
    population: str
    known_noise: Mapping[str, float] | None = None
    unit_ids_by_subject: Mapping[str, Sequence[str]] | None = None
    prerequisites: tuple[Prerequisite, ...] | None = None
    further_blockers: tuple[str, ...] = ()
    plan: StudyPlan | None = None
    unblinding: UnblindingRecord | None = None
    evidence: StudyEvidence | None = None

    def __post_init__(self) -> None:
        """Validate types; scientific checks belong to the functions below."""
        for name, expected in (
            ("preregistration", PreRegistration),
            ("split", SplitPlan),
            ("plant", PredictionPlant),
        ):
            if not isinstance(getattr(self, name), expected):
                raise ContractError(f"{name} must be a {expected.__name__}")
        self._check_study_fields()
        require_text(self.population, "population")
        checked = {
            "evidence_rung": require_enum(
                EvidenceRung, self.evidence_rung, "evidence_rung"
            ),
            "units": require_records(self.units, ScoredUnit, "units"),
            "calibration": require_records(
                self.calibration, OutcomeMeasurement, "calibration"
            ),
            "further_blockers": require_text_tuple(
                self.further_blockers, "further_blockers"
            ),
        }
        for name, value in checked.items():
            object.__setattr__(self, name, value)

    def _check_study_fields(self) -> None:
        """Require the plan, the log entry and the evidence on the paired rung only."""
        present = (
            isinstance(self.plan, StudyPlan),
            isinstance(self.unblinding, UnblindingRecord),
            isinstance(self.evidence, StudyEvidence),
        )
        if self.is_paired and not all(present):
            raise ContractError(
                "the paired-study rung needs a study plan, an unblinding record and "
                "the study evidence"
            )
        given = (self.plan, self.unblinding, self.evidence)
        if not self.is_paired and given != (None, None, None):
            raise ContractError(
                "a study plan, an unblinding record and study evidence belong to the "
                "paired rung only"
            )

    @property
    def is_paired(self) -> bool:
        """Whether this run is on the paired-study rung."""
        return self.evidence_rung == EvidenceRung.PAIRED_STUDY

    @property
    def is_synthetic(self) -> bool:
        """Whether this run is on the synthetic rung."""
        return self.evidence_rung is EvidenceRung.SYNTHETIC

    @property
    def is_declared_split(self) -> bool:
        """Whether the split membership is declared by the study design."""
        return self.split.mode is SplitMode.DECLARED_BY_DESIGN


def rebuilt_inputs(inputs: ScorecardInputs) -> ScorecardInputs:
    """Return ``inputs`` with every record rebuilt from its document.

    See :mod:`~.canonical`. The plant is the caller's code and stays as it is.

    Raises:
        ContractError: If a record has another type than the library's.
    """
    require_exact(inputs, ScorecardInputs, "scorecard inputs")
    receipts: dict[int, PredictionReceipt] = {}
    units = []
    for unit in inputs.units:
        require_exact(unit, ScoredUnit, "scored unit")
        # Many units share one receipt object, and reading one takes a while.
        key = id(unit.receipt)
        if key not in receipts:
            receipts[key] = rebuilt(unit.receipt, PredictionReceipt)
        units.append(
            ScoredUnit(
                receipt=receipts[key],
                measured=rebuilt(unit.measured, MeasuredChange),
                cluster_id=json_copy(unit.cluster_id, "cluster_id"),
                baseline_changes=json_copy(
                    dict(unit.baseline_changes), "baseline_changes"
                ),
            )
        )
    plan, reading, evidence = inputs.plan, inputs.unblinding, inputs.evidence
    return replace(
        inputs,
        preregistration=rebuilt(inputs.preregistration, PreRegistration),
        split=rebuilt(inputs.split, SplitPlan),
        units=tuple(units),
        calibration=tuple(rebuilt(m, OutcomeMeasurement) for m in inputs.calibration),
        population=json_copy(inputs.population, "population"),
        plan=None if plan is None else rebuilt(plan, StudyPlan),
        unblinding=None if reading is None else rebuilt(reading, UnblindingRecord),
        evidence=None if evidence is None else rebuilt_evidence(evidence),
    )


def judged_by(inputs: ScorecardInputs) -> str | None:
    """Return the digest of what the ledger says, which synthetic runs ignore."""
    return None if inputs.is_synthetic else ledger_digest(inputs.plant)


def _listed(identifiers: Iterable[str]) -> str:
    names = sorted(set(identifiers))
    hidden = len(names) - _LISTED_IDS
    shown = ", ".join(names[:_LISTED_IDS])
    return f"{shown} and {hidden} more" if hidden > 0 else shown


def _check_calibration_ids(
    split: SplitPlan, calibration: tuple[OutcomeMeasurement, ...]
) -> None:
    """Refuse a record that is not calibration data by its role and by the split."""
    declared = split.mode is SplitMode.DECLARED_BY_DESIGN
    calibration_ids = set(split.calibration_ids)
    foreign = [
        item.measurement_id
        for item in calibration
        if item.split_role is not SplitRole.CALIBRATION
        or (item.cell_id if declared else item.shot_id) not in calibration_ids
    ]
    if foreign:
        raise SplitLeakError(
            f"records outside the plan's calibration set: {_listed(foreign)}"
        )


def resolve_protocol(inputs: ScorecardInputs) -> ScoringProtocol:
    """Resolve the pre-registered rules for this run.

    ``signed`` is true only if the document's pin verifies, and the thresholds
    come from the calibration records.

    Raises:
        PreRegistrationError: If the sign-off block is invalid, a repeatability
            is missing, or known noise is used off the synthetic rung.
        SplitLeakError: If a calibration record is not calibration data.
        ContractError: If the rules cannot be resolved.
    """
    if inputs.is_synthetic != (inputs.known_noise is not None):
        raise PreRegistrationError(
            "known noise belongs to the synthetic rung and to no other; the rung is "
            f"{inputs.evidence_rung.value}"
        )
    return resolve_rules(
        inputs.preregistration,
        inputs.evidence_rung,
        inputs.split,
        _noise_records(inputs),
        plan=inputs.plan,
        known_noise=inputs.known_noise,
    )


def _noise_records(inputs: ScorecardInputs) -> tuple[OutcomeMeasurement, ...]:
    """Return the calibration records that the noise is estimated from.

    With evidence for the same plan these are the sealed ones. Records that a caller
    edited then set no limit and cannot stop the estimate; the evidence check names
    them. It also names sealed records that are invalid, so these do not raise here.
    """
    _check_calibration_ids(inputs.split, inputs.calibration)
    evidence, plan = inputs.evidence, inputs.plan
    if evidence is None or plan is None:
        return inputs.calibration
    study = evidence.study
    if study.plan.body_digest() != plan.body_digest():
        return inputs.calibration
    try:
        return calibration_measurements(study)
    except PredictionValidationError:
        return inputs.calibration


def resolve_rules(
    rules: PreRegistration,
    evidence_rung: EvidenceRung,
    split: SplitPlan,
    calibration: tuple[OutcomeMeasurement, ...],
    *,
    plan: StudyPlan | None = None,
    known_noise: Mapping[str, float] | None = None,
) -> ScoringProtocol:
    """Resolve pre-registered rules with the shot noise of calibration records.

    Args:
        rules: Pre-registration; its pin must verify.
        evidence_rung: Rung to resolve.
        split: Plan that says which records are calibration data.
        calibration: Calibration records.
        plan: Study plan of a paired study, whose repeat blocks give the noise and
            its degrees of freedom.
        known_noise: Noise of a generated study, instead of an estimate.

    Raises:
        PreRegistrationError: If the sign-off block is invalid or a repeatability
            is missing.
        SplitLeakError: If a calibration record is not calibration data.
        ContractError: If the rules cannot be resolved.
    """
    rules.verify_pin()
    _check_calibration_ids(split, calibration)
    freedom: dict[str, int] | None = None
    if known_noise is not None:
        noise = known_noise
    elif plan is not None:
        minimum = rules.paired_study.min_null_change_degrees_of_freedom
        found = study_noise(plan, calibration, minimum)
        noise = {name: item.repeatability_sd for name, item in found.items()}
        freedom = {name: item.degrees_of_freedom for name, item in found.items()}
    else:
        noise = calibration_repeatability(calibration)
    return rules.resolve(
        evidence_rung,
        split.split_digest,
        noise,
        smallest_reference_count=smallest_reference_count(calibration)
        if calibration
        else None,
        degrees_of_freedom=freedom,
    )


def data_digest(inputs: ScorecardInputs) -> str:
    """Return the identity of the calibration records and the scored changes."""
    calibration = inputs.calibration
    return record_digest(
        {
            "calibration": measurement_set_digest(calibration) if calibration else None,
            "held_out": sorted(unit.measured.digest() for unit in inputs.units),
        }
    )


def physical_blockers(plant: PredictionPlant) -> tuple[str, ...]:
    """Return why the committed ledger forbids a physical claim from ``plant``."""
    declared = tuple(plant.required_prerequisites)
    return plant_blockers(plant.plant_id, declared, stage_models(plant))


def open_prerequisites(inputs: ScorecardInputs) -> tuple[str, ...]:
    """Return the unresolved audit findings on the plant's path.

    On a measured rung the committed ledger names the findings of the plant id and
    of every model its stages run, whatever the plant object declares. On the paired
    rung it must know the id and not refuse it.
    """
    plant = inputs.plant
    declared = tuple(plant.required_prerequisites)
    found = blockers_for(declared, inputs.prerequisites)
    if inputs.is_paired:
        found = (*found, *physical_blockers(plant))
    elif not inputs.is_synthetic:
        models = stage_models(plant)
        found = (*found, *path_blockers(plant.plant_id, declared, models))
    return tuple(dict.fromkeys(found))


def planned_units(inputs: ScorecardInputs) -> int | None:
    """Return the held-out targets per quantity, if a study plan states them."""
    return None if inputs.plan is None else inputs.plan.planned_units


def promotion_limits(inputs: ScorecardInputs) -> tuple[str, ...]:
    """Return why the evidence of a paired study cannot promote any claim.

    These do not stop scoring: the numbers are published, but the data was seen
    before.
    """
    unblinding = inputs.unblinding
    if unblinding is None or unblinding.evidence_use is EvidenceUse.CONFIRMATORY:
        return ()
    return (
        "the held-out data was read before under another seal, so this result "
        "is exploratory",
    )


def quantity_limits(inputs: ScorecardInputs) -> dict[str, str]:
    """Return why a paired study cannot promote the claim of single quantities.

    A claim names every golfer and held-out shaft of the plan, so one that was never
    scored stops it. The registered promotion rule says whether that also stops the
    claims of the other quantities.
    """
    plan = inputs.plan
    if plan is None:
        return {}
    limits = {}
    for quantity in inputs.preregistration.scored_quantities:
        measured = [u.measured for u in inputs.units if u.quantity == quantity]
        cells = {(m.subject_id, m.intervention_condition_id) for m in measured}
        absent = [f"{g} on {s}" for g, s in plan.targets if (g, s) not in cells]
        if absent:
            reason = f"{quantity} has no scored unit for {_listed(absent)}"
            limits[quantity] = reason
    return limits


def quantity_blockers(
    inputs: ScorecardInputs, protocol: ScoringProtocol
) -> dict[str, str]:
    """Return why single quantities of a paired study may not be scored at all.

    Unlike a quantity with a limit, such a quantity gets no number: its noise rests
    on too few of the planned repeat blocks or is above the registered ceiling, a
    registered kinematic feature could not be used, or a held-out visit lies outside
    the swings that its regression baseline was fitted on.

    Args:
        inputs: Inputs of the run.
        protocol: Resolved rules.
    """
    plan, evidence, rules = inputs.plan, inputs.evidence, inputs.preregistration
    if plan is None or evidence is None:
        return {}
    study = evidence.study
    limits = rules.paired_study
    try:
        far = derive_units(evidence, protocol).out_of_range
    except PredictionValidationError:
        return {}  # the whole study is refused, see scoring_problems
    distant = {
        quantity: (
            f"{quantity}: a kinematic feature lies more than the registered "
            f"{limits.max_feature_distance:g} standard deviations from the "
            "golfer's calibration swings, where the regression baseline says "
            f"nothing: {listed(visits)}"
        )
        for quantity, visits in far.items()
    }
    names = rules.kinematic_regression.features
    records = evidence.held_out
    scored = [m for m in records.measurements if m.shot_id not in plan.warm_up_ids]
    copied = constant_features(scored, records.kinematics, names)
    constant = {
        quantity: (
            f"{quantity}: the registered kinematic feature {', '.join(copied)} does not "
            "vary from shot to shot in the held-out data, so there is no regression "
            "baseline"
        )
        for quantity in (rules.scored_quantities if copied else ())
    }
    regressions = evidence.manifest.baseline_regressions
    return joined_reasons(
        noise_blockers(plan, _noise_records(inputs), study.data_manifest, rules),
        unusable_features(regressions),
        constant,
        distant,
    )


def scoring_problems(
    inputs: ScorecardInputs,
    protocol: ScoringProtocol,
    blocked: Mapping[str, str] = MappingProxyType({}),
) -> tuple[str, ...]:
    """Return every reason, other than open findings, not to score the units.

    Args:
        inputs: Inputs of the run.
        protocol: Resolved rules.
        blocked: Quantities that are not scored, see :func:`quantity_blockers`. Their
            units may lack the regression baseline.
    """
    return (
        *protocol.scoring_blockers(),
        *_baseline_problems(protocol),
        *inputs.further_blockers,
        *_split_problems(inputs),
        *_provenance_problems(inputs),
        *_unit_problems(inputs, protocol, blocked),
        *_study_problems(inputs),
        *_evidence_problems(inputs, protocol),
    )


def _baseline_problems(protocol: ScoringProtocol) -> list[str]:
    absent = [name for name in REQUIRED_BASELINES if name not in protocol.baselines]
    if absent:
        return [f"the protocol omits required baselines: {_listed(absent)}"]
    return []


def _split_problems(inputs: ScorecardInputs) -> list[str]:
    """Compare the plan with what the pre-registration says about the split."""
    plan, rules = inputs.split, inputs.preregistration
    rung = rules.rungs[inputs.evidence_rung.value]
    if plan.mode is not rung.split_mode:
        return [
            f"the split is {plan.mode.value}, the pre-registration says "
            f"{rung.split_mode.value}"
        ]
    if inputs.is_declared_split:
        if rung.split_digest is None and inputs.is_synthetic:
            return []
        if rung.split_digest is None:
            return ["the pre-registration does not pin the declared split plan"]
        if rung.split_digest != plan.split_digest:
            return ["the split plan is not the one the pre-registration pins"]
        return []
    registered = (rules.split.held_out_fraction, rules.split.seed)
    if (plan.held_out_fraction, plan.seed) != registered:
        return ["the split settings differ from the pre-registered ones"]
    if inputs.unit_ids_by_subject is None:
        return ["the units behind the hash split were not given, so it is unverified"]
    try:
        verify_plan(plan, inputs.unit_ids_by_subject)
    except PredictionValidationError as exc:
        return [f"the split plan cannot be rebuilt: {exc}"]
    return []


def _provenance_problems(inputs: ScorecardInputs) -> list[str]:
    """Keep generated and measured data apart, in units and in calibration."""
    records = [
        *((unit.unit_id, unit.measured.dataset_id) for unit in inputs.units),
        *((item.measurement_id, item.dataset_id) for item in inputs.calibration),
    ]
    wrong = [
        name
        for name, dataset in records
        if is_synthetic_dataset(dataset) is not inputs.is_synthetic
    ]
    kind = "measured data" if inputs.is_synthetic else "synthetic data"
    found = {kind: wrong}
    if inputs.is_paired:
        found["open data"] = [n for n, dataset in records if is_open_dataset(dataset)]
    rung = inputs.evidence_rung.value
    return [f"{k} on the {rung} rung: {_listed(v)}" for k, v in found.items() if v]


def _unit_problems(
    inputs: ScorecardInputs, protocol: ScoringProtocol, blocked: Mapping[str, str]
) -> list[str]:
    units = inputs.units
    problems = []
    if not inputs.calibration:
        problems.append("there are no calibration measurements")
    if not units:
        return [*problems, "there are no held-out units to score"]
    held_out = set(inputs.split.held_out_ids)
    plant = (inputs.plant.plant_id, inputs.plant.plant_version)
    subject_rule = protocol.cluster == SUBJECT_CLUSTER
    block_rule = protocol.cluster == BLOCK_CLUSTER
    checks = (
        ("units whose measurement is not held out", _not_held_out),
        (
            "units outside the held-out set of the split plan",
            lambda u: (
                (u.measured.cell_id if inputs.is_declared_split else u.measured.unit_id)
                not in held_out
            ),
        ),
        (
            "units with a quantity outside the protocol",
            lambda u: u.quantity not in protocol.scored_quantities,
        ),
        (
            "units whose baselines are not exactly the protocol's",
            lambda u: (
                u.quantity not in blocked
                and set(u.baseline_changes) != set(protocol.baselines)
            ),
        ),
        (
            "units with another interval level than the protocol",
            lambda u: u.interval_level != protocol.interval_level,
        ),
        ("units predicted by another plant", lambda u: u.plant != plant),
        (
            "units predicted for another population",
            lambda u: u.populations != {inputs.population},
        ),
        (
            "units whose adaptation assumption is not admitted",
            lambda u: u.adaptation_assumption not in ADMITTED_ADAPTATION_ASSUMPTIONS,
        ),
        (
            "units whose cluster is not their subject",
            lambda u: subject_rule and u.cluster_id != u.subject_id,
        ),
        (
            "units whose cluster is not the block of their shots",
            lambda u: block_rule and u.cluster_id != u.measured.block_id,
        ),
        (
            "units whose receipt has another noise model than the registered "
            "repeatability, its degrees of freedom and the measured shot counts give",
            lambda u: not _has_registered_noise(u, protocol),
        ),
    )
    findings = [
        (
            "split leak: units also used in calibration",
            leaked_unit_ids(units, frozenset(inputs.split.calibration_ids)),
        ),
        ("units counted more than once", duplicate_unit_ids(units)),
        *((text, [u.unit_id for u in units if broken(u)]) for text, broken in checks),
    ]
    return problems + [f"{text}: {_listed(ids)}" for text, ids in findings if ids]


def _not_held_out(unit: ScoredUnit) -> bool:
    return unit.measured.split_role is not SplitRole.HELD_OUT


def _has_registered_noise(unit: ScoredUnit, protocol: ScoringProtocol) -> bool:
    """Whether the receipt's interval was built for the noise it is judged by.

    A caller who declares more noise than there is gets intervals that cover
    everything, and the sharpness gate alone would have to notice.
    """
    if unit.quantity not in protocol.scored_quantities:
        return True  # reported as a quantity outside the protocol
    noise, measured = unit.receipt.noise_model, unit.measured
    if noise is None:
        return False
    counts = (noise.shots_baseline, noise.shots_intervention)
    registered = protocol.threshold_for(unit.quantity)
    freedom = (noise.degrees_of_freedom or {}).get(unit.quantity)
    return (
        counts == (measured.n_baseline, measured.n_intervention)
        and freedom == registered.degrees_of_freedom
        and math.isclose(
            noise.repeatability_sd[unit.quantity],
            registered.repeatability_sd,
            rel_tol=CONSISTENCY_TOLERANCE,
        )
    )


def _study_problems(inputs: ScorecardInputs) -> list[str]:
    """Compare a paired study with its signed plan and its unblinding record."""
    plan, unblinding = inputs.plan, inputs.unblinding
    if plan is None or unblinding is None:
        return []
    rules = inputs.preregistration
    try:
        plan.require_signed()
        plan.verify_against(rules)
    except PredictionValidationError as exc:
        return [str(exc)]
    problems = []
    if plan.split != inputs.split:
        problems.append("the split is not the one of the study plan")
    if inputs.population != plan.population:
        problems.append("the population is not the sample of the study plan")
    sealed = (unblinding.plan_digest, unblinding.preregistration_digest)
    if sealed != (plan.body_digest(), rules.body_digest()):
        problems.append("the unblinding record belongs to another plan or document")
    targets = {
        (block.golfer_id, block.block_id, plan.reference_shaft_id, shaft)
        for block in plan.scored_blocks
        for shaft in plan.held_out_shaft_ids
    }
    seen: set[tuple[object, ...]] = set()
    unplanned, repeated = [], []
    for unit in inputs.units:
        change = unit.measured
        target = (
            change.subject_id,
            change.block_id,
            change.baseline_condition_id,
            change.intervention_condition_id,
        )
        if target not in targets:
            unplanned.append(unit.unit_id)
        if (*target, change.quantity) in seen:
            repeated.append(unit.unit_id)
        seen.add((*target, change.quantity))
    if unplanned:
        problems.append(f"units the study plan does not have: {_listed(unplanned)}")
    if repeated:
        problems.append(f"planned targets scored twice: {_listed(repeated)}")
    return problems


def _evidence_problems(inputs: ScorecardInputs, protocol: ScoringProtocol) -> list[str]:
    """Check a paired study against its own sealed records and log."""
    evidence, unblinding, plan = inputs.evidence, inputs.unblinding, inputs.plan
    if evidence is None or unblinding is None or plan is None:
        return []
    study = evidence.study
    stated = {
        "study plan": (plan.body_digest(), study.plan.body_digest()),
        "pre-registration": (
            inputs.preregistration.body_digest(),
            study.preregistration.body_digest(),
        ),
        "plant": (plant_identity(inputs.plant), plant_identity(study.plant)),
    }
    other = [name for name, (given, sealed) in stated.items() if given != sealed]
    if other:
        return [f"the study evidence has another {', '.join(other)}"]
    return evidence_problems(
        evidence, unblinding, inputs.units, inputs.calibration, protocol
    )
