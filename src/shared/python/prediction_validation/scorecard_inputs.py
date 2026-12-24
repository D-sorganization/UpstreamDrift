"""What a scorecard may be built from, and every reason to refuse it (MPL-10).

Nothing that could relax a gate or unlock promotion is taken from the caller's
word. The signature comes from the pre-registration's own pin, the accuracy
threshold from calibration records, the split from a plan that is rebuilt or
pinned, the prediction from its receipt, and the open findings from the plant's
declared prerequisites. On the paired-study rung the planned targets, the clusters
and the noise come from the signed study plan, and the evidence use from the
unblinding record.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from src.shared.python.prediction_validation.baselines import REQUIRED_BASELINES
from src.shared.python.prediction_validation.errors import (
    ContractError,
    PredictionValidationError,
    PreRegistrationError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.measurement import (
    OutcomeMeasurement,
    measurement_set_digest,
)
from src.shared.python.prediction_validation.plant import PredictionPlant
from src.shared.python.prediction_validation.preregistration import PreRegistration
from src.shared.python.prediction_validation.prerequisites import (
    Prerequisite,
    blockers_for,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.repeat_blocks import (
    repeat_block_repeatability,
)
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
    SealedPredictions,
    UnblindingRecord,
)
from src.shared.python.prediction_validation.split import SplitPlan, verify_plan
from src.shared.python.prediction_validation.study_plan import (
    BLOCK_CLUSTER,
    StudyPlan,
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
    "open_prerequisites",
    "planned_units",
    "promotion_limits",
    "resolve_protocol",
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
        unblinding: Log entry of the reading the units come from; as ``plan``.
        seal: Predictions sealed before that reading, naming the plan, the
            rules and every receipt scored here; as ``plan``. The seal's
            calibration and held-out digests cover the records and kinematics
            of the driver, which :mod:`.paired_study` verifies before reading;
            this record binds the seal to the plan, the rules, the study and
            the receipts of the units.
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
    seal: SealedPredictions | None = None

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
        """Require the plan, the unblinding record and the seal on the paired rung."""
        for name, expected, value in (
            ("plan", StudyPlan, self.plan),
            ("unblinding", UnblindingRecord, self.unblinding),
            ("seal", SealedPredictions, self.seal),
        ):
            if value is not None and not isinstance(value, expected):
                raise ContractError(f"{name} must be a {expected.__name__} record")
        present = (
            isinstance(self.plan, StudyPlan),
            isinstance(self.unblinding, UnblindingRecord),
            isinstance(self.seal, SealedPredictions),
        )
        if self.is_paired and not all(present):
            raise ContractError(
                "the paired-study rung needs a study plan, an unblinding record "
                "and a seal"
            )
        if not self.is_paired and not present == (False, False, False):
            raise ContractError(
                "a study plan, an unblinding record and a seal belong to the "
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


def _listed(identifiers: Iterable[str]) -> str:
    names = sorted(set(identifiers))
    hidden = len(names) - _LISTED_IDS
    shown = ", ".join(names[:_LISTED_IDS])
    return f"{shown} and {hidden} more" if hidden > 0 else shown


def _repeatability(inputs: ScorecardInputs) -> Mapping[str, float]:
    """Return the shot noise the thresholds may use.

    Raises:
        PreRegistrationError: If known noise is missing on the synthetic rung or
            supplied on another.
        SplitLeakError: If a record is not calibration data by its own role and
            by the plan.
    """
    if inputs.is_synthetic != (inputs.known_noise is not None):
        raise PreRegistrationError(
            "known noise belongs to the synthetic rung and to no other; the rung is "
            f"{inputs.evidence_rung.value}"
        )
    calibration_ids = set(inputs.split.calibration_ids)
    foreign = [
        item.measurement_id
        for item in inputs.calibration
        if item.split_role is not SplitRole.CALIBRATION
        or (item.cell_id if inputs.is_declared_split else item.shot_id)
        not in calibration_ids
    ]
    if foreign:
        raise SplitLeakError(
            f"records outside the plan's calibration set: {_listed(foreign)}"
        )
    if inputs.known_noise is not None:
        return inputs.known_noise
    if inputs.plan is not None:
        rules = inputs.preregistration.paired_study
        return repeat_block_repeatability(
            inputs.calibration,
            inputs.plan.reference_shaft_id,
            rules.min_repeat_blocks,
        )
    return calibration_repeatability(inputs.calibration)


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
    rules = inputs.preregistration
    rules.verify_pin()
    return rules.resolve(
        inputs.evidence_rung,
        inputs.split.split_digest,
        _repeatability(inputs),
        smallest_reference_count=smallest_reference_count(inputs.calibration)
        if inputs.calibration
        else None,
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


def open_prerequisites(inputs: ScorecardInputs) -> tuple[str, ...]:
    """Return the unresolved audit findings on the plant's declared path."""
    required = inputs.plant.required_prerequisites
    found = blockers_for(required, inputs.prerequisites)
    if inputs.prerequisites is not None and not inputs.is_synthetic:
        found = (*found, *blockers_for(required))
    return tuple(dict.fromkeys(found))


def planned_units(inputs: ScorecardInputs) -> int | None:
    """Return the held-out targets per quantity, if a study plan states them."""
    return None if inputs.plan is None else inputs.plan.planned_units


def promotion_limits(inputs: ScorecardInputs) -> tuple[str, ...]:
    """Return why the evidence of a paired study cannot promote a claim.

    These do not stop scoring: the numbers are published, but the data was seen
    before, or a golfer or shaft the claim would name was never scored.
    """
    plan, unblinding = inputs.plan, inputs.unblinding
    if plan is None or unblinding is None:
        return ()
    limits = []
    if unblinding.evidence_use is not EvidenceUse.CONFIRMATORY:
        limits.append(
            "the held-out data was read before under another seal, so this result "
            "is exploratory"
        )
    if problems := _seal_problems(inputs):
        limits.append("; ".join(problems))
    for quantity in inputs.preregistration.scored_quantities:
        measured = [u.measured for u in inputs.units if u.quantity == quantity]
        cells = {(m.subject_id, m.intervention_condition_id) for m in measured}
        absent = [f"{g} on {s}" for g, s in plan.targets if (g, s) not in cells]
        if absent:
            limits.append(f"{quantity} has no scored unit for {_listed(absent)}")
    return tuple(limits)


def scoring_problems(
    inputs: ScorecardInputs, protocol: ScoringProtocol
) -> tuple[str, ...]:
    """Return every reason, other than open findings, not to score the units."""
    return (
        *protocol.scoring_blockers(),
        *_baseline_problems(protocol),
        *inputs.further_blockers,
        *_split_problems(inputs),
        *_provenance_problems(inputs),
        *_unit_problems(inputs, protocol),
        *_study_problems(inputs),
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
    if not wrong:
        return []
    kind = "measured data" if inputs.is_synthetic else "synthetic data"
    return [f"{kind} on the {inputs.evidence_rung.value} rung: {_listed(wrong)}"]


def _unit_problems(inputs: ScorecardInputs, protocol: ScoringProtocol) -> list[str]:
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
            lambda u: set(u.baseline_changes) != set(protocol.baselines),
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
            "repeatability and the measured shot counts give",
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
    registered = protocol.threshold_for(unit.quantity).repeatability_sd
    return counts == (measured.n_baseline, measured.n_intervention) and math.isclose(
        noise.repeatability_sd[unit.quantity],
        registered,
        rel_tol=CONSISTENCY_TOLERANCE,
    )


def _seal_problems(inputs: ScorecardInputs) -> list[str]:
    """Return why the given seal does not verify the units being scored."""
    seal, unblinding, plan = inputs.seal, inputs.unblinding, inputs.plan
    if seal is None or unblinding is None or plan is None:
        return ["no seal verifies the predictions scored here"]
    problems = []
    if unblinding.manifest_digest != seal.manifest_digest:
        problems.append("the unblinding record does not name the given seal")
    if not (unblinding.study_id == seal.study_id == plan.study_id):
        problems.append("the seal is for another study than the plan and the record")
    sealed = (seal.plan_digest, seal.preregistration_digest)
    if sealed != (plan.body_digest(), inputs.preregistration.body_digest()):
        problems.append("the seal was made for another plan or document")
    digest_set = set(seal.receipt_digests)
    unsealed = [
        unit.unit_id for unit in inputs.units if unit.receipt.digest() not in digest_set
    ]
    if unsealed:
        problems.append(
            f"units whose receipt is not the sealed one: {_listed(unsealed)}"
        )
    return problems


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
    problems = [*_seal_problems(inputs)]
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
