"""Scorecard: gates, verdict and tier decision (epic #17175, MPL-10 and MPL-13).

The order of checks is fixed and fails closed. A run with any blocker yields the
blockers and no number. A quantity with too few units or clusters yields only
its counts. Every other quantity is judged against limits that the
pre-registration fixed beforehand, and a failure keeps all its numbers.

Verdict, tier decision and claims are recomputed whenever a :class:`Scorecard` is
constructed, and each gate is compared with the metrics beside it. That catches
an edited document; it cannot catch a consistently invented one. A scorecard read
from disk is therefore for display only, and :func:`promote_receipt` builds its
own from the inputs.

The registered promotion rule says what one failed quantity costs: every claim, or
only its own. The overall verdict is ``failed`` in both cases.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Any, ClassVar, Final
from urllib.parse import quote

from src.shared.python.prediction_validation.canonical import rebuilt
from src.shared.python.prediction_validation.claim_record import ClaimRecord
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.protocol import (
    ALL_QUANTITIES,
    BONFERRONI,
    ScoringProtocol,
    require_coherent_promotion,
)
from src.shared.python.prediction_validation.receipt import (
    PredictionReceipt,
    PromotionEvidence,
)
from src.shared.python.prediction_validation.scorecard_gates import (
    ACCURACY,
    BEATS_PREFIX,
    INTERVAL_COVERAGE,
    INTERVAL_SHARPNESS,
    MIN_CLUSTERS,
    MIN_UNITS,
    MIN_YIELD,
    RATIO_UNIT,
    SHARE_UNIT,
    GateResult,
    QuantityResult,
)
from src.shared.python.prediction_validation.scorecard_inputs import (
    ScorecardInputs,
    data_digest,
    judged_by,
    open_prerequisites,
    planned_units,
    promotion_limits,
    quantity_blockers,
    quantity_limits,
    rebuilt_inputs,
    resolve_protocol,
    scoring_problems,
)
from src.shared.python.prediction_validation.scoring import (
    QuantityMetrics,
    ScoredUnit,
    compute_metrics,
)
from src.shared.python.prediction_validation.sealed_rules import RuleChange
from src.shared.python.prediction_validation.study_evidence import (
    logged_rule_changes,
)
from src.shared.python.prediction_validation.vocabulary import (
    PROMOTING_RUNGS,
    SCORED_QUANTITIES,
    AdaptationAssumption,
    ClaimTier,
    ContractRecord,
    EvidenceRung,
    PredictionStatus,
    ScorecardVerdict,
    is_synthetic_dataset,
    record_digest,
    require_enum,
    require_finite,
    require_records,
    require_sha256,
    require_text,
    require_text_tuple,
)

__all__ = [
    "GateResult",
    "QuantityResult",
    "Scorecard",
    "ScorecardInputs",
    "TierDecision",
    "build_scorecard",
    "decide_tier",
    "promote_receipt",
]

#: Default of an argument that maps quantities to something.
_NOTHING: Final[Mapping[str, Any]] = MappingProxyType({})
#: The only assumption a predicted receipt may carry in v1.
_CLAIM_ASSUMPTION: Final = AdaptationAssumption.FIXED_HAND_MOTION


@dataclass(frozen=True)
class TierDecision(ContractRecord):
    """Tier the evidence supports, with every reason against promotion."""

    tier: ClaimTier
    eligible_for_promotion: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate that tier, eligibility and reasons agree."""
        tier = require_enum(ClaimTier, self.tier, "tier")
        reasons = require_text_tuple(self.reasons, "reasons")
        eligible = tier is ClaimTier.VALIDATED
        if (
            tier is ClaimTier.VERIFIED
            or self.eligible_for_promotion is not eligible
            or eligible is bool(reasons)
        ):
            raise ContractError("tier, eligibility and reasons contradict each other")
        self._normalise(tier=tier, reasons=reasons)


def decide_tier(
    *,
    evidence_rung: EvidenceRung,
    signed: bool,
    open_prerequisites: Sequence[str],
    verdict: ScorecardVerdict,
    promotion_limits: Sequence[str] = (),
    promotion_rule: str = ALL_QUANTITIES,
    quantity_verdicts: Mapping[str, ScorecardVerdict] = _NOTHING,
    quantity_limits: Mapping[str, str] = _NOTHING,
) -> TierDecision:
    """Return the tier decision with every reason that applies.

    Only a signed paired study without open prerequisites, whose evidence has no
    limit such as data that was read before, is eligible for ``validated``. Under
    ``all_quantities`` every scored quantity must also have passed without a limit
    of its own; under ``each_quantity`` at least one must have, and only such
    quantities are promoted.

    Args:
        evidence_rung: Rung of the evidence.
        signed: Whether the pre-registration was signed and pinned.
        open_prerequisites: Unresolved findings.
        verdict: Overall verdict.
        promotion_limits: Limits that stop every claim.
        promotion_rule: Registered rule.
        quantity_verdicts: Verdict by quantity; used by ``each_quantity`` only.
        quantity_limits: Limits that stop the claim of one quantity, and the reasons
            of quantities that were not scored at all.
    """
    reasons: list[str] = []
    if evidence_rung not in PROMOTING_RUNGS:
        reasons.append(f"evidence rung {evidence_rung.value} can never promote a claim")
    if signed is not True:
        reasons.append("the pre-registration is not signed and pinned")
    if open_prerequisites:
        reasons.append(f"open prerequisites: {'; '.join(open_prerequisites)}")
    reasons += promotion_limits
    if promotion_rule == ALL_QUANTITIES:
        reasons += quantity_limits.values()
        if verdict is not ScorecardVerdict.PASSED:
            reasons.append(f"the overall verdict is {verdict.value}, not passed")
    elif not any(
        result is ScorecardVerdict.PASSED and name not in quantity_limits
        for name, result in quantity_verdicts.items()
    ):
        reasons += quantity_limits.values()
        reasons.append(
            f"no quantity passed without a limit; the overall verdict is "
            f"{verdict.value}"
        )
    return TierDecision(
        tier=ClaimTier.EXPERIMENTAL if reasons else ClaimTier.VALIDATED,
        eligible_for_promotion=not reasons,
        reasons=tuple(reasons),
    )


def _checked_reasons(value: object, name: str) -> Mapping[str, str]:
    """Return a read-only copy of a mapping from scored quantities to reasons."""
    if not isinstance(value, Mapping) or not set(value) <= set(SCORED_QUANTITIES):
        raise ContractError(f"{name} must map scored quantities to reasons")
    return MappingProxyType(
        {key: require_text(value[key], f"{name}[{key!r}]") for key in value}
    )


def _overall_verdict(
    blockers: Sequence[str],
    results: Sequence[QuantityResult],
    blocked_quantities: Mapping[str, str],
) -> ScorecardVerdict:
    if blockers:
        return ScorecardVerdict.BLOCKED
    if blocked_quantities:
        return ScorecardVerdict.FAILED
    verdicts = {result.verdict for result in results}
    if verdicts == {ScorecardVerdict.PASSED}:
        return ScorecardVerdict.PASSED
    if verdicts == {ScorecardVerdict.INSUFFICIENT_DATA}:
        return ScorecardVerdict.INSUFFICIENT_DATA
    return ScorecardVerdict.FAILED


@dataclass(frozen=True)
class Scorecard(ContractRecord):
    """Published result of scoring predictions against held-out measurements.

    Attributes:
        protocol_id: Pre-registered protocol.
        preregistration_digest: Body digest of the pre-registration.
        protocol_digest: Digest of the resolved rules that were applied.
        split_digest: Split plan the units come from.
        data_digest: Calibration records and scored changes.
        dataset_ids: Datasets those records come from.
        intervention_digests: Interventions that were scored; only receipts for
            these can be promoted.
        evidence_rung: Rung of the evidence.
        signed: Whether the pre-registration was signed and pinned.
        plant_id: Plant behind the predictions.
        plant_version: Version of that plant.
        population: Who or what the units represent.
        open_prerequisites: Unresolved findings; each one is also a blocker.
        blockers: Reasons nothing was scored.
        promotion_rule: Registered rule on what a failed quantity costs the others.
        promotion_limits: Reasons the evidence of a paired study cannot promote any
            claim although it was scored, for example exploratory use.
        quantity_limits: Reasons that concern the claim of one quantity. Under
            ``all_quantities`` each of them stops every claim.
        quantity_blockers: Why single quantities were not scored. They have no
            result, no number and no claim, and the overall verdict is not
            ``passed``. If it concerns all of them, the reasons are ``blockers``.
        plant_rules_digest: Digest of what the readiness ledger said about the plant
            and the findings on its path, status and evidence included; ``None`` on
            the synthetic rung, which does not ask it.
        rule_changes: What differs between the rules of this seal and those of earlier
            seals of the study, all after its calibration noise had been reported.
            They stop no claim; a reader has to judge them. ``None`` if the record of
            them could not be read, which only a blocked paired study may state.
        quantities: One result per scored quantity; empty when blocked.
        verdict: Overall verdict.
        tier_decision: Tier the evidence supports.
        supported_claims: One claim per result; empty when blocked.

    Raises:
        ContractError: If the verdict, decision or claims do not follow from the
            other fields.
    """

    schema: ClassVar[str] = "ud-prediction-scorecard/v1"

    protocol_id: str
    preregistration_digest: str
    protocol_digest: str
    split_digest: str
    data_digest: str
    dataset_ids: tuple[str, ...]
    intervention_digests: tuple[str, ...]
    evidence_rung: EvidenceRung
    signed: bool
    plant_id: str
    plant_version: str
    population: str
    open_prerequisites: tuple[str, ...]
    blockers: tuple[str, ...]
    promotion_rule: str
    promotion_limits: tuple[str, ...]
    quantity_limits: Mapping[str, str] = field(hash=False)
    quantity_blockers: Mapping[str, str] = field(hash=False)
    plant_rules_digest: str | None
    rule_changes: tuple[RuleChange, ...] | None
    quantities: tuple[QuantityResult, ...]
    verdict: ScorecardVerdict
    tier_decision: TierDecision
    supported_claims: tuple[ClaimRecord, ...]

    def __post_init__(self) -> None:
        """Validate the fields and recompute every conclusion."""
        for name in ("protocol_id", "plant_id", "plant_version", "population"):
            require_text(getattr(self, name), name)
        for name in (
            "preregistration_digest",
            "protocol_digest",
            "split_digest",
            "data_digest",
        ):
            require_sha256(getattr(self, name), name)
        if not isinstance(self.signed, bool):
            raise ContractError("signed must be a boolean")
        self._normalise(
            evidence_rung=require_enum(
                EvidenceRung, self.evidence_rung, "evidence_rung"
            ),
            open_prerequisites=require_text_tuple(
                self.open_prerequisites, "open_prerequisites"
            ),
            blockers=require_text_tuple(self.blockers, "blockers"),
            promotion_limits=require_text_tuple(
                self.promotion_limits, "promotion_limits"
            ),
            dataset_ids=require_text_tuple(self.dataset_ids, "dataset_ids"),
            intervention_digests=require_text_tuple(
                self.intervention_digests, "intervention_digests"
            ),
            rule_changes=self.rule_changes
            if self.rule_changes is None
            else require_records(self.rule_changes, RuleChange, "rule_changes"),
            quantities=require_records(self.quantities, QuantityResult, "quantities"),
            verdict=require_enum(ScorecardVerdict, self.verdict, "verdict"),
            supported_claims=require_records(
                self.supported_claims, ClaimRecord, "supported_claims"
            ),
        )
        for digest in self.intervention_digests:
            require_sha256(digest, "intervention_digests")
        # The families of a coherent document always admit Bonferroni.
        require_coherent_promotion(self.promotion_rule, BONFERRONI)
        for name in ("quantity_limits", "quantity_blockers"):
            self._normalise(**{name: _checked_reasons(getattr(self, name), name)})
        self._check_quantity_blockers()
        self._check_blocked_state()
        self._check_conclusions()

    def _check_quantity_blockers(self) -> None:
        """Keep a blocked quantity apart from the results, and name the ledger."""
        blocked = self.quantity_blockers
        if blocked and self.evidence_rung is not EvidenceRung.PAIRED_STUDY:
            raise ContractError("only a paired study blocks single quantities")
        if self.rule_changes != () and (
            self.evidence_rung is not EvidenceRung.PAIRED_STUDY
        ):
            raise ContractError("only a paired study is sealed under changed rules")
        if self.rule_changes is None and self.verdict is not ScorecardVerdict.BLOCKED:
            raise ContractError("without a record of rule changes nothing is scored")
        if blocked and self.verdict is ScorecardVerdict.BLOCKED:
            raise ContractError("a blocked scorecard states its reasons as blockers")
        if any(result.quantity in blocked for result in self.quantities):
            raise ContractError("a blocked quantity carries no result")
        synthetic = self.evidence_rung is EvidenceRung.SYNTHETIC
        if (self.plant_rules_digest is None) is not synthetic:
            raise ContractError(
                "measured rungs name the plant rules they were judged by"
            )
        if self.plant_rules_digest is not None:
            require_sha256(self.plant_rules_digest, "plant_rules_digest")

    @property
    def evidence_reference(self) -> str:
        """Name of this evidence on its claims: rules, plant and data.

        It is not the scorecard's own digest, because the claims are part of what
        that hashes.
        """
        return _evidence_reference(
            self.protocol_id,
            self.protocol_digest,
            (self.plant_id, self.plant_version),
            self.data_digest,
        )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            **values,
            "rule_changes": values["rule_changes"]
            if values["rule_changes"] is None
            else RuleChange._decode_many(values["rule_changes"], "rule_changes"),
            "quantities": QuantityResult._decode_many(
                values["quantities"], "quantities"
            ),
            "tier_decision": TierDecision.from_dict(values["tier_decision"]),
            "supported_claims": ClaimRecord._decode_many(
                values["supported_claims"], "supported_claims"
            ),
        }

    def _check_blocked_state(self) -> None:
        if self.verdict is ScorecardVerdict.BLOCKED:
            if not self.blockers:
                raise ContractError("a blocked scorecard needs at least one blocker")
            if self.quantities or self.supported_claims:
                raise ContractError("a blocked scorecard carries no result or claim")
            return
        if self.blockers or self.open_prerequisites:
            raise ContractError("a scorecard that was scored carries no blocker")
        if not self.signed and self.evidence_rung is not EvidenceRung.SYNTHETIC:
            raise ContractError("an unsigned protocol scores synthetic data only")
        names = [result.quantity for result in self.quantities]
        if not names or len(set(names)) != len(names):
            raise ContractError("a scorecard needs each scored quantity exactly once")
        paired = self.evidence_rung is EvidenceRung.PAIRED_STUDY
        if any((item.n_planned is None) is paired for item in self.quantities):
            raise ContractError("planned targets belong to exactly the paired rung")
        if not self.dataset_ids or not self.intervention_digests:
            raise ContractError("a scorecard names its datasets and interventions")
        synthetic = self.evidence_rung is EvidenceRung.SYNTHETIC
        if any(
            is_synthetic_dataset(name) is not synthetic for name in self.dataset_ids
        ):
            raise ContractError("generated and measured data are on the wrong rung")

    def _check_conclusions(self) -> None:
        single = self.quantity_blockers
        if self.verdict is not _overall_verdict(self.blockers, self.quantities, single):
            raise ContractError("the verdict contradicts the quantity results")
        decision = decide_tier(
            evidence_rung=self.evidence_rung,
            signed=self.signed,
            open_prerequisites=self.open_prerequisites,
            verdict=self.verdict,
            promotion_limits=self.promotion_limits,
            promotion_rule=self.promotion_rule,
            quantity_verdicts={q.quantity: q.verdict for q in self.quantities},
            quantity_limits={**self.quantity_limits, **single},
        )
        if self.tier_decision != decision:
            raise ContractError("the tier decision contradicts the evidence")
        claims = _supported_claims(
            self.quantities,
            decision,
            self.population,
            self.evidence_reference,
            self.quantity_limits,
        )
        if self.supported_claims != claims:
            raise ContractError("the supported claims contradict the evidence")


def _evidence_reference(
    protocol_id: str, protocol_digest: str, plant: tuple[str, str], data: str
) -> str:
    parts = (protocol_id, protocol_digest, *plant, data)
    return ":".join(("prediction-scorecard", *(quote(p, safe="/") for p in parts)))


def _supported_claims(
    results: Sequence[QuantityResult],
    decision: TierDecision,
    population: str,
    reference: str,
    limits: Mapping[str, str],
) -> tuple[ClaimRecord, ...]:
    claims = []
    for result in results:
        validated = (
            decision.eligible_for_promotion
            and result.verdict is ScorecardVerdict.PASSED
            and result.quantity not in limits
        )
        tolerance = (
            require_finite(result.gate(ACCURACY).threshold, "accuracy threshold")
            if validated
            else None
        )
        claims.append(
            ClaimRecord(
                tier=ClaimTier.VALIDATED if validated else ClaimTier.EXPERIMENTAL,
                quantity=result.quantity,
                population=population,
                tolerance=tolerance,
                tolerance_unit=result.unit if validated else None,
                evidence_reference=reference if validated else None,
                adaptation_assumption=_CLAIM_ASSUMPTION,
            )
        )
    return tuple(claims)


def _sample_size_gates(
    n_units: int, n_clusters: int, n_planned: int | None, protocol: ScoringProtocol
) -> tuple[GateResult, ...]:
    limits = protocol.gates
    gates = (
        GateResult.judge(
            MIN_UNITS,
            limits.min_units,
            n_units,
            "units",
            "enough held-out units are needed to judge the quantity",
        ),
        GateResult.judge(
            MIN_CLUSTERS,
            limits.min_clusters,
            n_clusters,
            "clusters",
            "enough independent clusters are needed to judge the quantity",
        ),
    )
    if n_planned is None:
        return gates
    achieved = GateResult.judge(
        MIN_YIELD,
        limits.min_yield,
        n_units / n_planned,
        SHARE_UNIT,
        f"this share of the {n_planned} planned held-out targets must be scored, so "
        "that failed fits and excluded pairs cannot raise the chance to pass",
    )
    return (*gates, achieved)


def _metric_gates(
    metrics: QuantityMetrics, max_width_ratio: float, unit: str
) -> tuple[GateResult, ...]:
    coverage = metrics.coverage
    accuracy = GateResult.judge(
        ACCURACY,
        metrics.accuracy_multiplier * metrics.noise_floor,
        metrics.rmse,
        unit,
        "the root-mean-square error may be at most "
        f"{metrics.accuracy_multiplier:g} times the noise floor of the measured changes",
    )
    beats = tuple(
        GateResult.judge(
            f"{BEATS_PREFIX}{comparison.baseline}",
            0.0,
            comparison.mse_reduction.low,
            f"({unit})^2",
            f"the lower bound of the {comparison.mse_reduction.confidence:.0%} "
            "interval over clusters of baseline minus model squared error must be "
            "above zero",
        )
        for comparison in metrics.comparisons
    )
    covered = GateResult.judge(
        INTERVAL_COVERAGE,
        (float(coverage.band_low), float(coverage.band_high)),
        coverage.n_covered,
        "units",
        "the count of units inside their predictive interval must lie in the band "
        f"expected at a nominal level of {coverage.nominal:g}",
    )
    sharp = GateResult.judge(
        INTERVAL_SHARPNESS,
        max_width_ratio,
        metrics.interval_sharpness,
        RATIO_UNIT,
        "the median predictive interval may be at most this many times as wide as "
        "shot noise alone requires",
    )
    return (accuracy, *beats, covered, sharp)


def _score_quantity(
    quantity: str,
    units: Sequence[ScoredUnit],
    n_planned: int | None,
    protocol: ScoringProtocol,
) -> QuantityResult:
    unit = SCORED_QUANTITIES[quantity]
    n_clusters = len({item.cluster_id for item in units})
    gates: tuple[GateResult, ...] = _sample_size_gates(
        len(units), n_clusters, n_planned, protocol
    )
    metrics = None
    verdict = ScorecardVerdict.INSUFFICIENT_DATA
    if all(gate.passed for gate in gates):
        metrics = compute_metrics(units, protocol)
        limit = protocol.gates.max_interval_width_ratio
        gates = (*gates, *_metric_gates(metrics, limit, unit))
        verdict = (
            ScorecardVerdict.PASSED
            if all(gate.passed for gate in gates)
            else ScorecardVerdict.FAILED
        )
    return QuantityResult(
        quantity=quantity,
        unit=unit,
        verdict=verdict,
        n_units=len(units),
        n_clusters=n_clusters,
        n_planned=n_planned,
        gates=gates,
        metrics=metrics,
    )


def build_scorecard(inputs: ScorecardInputs) -> Scorecard:
    """Score held-out units, or state why they may not be scored.

    A quantity of the protocol without any unit is ``insufficient_data``, so
    leaving it out cannot improve the verdict. The result does not depend on the
    order of the units.

    Args:
        inputs: Pre-registration, split, units, calibration records and plant.

    Returns:
        A scorecard. Blockers are reported in it rather than raised.

    Raises:
        PredictionValidationError: If the rules cannot be resolved at all, for
            example because the sign-off pin does not match or a calibration
            record is not calibration data. No scorecard can name its rules then.
    """
    return _build(rebuilt_inputs(inputs))


def _build(inputs: ScorecardInputs) -> Scorecard:
    """Build the scorecard of inputs that were rebuilt."""
    protocol = resolve_protocol(inputs)
    findings = open_prerequisites(inputs)
    unscored = quantity_blockers(inputs, protocol)
    blockers = (
        *scoring_problems(inputs, protocol, unscored),
        *(f"open prerequisite: {item}" for item in findings),
    )
    if blockers or set(unscored) == set(protocol.scored_quantities):
        blockers = (*blockers, *unscored.values())
        unscored = {}
    results: tuple[QuantityResult, ...] = ()
    if not blockers:
        ordered = sorted(inputs.units, key=lambda unit: unit.unit_id)
        results = tuple(
            _score_quantity(
                name,
                [unit for unit in ordered if unit.quantity == name],
                planned_units(inputs),
                protocol,
            )
            for name in protocol.scored_quantities
            if name not in unscored
        )
    verdict = _overall_verdict(blockers, results, unscored)
    limits, single = promotion_limits(inputs), quantity_limits(inputs)
    rule = protocol.gates.promotion_rule
    decision = decide_tier(
        evidence_rung=protocol.evidence_rung,
        signed=protocol.signed,
        open_prerequisites=findings,
        verdict=verdict,
        promotion_limits=limits,
        promotion_rule=rule,
        quantity_verdicts={result.quantity: result.verdict for result in results},
        quantity_limits={**single, **unscored},
    )
    protocol_digest = record_digest(asdict(protocol))
    plant = (inputs.plant.plant_id, inputs.plant.plant_version)
    data = data_digest(inputs)
    reference = _evidence_reference(protocol.protocol_id, protocol_digest, plant, data)
    datasets = {item.dataset_id for item in inputs.calibration}
    datasets |= {unit.measured.dataset_id for unit in inputs.units}
    return Scorecard(
        protocol_id=protocol.protocol_id,
        preregistration_digest=protocol.preregistration_digest,
        protocol_digest=protocol_digest,
        split_digest=protocol.split_digest,
        data_digest=data,
        dataset_ids=tuple(sorted(datasets)),
        intervention_digests=tuple(
            sorted({unit.intervention_digest for unit in inputs.units})
        ),
        evidence_rung=protocol.evidence_rung,
        signed=protocol.signed,
        plant_id=plant[0],
        plant_version=plant[1],
        population=inputs.population,
        open_prerequisites=findings,
        blockers=blockers,
        promotion_rule=rule,
        promotion_limits=limits,
        quantity_limits=single,
        quantity_blockers=unscored,
        plant_rules_digest=judged_by(inputs),
        rule_changes=logged_rule_changes(inputs.evidence)
        if protocol.evidence_rung is EvidenceRung.PAIRED_STUDY
        else (),
        quantities=results,
        verdict=verdict,
        tier_decision=decision,
        supported_claims=_supported_claims(
            results, decision, inputs.population, reference, single
        ),
    )


def promote_receipt(
    receipt: PredictionReceipt, inputs: ScorecardInputs
) -> PredictionReceipt:
    """Return a copy of ``receipt`` with the claims its evidence validates.

    The scorecard is built here from the inputs. A finished scorecard is not
    accepted, because one read from a document proves nothing. This is the only
    function that writes a ``validated`` claim, and running it again is the only
    way to verify one. Under the registered rule ``each_quantity`` a quantity that
    was not validated keeps its experimental claim beside the validated ones.

    Raises:
        PredictionValidationError: If the rules cannot be resolved.
        ScoringRefusedError: If the evidence is not eligible for promotion, the
            receipt is blocked or is not one of those that were scored, or one of
            its quantities was not validated under ``all_quantities``, or none of
            them under ``each_quantity``.
    """
    receipt = rebuilt(receipt, PredictionReceipt)
    inputs = rebuilt_inputs(inputs)
    scorecard = _build(inputs)
    decision = scorecard.tier_decision
    if not decision.eligible_for_promotion:
        reasons = "; ".join((*decision.reasons, *scorecard.blockers))
        raise ScoringRefusedError(f"the evidence cannot promote a claim: {reasons}")
    if receipt.status is not PredictionStatus.PREDICTED:
        raise ScoringRefusedError("a blocked receipt has no claim to promote")
    if receipt.intervention.digest() not in scorecard.intervention_digests:
        raise ScoringRefusedError(
            f"intervention {receipt.intervention.intervention_id!r} was not scored"
        )
    plant = (receipt.plant_id, receipt.plant_version)
    scored_plant = (scorecard.plant_id, scorecard.plant_version)
    if plant != scored_plant:
        raise ScoringRefusedError(
            f"the receipt is from plant {plant}, the scorecard is for {scored_plant}"
        )
    populations = {claim.population for claim in receipt.claims}
    if populations != {scorecard.population}:
        raise ScoringRefusedError(
            f"the receipt covers {sorted(populations)}, the scorecard covers "
            f"{scorecard.population!r}"
        )
    validated = {
        claim.quantity: claim
        for claim in scorecard.supported_claims
        if claim.tier is ClaimTier.VALIDATED
    }
    predicted = {change.quantity for change in receipt.changes}
    uncovered = sorted(predicted - set(validated))
    strict = scorecard.promotion_rule == ALL_QUANTITIES
    if uncovered and (strict or len(uncovered) == len(predicted)):
        raise ScoringRefusedError(f"the scorecard did not validate {uncovered}")
    if receipt.digest() not in {unit.receipt.digest() for unit in inputs.units}:
        raise ScoringRefusedError("the receipt is not one of those that were scored")
    return replace(
        receipt,
        claims=tuple(validated.get(c.quantity, c) for c in receipt.claims),
        promotion=PromotionEvidence(scorecard.digest(), scorecard.evidence_rung),
    )
