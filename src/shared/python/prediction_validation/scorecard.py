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
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Final, Self
from urllib.parse import quote

from src.shared.python.prediction_validation.baselines import REQUIRED_BASELINES
from src.shared.python.prediction_validation.claim_record import ClaimRecord
from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.protocol import ScoringProtocol
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.scorecard_inputs import (
    ScorecardInputs,
    data_digest,
    open_prerequisites,
    planned_units,
    promotion_limits,
    resolve_protocol,
    scoring_problems,
)
from src.shared.python.prediction_validation.scoring import (
    CONSISTENCY_TOLERANCE,
    QuantityMetrics,
    ScoredUnit,
    compute_metrics,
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
    require_count,
    require_enum,
    require_finite,
    require_pair,
    require_records,
    require_scored_unit,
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

MIN_UNITS: Final = "min_units"
MIN_CLUSTERS: Final = "min_clusters"
MIN_YIELD: Final = "min_yield"
ACCURACY: Final = "accuracy"
INTERVAL_COVERAGE: Final = "interval_coverage"
INTERVAL_SHARPNESS: Final = "interval_sharpness"
_BEATS_PREFIX: Final = "beats_"
_SAMPLE_SIZE_GATES: Final = frozenset({MIN_UNITS, MIN_CLUSTERS})
#: Gates that decide whether there is enough data. The yield is judged only where
#: a study plan states how many targets there should have been.
_ENOUGH_DATA_GATES: Final = _SAMPLE_SIZE_GATES | {MIN_YIELD}
_JUDGED_GATES: Final = (
    _SAMPLE_SIZE_GATES
    | {ACCURACY, INTERVAL_COVERAGE, INTERVAL_SHARPNESS}
    | {f"{_BEATS_PREFIX}{name}" for name in REQUIRED_BASELINES}
)
#: The only assumption a predicted receipt may carry in v1.
_CLAIM_ASSUMPTION: Final = AdaptationAssumption.FIXED_HAND_MOTION
_UPPER_LIMIT_GATES: Final = frozenset({ACCURACY, INTERVAL_SHARPNESS})
#: Unit of a ratio of two widths.
RATIO_UNIT: Final = "times"
#: Unit of a share of planned targets.
SHARE_UNIT: Final = "of planned"


def _gate_holds(
    name: str, threshold: float | tuple[float, float], measured: float
) -> bool:
    """Apply the comparison that belongs to the gate ``name``."""
    if isinstance(threshold, tuple):
        return threshold[0] <= measured <= threshold[1]
    if name in _ENOUGH_DATA_GATES:
        return measured >= threshold
    if name in _UPPER_LIMIT_GATES:
        return measured <= threshold
    return measured > threshold


@dataclass(frozen=True)
class GateResult(ContractRecord):
    """One pre-registered rule applied to one quantity.

    Attributes:
        name: ``min_units``, ``min_clusters``, ``min_yield``, ``accuracy``,
            ``interval_coverage``, ``interval_sharpness`` or
            ``beats_<baseline>``.
        threshold: Limit; an inclusive ``(low, high)`` band for
            ``interval_coverage``.
        measured: Value compared with the limit.
        passed: Whether the rule holds; checked against the two values.
        unit: Unit of ``threshold`` and ``measured``.
        reason: The rule in words.
    """

    name: str
    threshold: float | tuple[float, float]
    measured: float
    passed: bool
    unit: str
    reason: str

    def __post_init__(self) -> None:
        """Validate the fields and the stated outcome."""
        require_text(self.name, "name")
        is_beats_gate = self.name.removeprefix(_BEATS_PREFIX) not in ("", self.name)
        known = _JUDGED_GATES | _ENOUGH_DATA_GATES
        if self.name not in known and not is_beats_gate:
            raise ContractError(f"unknown gate {self.name!r}")
        require_text(self.unit, "unit")
        require_text(self.reason, "reason")
        threshold: float | tuple[float, float] = (
            require_pair(self.threshold, "threshold")
            if self.name == INTERVAL_COVERAGE
            else require_finite(self.threshold, "threshold")
        )
        measured = require_finite(self.measured, "measured")
        if self.passed is not _gate_holds(self.name, threshold, measured):
            raise ContractError(f"{self.name}: passed contradicts its own numbers")
        self._normalise(threshold=threshold, measured=measured)

    @classmethod
    def judge(
        cls,
        name: str,
        threshold: float | tuple[float, float],
        measured: float,
        unit: str,
        reason: str,
    ) -> Self:
        """Return the gate with ``passed`` computed from the two values."""
        holds = _gate_holds(name, threshold, measured)
        return cls(name, threshold, measured, holds, unit, reason)


@dataclass(frozen=True)
class QuantityResult(ContractRecord):
    """Verdict, gates and metrics of one scored quantity.

    ``insufficient_data`` carries the sample-size gates and no metrics. Every gate
    must state the numbers of the metrics and counts beside it. ``n_planned`` is
    the number of held-out targets in the study plan, or ``None`` without a plan;
    the yield ``n_units / n_planned`` is judged exactly when it is given.
    """

    quantity: str
    unit: str
    verdict: ScorecardVerdict
    n_units: int
    n_clusters: int
    n_planned: int | None
    gates: tuple[GateResult, ...]
    metrics: QuantityMetrics | None

    def __post_init__(self) -> None:
        """Validate the fields and that the verdict follows from the gates."""
        require_scored_unit(self.quantity, self.unit)
        gates = require_records(self.gates, GateResult, "gates")
        self._normalise(
            verdict=require_enum(ScorecardVerdict, self.verdict, "verdict"),
            n_units=require_count(self.n_units, "n_units", 0),
            n_clusters=require_count(self.n_clusters, "n_clusters", 0),
            gates=gates,
        )
        sample_gates = _SAMPLE_SIZE_GATES
        if self.n_planned is not None:
            self._normalise(n_planned=require_count(self.n_planned, "n_planned", 1))
            sample_gates = _ENOUGH_DATA_GATES
        names = {gate.name for gate in gates}
        if len(names) != len(gates) or names & _ENOUGH_DATA_GATES != sample_gates:
            raise ContractError(f"{self.quantity}: gates are repeated or missing")
        enough = all(g.passed for g in gates if g.name in sample_gates)
        if not enough:
            expected = ScorecardVerdict.INSUFFICIENT_DATA
            if names != sample_gates or self.metrics is not None:
                raise ContractError(
                    f"{self.quantity}: insufficient data carries no metrics"
                )
        else:
            if not names >= _JUDGED_GATES or not isinstance(
                self.metrics, QuantityMetrics
            ):
                raise ContractError(
                    f"{self.quantity}: a judged quantity needs all gates and metrics"
                )
            expected = (
                ScorecardVerdict.PASSED
                if all(gate.passed for gate in gates)
                else ScorecardVerdict.FAILED
            )
        self._check_gate_numbers()
        if self.verdict is not expected:
            raise ContractError(
                f"{self.quantity}: verdict {self.verdict.value!r} contradicts its "
                f"gates, which give {expected.value!r}"
            )

    def _check_gate_numbers(self) -> None:
        """Refuse a gate that was judged on other numbers than the metrics."""
        stated: dict[str, tuple[float, ...]] = {
            MIN_UNITS: (self.n_units,),
            MIN_CLUSTERS: (self.n_clusters,),
        }
        if self.n_planned is not None:
            stated[MIN_YIELD] = (self.n_units / self.n_planned,)
        metrics = self.metrics
        if metrics is not None:
            if metrics.coverage.n_units != self.n_units or any(
                item.mse_reduction.n_clusters != self.n_clusters
                for item in metrics.comparisons
            ):
                raise ContractError(f"{self.quantity}: metrics are for other counts")
            stated |= _judged_numbers(metrics)
        for gate in self.gates:
            if gate.name not in stated:
                raise ContractError(f"{self.quantity}: {gate.name} has no metric")
            limit = gate.threshold
            numbers = (
                gate.measured,
                *(limit if isinstance(limit, tuple) else (limit,)),
            )
            for number, metric in zip(numbers, stated[gate.name], strict=False):
                if not math.isclose(number, metric, rel_tol=CONSISTENCY_TOLERANCE):
                    raise ContractError(
                        f"{self.quantity}: gate {gate.name} contradicts the metrics"
                    )

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            **values,
            "gates": GateResult._decode_many(values["gates"], "gates"),
            "metrics": QuantityMetrics._decode_optional(values["metrics"]),
        }

    def gate(self, name: str) -> GateResult:
        """Return the gate called ``name``.

        Raises:
            ContractError: If this quantity was not judged on it.
        """
        for gate in self.gates:
            if gate.name == name:
                return gate
        raise ContractError(f"{self.quantity} has no gate {name!r}")


def _judged_numbers(metrics: QuantityMetrics) -> dict[str, tuple[float, ...]]:
    """Return ``(measured, limits...)`` per gate, as far as the metrics fix them."""
    coverage = metrics.coverage
    return {
        ACCURACY: (metrics.rmse, metrics.accuracy_multiplier * metrics.noise_floor),
        INTERVAL_COVERAGE: (coverage.n_covered, coverage.band_low, coverage.band_high),
        # The limit is a registered ratio, which the metrics do not repeat.
        INTERVAL_SHARPNESS: (metrics.interval_sharpness,),
        **{
            f"{_BEATS_PREFIX}{item.baseline}": (item.mse_reduction.low, 0.0)
            for item in metrics.comparisons
        },
    }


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
) -> TierDecision:
    """Return the tier decision with every reason that applies.

    Only a signed paired study without open prerequisites whose scored
    quantities all passed, and whose evidence has no limit such as data that was
    read before, is eligible for ``validated``.
    """
    reasons: list[str] = []
    if evidence_rung not in PROMOTING_RUNGS:
        reasons.append(f"evidence rung {evidence_rung.value} can never promote a claim")
    if signed is not True:
        reasons.append("the pre-registration is not signed and pinned")
    if open_prerequisites:
        reasons.append(f"open prerequisites: {'; '.join(open_prerequisites)}")
    reasons += promotion_limits
    if verdict is not ScorecardVerdict.PASSED:
        reasons.append(f"the overall verdict is {verdict.value}, not passed")
    return TierDecision(
        tier=ClaimTier.EXPERIMENTAL if reasons else ClaimTier.VALIDATED,
        eligible_for_promotion=not reasons,
        reasons=tuple(reasons),
    )


def _overall_verdict(
    blockers: Sequence[str], results: Sequence[QuantityResult]
) -> ScorecardVerdict:
    if blockers:
        return ScorecardVerdict.BLOCKED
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
        promotion_limits: Reasons the evidence of a paired study cannot promote a
            claim although it was scored, for example exploratory use.
        quantities: One result per scored quantity; empty when blocked.
        verdict: Overall verdict.
        tier_decision: Tier the evidence supports.
        supported_claims: One claim per scored quantity; empty when blocked.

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
    promotion_limits: tuple[str, ...]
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
            quantities=require_records(self.quantities, QuantityResult, "quantities"),
            verdict=require_enum(ScorecardVerdict, self.verdict, "verdict"),
            supported_claims=require_records(
                self.supported_claims, ClaimRecord, "supported_claims"
            ),
        )
        for digest in self.intervention_digests:
            require_sha256(digest, "intervention_digests")
        self._check_blocked_state()
        self._check_conclusions()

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
        if self.verdict is not _overall_verdict(self.blockers, self.quantities):
            raise ContractError("the verdict contradicts the quantity results")
        decision = decide_tier(
            evidence_rung=self.evidence_rung,
            signed=self.signed,
            open_prerequisites=self.open_prerequisites,
            verdict=self.verdict,
            promotion_limits=self.promotion_limits,
        )
        if self.tier_decision != decision:
            raise ContractError("the tier decision contradicts the evidence")
        claims = _supported_claims(
            self.quantities,
            decision,
            self.population,
            self.evidence_reference,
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
) -> tuple[ClaimRecord, ...]:
    claims = []
    for result in results:
        validated = (
            decision.eligible_for_promotion
            and result.verdict is ScorecardVerdict.PASSED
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
            f"{_BEATS_PREFIX}{comparison.baseline}",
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
    if not isinstance(inputs, ScorecardInputs):
        raise ContractError("a scorecard is built from ScorecardInputs")
    protocol = resolve_protocol(inputs)
    findings = open_prerequisites(inputs)
    blockers = (
        *scoring_problems(inputs, protocol),
        *(f"open prerequisite: {item}" for item in findings),
    )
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
        )
    verdict = _overall_verdict(blockers, results)
    limits = promotion_limits(inputs)
    decision = decide_tier(
        evidence_rung=protocol.evidence_rung,
        signed=protocol.signed,
        open_prerequisites=findings,
        verdict=verdict,
        promotion_limits=limits,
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
        promotion_limits=limits,
        quantities=results,
        verdict=verdict,
        tier_decision=decision,
        supported_claims=_supported_claims(
            results, decision, inputs.population, reference
        ),
    )


def promote_receipt(
    receipt: PredictionReceipt, inputs: ScorecardInputs
) -> PredictionReceipt:
    """Return a copy of ``receipt`` with the claims its evidence validates.

    The scorecard is built here from the inputs. A finished scorecard is not
    accepted, because one read from a document proves nothing.

    Raises:
        PredictionValidationError: If the rules cannot be resolved.
        ScoringRefusedError: If the evidence is not eligible for promotion, the
            receipt is blocked, or its intervention, plant, population or one of
            its quantities was not validated.
    """
    scorecard = build_scorecard(inputs)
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
    uncovered = sorted({c.quantity for c in receipt.changes} - set(validated))
    if uncovered:
        raise ScoringRefusedError(f"the scorecard did not validate {uncovered}")
    return PredictionReceipt.with_promoted_claims(
        receipt,
        claims=[validated[change.quantity] for change in receipt.changes],
        scorecard_digest=scorecard.digest(),
        evidence_rung=scorecard.evidence_rung,
    )
