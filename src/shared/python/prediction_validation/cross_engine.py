"""Compare one predicted change across plants or physics engines (#17182).

This is verification of implementation: it shows whether independent code paths
compute the same change from the same question. It says nothing about whether
either matches a measurement, so by contract it can never promote a claim tier.

The function takes finished receipts, so engines are injected by the caller and
this module imports none. A MuJoCo against Pinocchio comparison on the
full-body path is outstanding until UpstreamDrift #15794 lands.

Agreement rule, per quantity, with ``spread = max(change) - min(change)`` over
the plants and ``reference = mean(abs(change))``:

1. ``absolute`` rule: ``spread <= absolute`` tolerance;
2. otherwise ``relative`` rule: ``spread <= relative * reference``.

A quantity agrees if either rule that was declared holds; the record names the
first one that did.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Final

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.receipt import PredictionReceipt
from src.shared.python.prediction_validation.vocabulary import (
    SCORED_QUANTITIES,
    AdaptationAssumption,
    ContractRecord,
    PredictionStatus,
    is_scorable_quantity,
    require_enum,
    require_finite,
    require_finite_mapping,
    require_scored_unit,
    require_sha256,
    require_text,
    require_text_tuple,
)

__all__ = [
    "AgreementTolerance",
    "ComparisonStatus",
    "CrossEngineComparison",
    "NotCompared",
    "PlantAnswer",
    "QuantityAgreement",
    "compare_predicted_changes",
]

#: The only effect a comparison can have on claims.
_CLAIM_EFFECT: Final = "verification_only"
_ABSOLUTE_RULE: Final = "absolute"
_RELATIVE_RULE: Final = "relative"
RELATIVE_TOLERANCE_LIMIT: Final = 1.0
_MINIMUM_PLANTS: Final = 2
_NOTHING_COMPARED: Final = "comparison: no quantity could be compared"


class ComparisonStatus(StrEnum):
    """Overall result of a cross-engine comparison."""

    AGREE = "agree"
    DISAGREE = "disagree"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class AgreementTolerance(ContractRecord):
    """Largest spread between plants that still counts as the same answer.

    Attributes:
        quantity: Scored quantity name.
        absolute: Bound in the quantity's SI unit, or ``None``.
        relative: Bound as a fraction of the mean absolute change, or ``None``.
            It must be below ``RELATIVE_TOLERANCE_LIMIT``: when plants disagree
            about the sign of a change, the spread is at least the mean absolute
            change, so a fraction below one can never call opposite signs an
            agreement.

    Raises:
        ContractError: If the quantity is not scored, a bound is negative or
            non-finite, the relative bound reaches ``RELATIVE_TOLERANCE_LIMIT``,
            or neither bound is positive.
    """

    quantity: str
    absolute: float | None = None
    relative: float | None = None

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        if not is_scorable_quantity(self.quantity):
            raise ContractError(f"tolerance names unscored {self.quantity!r}")
        bounds: dict[str, float | None] = {}
        for name in (_ABSOLUTE_RULE, _RELATIVE_RULE):
            value = getattr(self, name)
            bounds[name] = None if value is None else require_finite(value, name)
            if value is not None and value < 0.0:
                raise ContractError(f"{name} tolerance must not be negative: {value}")
        relative = bounds[_RELATIVE_RULE]
        if relative is not None and relative >= RELATIVE_TOLERANCE_LIMIT:
            raise ContractError(
                f"relative tolerance must be below {RELATIVE_TOLERANCE_LIMIT}: "
                f"{relative}"
            )
        if not any(bound for bound in bounds.values()):
            raise ContractError(
                f"{self.quantity}: a positive absolute or relative tolerance is needed"
            )
        self._normalise(**bounds)


def _judge(
    changes: Mapping[str, float], tolerance: AgreementTolerance
) -> dict[str, Any]:
    """Return every derived field of a row from its changes and tolerance."""
    values = list(changes.values())
    spread = max(values) - min(values)
    reference = math.fsum(abs(value) for value in values) / len(values)
    rule = None
    if tolerance.absolute is not None and spread <= tolerance.absolute:
        rule = _ABSOLUTE_RULE
    elif tolerance.relative is not None and spread <= tolerance.relative * reference:
        rule = _RELATIVE_RULE
    return {
        "spread": spread,
        # For scalars the largest pairwise difference is between max and min.
        "largest_pairwise_difference": spread,
        "reference_magnitude": reference,
        "agrees": rule is not None,
        "rule": rule,
    }


@dataclass(frozen=True)
class QuantityAgreement(ContractRecord):
    """Predicted changes of one quantity and whether the plants agree.

    Attributes:
        quantity: Scored quantity name.
        unit: Its canonical SI unit.
        changes: Predicted change by plant id.
        tolerance: Tolerance that was applied.
        spread: Largest change minus smallest change.
        largest_pairwise_difference: Largest ``abs`` difference of two plants.
        reference_magnitude: Mean absolute change, scale of the relative rule.
        agrees: Whether either declared rule holds.
        rule: ``absolute``, ``relative`` or ``None`` when neither holds.

    Raises:
        ContractError: If a derived field does not follow from the changes.
    """

    quantity: str
    unit: str
    changes: Mapping[str, float] = field(hash=False)
    tolerance: AgreementTolerance
    spread: float
    largest_pairwise_difference: float
    reference_magnitude: float
    agrees: bool
    rule: str | None

    def __post_init__(self) -> None:
        """Validate the fields against each other."""
        require_scored_unit(self.quantity, self.unit)
        changes = require_finite_mapping(self.changes, "changes")
        if len(changes) < _MINIMUM_PLANTS:
            raise ContractError(f"{self.quantity}: fewer than two plants")
        if not isinstance(self.tolerance, AgreementTolerance):
            raise ContractError("tolerance must be an AgreementTolerance")
        if self.tolerance.quantity != self.quantity:
            raise ContractError(f"{self.quantity}: tolerance is for another quantity")
        if not isinstance(self.agrees, bool):
            raise ContractError(f"agrees must be a boolean, got {self.agrees!r}")
        for name, expected in _judge(changes, self.tolerance).items():
            if getattr(self, name) != expected:
                raise ContractError(
                    f"{self.quantity}: {name} does not follow from the changes"
                )
        self._normalise(changes=changes)

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        tolerance = AgreementTolerance.from_dict(values["tolerance"])
        return {**values, "tolerance": tolerance}


@dataclass(frozen=True)
class NotCompared(ContractRecord):
    """A quantity left out of the comparison, and why."""

    quantity: str
    reason: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.quantity, "quantity")
        require_text(self.reason, "reason")


@dataclass(frozen=True)
class PlantAnswer(ContractRecord):
    """Identity of one receipt that entered the comparison."""

    plant_id: str
    plant_version: str
    receipt_digest: str

    def __post_init__(self) -> None:
        """Validate the fields."""
        require_text(self.plant_id, "plant_id")
        require_text(self.plant_version, "plant_version")
        require_sha256(self.receipt_digest, "receipt_digest")


@dataclass(frozen=True)
class CrossEngineComparison(ContractRecord):
    """Verification record of one question answered by several plants.

    Attributes:
        intervention_digest: Digest of the shared intervention.
        adaptation_assumption: Shared adaptation assumption.
        plants: Receipts compared, sorted by plant id.
        status: ``agree``, ``disagree`` or ``blocked``. ``agree`` refers only to
            the quantities in ``rows``.
        rows: One entry per compared quantity; empty when blocked.
        not_compared: Quantities left out, with reasons.
        blockers: Reasons for ``blocked``.
        claim_effect: Always ``verification_only``.
        promotes_tier: Always ``False``.
        supported_claims: Always empty.

    Raises:
        ContractError: If the fields contradict each other or claim any effect
            beyond verification.
    """

    schema: ClassVar[str] = "ud-prediction-cross-engine/v1"

    intervention_digest: str
    adaptation_assumption: AdaptationAssumption
    plants: tuple[PlantAnswer, ...]
    status: ComparisonStatus
    rows: tuple[QuantityAgreement, ...]
    not_compared: tuple[NotCompared, ...]
    blockers: tuple[str, ...]
    claim_effect: str = _CLAIM_EFFECT
    promotes_tier: bool = False
    supported_claims: tuple[()] = ()

    def __post_init__(self) -> None:
        """Validate, normalise and enforce the invariants."""
        self._check_claim_effect()
        require_sha256(self.intervention_digest, "intervention_digest")
        self._normalise(
            adaptation_assumption=require_enum(
                AdaptationAssumption,
                self.adaptation_assumption,
                "adaptation_assumption",
            ),
            status=require_enum(ComparisonStatus, self.status, "status"),
            plants=tuple(self.plants),
            rows=tuple(self.rows),
            not_compared=tuple(self.not_compared),
            blockers=require_text_tuple(self.blockers, "blockers"),
            supported_claims=(),
        )
        self._check_contents()

    def _check_claim_effect(self) -> None:
        if self.claim_effect != _CLAIM_EFFECT:
            raise ContractError(f"claim_effect must be {_CLAIM_EFFECT!r}")
        if self.promotes_tier is not False:
            raise ContractError("a cross-engine comparison never promotes a tier")
        claims = self.supported_claims
        if not isinstance(claims, list | tuple) or claims:
            raise ContractError("a cross-engine comparison supports no claim")

    def _check_contents(self) -> None:
        plant_ids = [plant.plant_id for plant in self.plants]
        if len(plant_ids) < _MINIMUM_PLANTS or len(set(plant_ids)) != len(plant_ids):
            raise ContractError("a comparison needs two or more distinct plants")
        quantities = [row.quantity for row in self.rows]
        quantities += [item.quantity for item in self.not_compared]
        if len(set(quantities)) != len(quantities):
            raise ContractError("a quantity is listed more than once")
        if any(set(row.changes) != set(plant_ids) for row in self.rows):
            raise ContractError("every row needs a change from every plant")
        expected = _status_of(self.rows, self.blockers)
        if self.status is not expected:
            raise ContractError(f"status must be {expected.value!r} for these contents")
        if self.status is ComparisonStatus.BLOCKED and self.rows:
            raise ContractError("a blocked comparison carries no numbers")

    @classmethod
    def _decode(cls, values: dict[str, Any]) -> dict[str, Any]:
        return {
            **values,
            "plants": PlantAnswer._decode_many(values["plants"], "plants"),
            "rows": QuantityAgreement._decode_many(values["rows"], "rows"),
            "not_compared": NotCompared._decode_many(
                values["not_compared"], "not_compared"
            ),
        }


def _status_of(
    rows: Sequence[QuantityAgreement], blockers: Sequence[str]
) -> ComparisonStatus:
    # No rows is never agreement: nothing was verified.
    if blockers or not rows:
        return ComparisonStatus.BLOCKED
    if all(row.agrees for row in rows):
        return ComparisonStatus.AGREE
    return ComparisonStatus.DISAGREE


def _same_question(
    receipts: Sequence[PredictionReceipt],
) -> tuple[PredictionReceipt, ...]:
    """Return the receipts sorted by plant id, refusing unlike questions."""
    if any(not isinstance(item, PredictionReceipt) for item in receipts):
        raise ContractError("receipts must all be PredictionReceipt records")
    plant_ids = [item.plant_id for item in receipts]
    if len(set(plant_ids)) != len(plant_ids):
        raise ContractError(f"duplicated plant ids: {sorted(plant_ids)}")
    if len(plant_ids) < _MINIMUM_PLANTS:
        raise ContractError("a comparison needs at least two distinct plants")
    if len({item.adaptation_assumption for item in receipts}) > 1:
        raise ContractError("receipts differ in adaptation assumption")
    if len({item.intervention.digest() for item in receipts}) > 1:
        raise ContractError("receipts answer different interventions")
    return tuple(sorted(receipts, key=lambda item: item.plant_id))


def _by_quantity(
    tolerances: Sequence[AgreementTolerance],
) -> dict[str, AgreementTolerance]:
    if any(not isinstance(item, AgreementTolerance) for item in tolerances):
        raise ContractError("tolerances must all be AgreementTolerance records")
    table = {item.quantity: item for item in tolerances}
    if len(table) != len(tolerances):
        raise ContractError("each quantity may have only one tolerance")
    return table


def _compare_quantities(
    receipts: Sequence[PredictionReceipt],
    tolerances: Mapping[str, AgreementTolerance],
) -> tuple[list[QuantityAgreement], list[NotCompared]]:
    """Split predicted and toleranced quantities into rows and omissions."""
    predicted = {
        item.plant_id: {change.quantity: change.change for change in item.changes}
        for item in receipts
    }
    rows: list[QuantityAgreement] = []
    omitted: list[NotCompared] = []
    for quantity in sorted(set(tolerances).union(*predicted.values())):
        missing = [plant for plant, found in predicted.items() if quantity not in found]
        reasons = [f"not predicted by {', '.join(missing)}"] if missing else []
        if quantity not in tolerances:
            reasons.append("no tolerance declared")
        if reasons:
            omitted.append(NotCompared(quantity, "; ".join(reasons)))
            continue
        changes = {plant: found[quantity] for plant, found in predicted.items()}
        tolerance = tolerances[quantity]
        rows.append(
            QuantityAgreement(
                quantity=quantity,
                unit=SCORED_QUANTITIES[quantity],
                changes=changes,
                tolerance=tolerance,
                **_judge(changes, tolerance),
            )
        )
    return rows, omitted


def compare_predicted_changes(
    receipts: Sequence[PredictionReceipt],
    tolerances: Sequence[AgreementTolerance],
) -> CrossEngineComparison:
    """Compare the changes several plants predict for one intervention.

    Args:
        receipts: Finished receipts, one per plant, in any order.
        tolerances: At most one per quantity.

    Returns:
        The verification record. It is ``blocked``, without numbers, when any
        receipt is blocked or when no quantity could be compared.

    Raises:
        ContractError: If the receipts do not answer the same question, there
            are fewer than two distinct plants, or a tolerance is repeated.
    """
    ordered = _same_question(receipts)
    table = _by_quantity(tolerances)
    blockers = [
        f"{item.plant_id}: {blocker}"
        for item in ordered
        if item.status is PredictionStatus.BLOCKED
        for blocker in item.blockers
    ]
    rows: list[QuantityAgreement] = []
    omitted: list[NotCompared] = []
    if not blockers:
        rows, omitted = _compare_quantities(ordered, table)
        if not rows:
            blockers = [_NOTHING_COMPARED]
    return CrossEngineComparison(
        intervention_digest=ordered[0].intervention.digest(),
        adaptation_assumption=ordered[0].adaptation_assumption,
        plants=tuple(
            PlantAnswer(item.plant_id, item.plant_version, item.digest())
            for item in ordered
        ),
        status=_status_of(rows, blockers),
        rows=tuple(rows),
        not_compared=tuple(omitted),
        blockers=tuple(blockers),
    )
