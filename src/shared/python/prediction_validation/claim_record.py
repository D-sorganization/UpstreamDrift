"""Scoped claim record: what is claimed, for whom, how well, and on what evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    AdaptationAssumption,
    ClaimTier,
    ContractRecord,
    is_scorable_quantity,
    require_enum,
    require_finite,
    require_scored_unit,
    require_text,
)

__all__ = ["ClaimRecord"]


@dataclass(frozen=True)
class ClaimRecord(ContractRecord):
    """One claim about one quantity in one population.

    ``validated`` and ``experimental`` claims are about scored quantities only.
    A ``verified`` claim may cover an internal quantity such as an
    inverse-dynamics joint torque, but it never attaches to a scorecard.

    Attributes:
        tier: Support level of the claim.
        quantity: Quantity the claim is about.
        population: Who or what the claim covers.
        tolerance: Positive error bound, required for ``validated``.
        tolerance_unit: Unit of ``tolerance``; present exactly when it is.
        evidence_reference: Where the evidence is; optional only for
            ``experimental``.
        adaptation_assumption: Assumed golfer response behind the claim.

    Raises:
        ContractError: If the fields do not support the declared tier.
    """

    schema: ClassVar[str] = "ud-claim-record/v1"

    tier: ClaimTier
    quantity: str
    population: str
    tolerance: float | None
    tolerance_unit: str | None
    evidence_reference: str | None
    adaptation_assumption: AdaptationAssumption

    def __post_init__(self) -> None:
        """Validate and normalise the fields."""
        self._normalise(
            tier=require_enum(ClaimTier, self.tier, "tier"),
            adaptation_assumption=require_enum(
                AdaptationAssumption,
                self.adaptation_assumption,
                "adaptation_assumption",
            ),
        )
        require_text(self.quantity, "quantity")
        require_text(self.population, "population")
        self._check_tolerance()
        if (
            self.tier is not ClaimTier.EXPERIMENTAL
            or self.evidence_reference is not None
        ):
            require_text(self.evidence_reference, "evidence_reference")

    def _check_tolerance(self) -> None:
        if (self.tolerance is None) != (self.tolerance_unit is None):
            raise ContractError("tolerance and tolerance_unit must be given together")
        if self.tolerance is not None:
            tolerance = require_finite(self.tolerance, "tolerance")
            if tolerance <= 0.0:
                raise ContractError(f"tolerance must be positive, got {tolerance}")
            self._normalise(tolerance=tolerance)
            require_text(self.tolerance_unit, "tolerance_unit")
        elif self.tier is ClaimTier.VALIDATED:
            raise ContractError("a validated claim needs a tolerance")
        if self.tier is ClaimTier.VERIFIED:
            return
        if not is_scorable_quantity(self.quantity):
            raise ContractError(
                f"a {self.tier} claim needs a scored quantity, got {self.quantity!r}"
            )
        if self.tolerance_unit is not None:
            require_scored_unit(self.quantity, self.tolerance_unit)

    @property
    def attachable_to_scorecard(self) -> bool:
        """Whether a scorecard may carry this claim."""
        return self.tier is not ClaimTier.VERIFIED
