"""Declared change of equipment condition whose effect is to be predicted."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    AdaptationAssumption,
    ContractRecord,
    require_enum,
    require_finite_mapping,
    require_text,
)

__all__ = ["InterventionSpec"]


@dataclass(frozen=True)
class InterventionSpec(ContractRecord):
    """Baseline and intervention conditions of one what-if question.

    A spec with an adaptation assumption that v1 does not admit is still a valid
    document; prediction answers it with a blocked receipt.

    Attributes:
        intervention_id: Stable identifier.
        kind: Kind of change, for example ``shaft_swap``.
        description: Plain statement of the change.
        baseline_condition: Condition parameters before the change.
        intervention_condition: The same parameters after the change.
        adaptation_assumption: Assumed golfer response.

    Raises:
        ContractError: If the conditions are empty, non-finite or have
            different keys.
    """

    schema: ClassVar[str] = "ud-intervention-spec/v1"

    intervention_id: str
    kind: str
    description: str
    # A read-only mapping has no hash; equality still covers both conditions.
    baseline_condition: Mapping[str, float] = field(hash=False)
    intervention_condition: Mapping[str, float] = field(hash=False)
    adaptation_assumption: AdaptationAssumption

    def __post_init__(self) -> None:
        """Validate and freeze the fields."""
        for name in ("intervention_id", "kind", "description"):
            require_text(getattr(self, name), name)
        baseline = require_finite_mapping(self.baseline_condition, "baseline_condition")
        changed = require_finite_mapping(
            self.intervention_condition, "intervention_condition"
        )
        if set(baseline) != set(changed):
            raise ContractError(
                "both conditions must name the same parameters; differing: "
                f"{sorted(set(baseline) ^ set(changed))}"
            )
        self._normalise(
            baseline_condition=baseline,
            intervention_condition=changed,
            adaptation_assumption=require_enum(
                AdaptationAssumption,
                self.adaptation_assumption,
                "adaptation_assumption",
            ),
        )

    def changed_parameters(self) -> dict[str, tuple[float, float]]:
        """Return ``{name: (baseline, intervention)}`` for parameters that differ."""
        return {
            name: (before, self.intervention_condition[name])
            for name, before in self.baseline_condition.items()
            if before != self.intervention_condition[name]
        }

    @property
    def is_no_op(self) -> bool:
        """Whether both conditions are identical."""
        return not self.changed_parameters()
