"""Versioned, engine-independent exchange contract for swing variations (#17860).

Read JSON with SwingVariationBundle.model_validate_json. Coordinates use the
baseline model's generalized coordinate order and SI units. A fixture is
synthetic and must be watermarked by consumers, regardless of validity.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(pattern=r"\S")]
Vector = Annotated[tuple[float, ...], Field(min_length=1)]


class ValidityStatus(StrEnum):
    """Physical interpretation of the supplied data, independent of its source."""

    DYNAMICALLY_CONSISTENT = "dynamically_consistent"
    MODEL_DEPENDENT = "model_dependent"
    KINEMATIC_PREVIEW_ONLY = "kinematic_preview_only"
    SOLVER_FAILED = "solver_failed"


class _Record(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )


class SwingLoads(_Record):
    """Net joint torques ordered by the baseline's actuated degrees of freedom."""

    joint_torques_nm: Vector


class SwingSample(_Record):
    """One frame on both the elapsed-time and normalized phase axes."""

    time_s: float = Field(ge=0)
    phase: float = Field(ge=0, le=1)
    body_q: Vector
    shaft_q: Vector | None
    loads: SwingLoads | None

    def dimensions(self) -> tuple[int, int, int]:
        """Zero denotes an absent channel. Present vectors must be nonempty."""
        return (
            len(self.body_q),
            len(self.shaft_q) if self.shaft_q else 0,
            len(self.loads.joint_torques_nm) if self.loads else 0,
        )


class SwingVariationBundle(_Record):
    """A single variation with measured pre-contact speed and indexed events.

    spec_hash is the lowercase SHA-256 hex digest supplied by the spec producer.
    arc_length_scale is the requested grip-center backswing arc ratio.
    A failed solve carries only metadata and a reason, with no event indices.
    """

    schema_version: Literal["1.0"]
    bundle_id: Identifier
    baseline_id: Identifier
    shaft_model: Literal["flexible"]
    shaft_model_id: Identifier
    spec_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    source: Literal["fixture", "solver"]
    validity: ValidityStatus
    arc_length_scale: float = Field(gt=0)
    achieved_chs_mph: float | None = Field(gt=0)
    failure_reason: Identifier | None
    samples: tuple[SwingSample, ...]
    top_index: int | None
    impact_index: int | None

    @model_validator(mode="after")
    def validate_solution(self) -> Self:
        """Reject inconsistent status, timing, or channel availability."""
        if self.validity is ValidityStatus.SOLVER_FAILED:
            if (
                self.failure_reason is None
                or self.samples
                or any(
                    value is not None
                    for value in (
                        self.top_index,
                        self.impact_index,
                        self.achieved_chs_mph,
                    )
                )
            ):
                raise ValueError("Failed solves require a reason and no solution data")
            return self

        if self.failure_reason is not None:
            raise ValueError("Only failed solves may report a failure reason")
        if (
            self.top_index is None
            or self.impact_index is None
            or not 0 < self.top_index < self.impact_index < len(self.samples)
        ):
            raise ValueError("Expected address before top before impact within samples")
        self._validate_history()
        return self

    def _validate_history(self) -> None:
        first = self.samples[0]
        if first.phase != 0 or self.samples[-1].phase != 1:
            raise ValueError("Normalized phase must span [0, 1]")
        if self.validity is ValidityStatus.KINEMATIC_PREVIEW_ONLY:
            if first.shaft_q or first.loads or self.achieved_chs_mph is not None:
                raise ValueError("Kinematic previews cannot claim solved channels")
        elif first.shaft_q is None or self.achieved_chs_mph is None:
            raise ValueError(
                "Solved variations require shaft states and measured speed"
            )

        dimensions = first.dimensions()
        previous = first
        for sample in self.samples[1:]:
            if sample.phase <= previous.phase or sample.time_s <= previous.time_s:
                raise ValueError("Time and phase must both increase strictly")
            if sample.dimensions() != dimensions:
                raise ValueError("Channel presence and dimensions must remain constant")
            previous = sample
