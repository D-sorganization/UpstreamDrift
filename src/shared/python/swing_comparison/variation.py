"""Versioned, engine-independent exchange contract for swing variations (#17860).

Read JSON with SwingVariationBundle.model_validate_json. Coordinates use the
baseline model's generalized coordinate order and SI units (m, rad, s, N.m).
Clubhead speed is the one tagged exception: the wire field is achieved_chs_mph,
and the SI value is exposed by the achieved_chs_mps property. A fixture is
synthetic and must be watermarked by consumers, regardless of validity.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Identifier = Annotated[str, Field(pattern=r"\S")]

MAX_ABS_COORDINATE = 1e4
MAX_ABS_TORQUE_NM = 1e5
MAX_ARC_LENGTH_SCALE = 10.0
MAX_CHS_MPH = 268.0
MAX_TIME_S = 60.0
MPH_TO_MPS = 0.44704

_Coordinate = Annotated[float, Field(ge=-MAX_ABS_COORDINATE, le=MAX_ABS_COORDINATE)]
_Torque = Annotated[float, Field(ge=-MAX_ABS_TORQUE_NM, le=MAX_ABS_TORQUE_NM)]
Vector = Annotated[tuple[_Coordinate, ...], Field(min_length=1)]
TorqueVector = Annotated[tuple[_Torque, ...], Field(min_length=1)]


class ValidityStatus(StrEnum):
    """Physical interpretation of the supplied data, independent of its source."""

    DYNAMICALLY_CONSISTENT = "dynamically_consistent"
    MODEL_DEPENDENT = "model_dependent"
    KINEMATIC_PREVIEW_ONLY = "kinematic_preview_only"
    SOLVER_FAILED = "solver_failed"


def _canonical(value: Any) -> Any:
    """Collapse -0.0 to 0.0 recursively so equal records serialize identically."""
    if isinstance(value, float):
        return 0.0 if value == 0 else value
    if isinstance(value, dict):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


class _Record(BaseModel):
    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    def to_canonical_json(self) -> str:
        """Deterministic JSON: sorted keys, compact separators, no NaN or -0.0."""
        return json.dumps(
            _canonical(self.model_dump(mode="json")),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def content_sha256(self) -> str:
        """Lowercase SHA-256 of to_canonical_json, for content-addressed provenance."""
        return hashlib.sha256(self.to_canonical_json().encode("utf-8")).hexdigest()


class SwingLoads(_Record):
    """Net joint torques ordered by the baseline's actuated degrees of freedom."""

    joint_torques_nm: TorqueVector


Vec3 = tuple[float, float, float]
Wrench = tuple[float, float, float, float, float, float]


class AllocatedLoads(SwingLoads):
    """World forces (N) and moments (N m) about the common grip point."""

    validity: Literal["model_dependent"]
    sharing_model: Literal["minimum_effort_coulomb_v1"]
    grip_point_m: Vec3
    left_wrench: Wrench
    right_wrench: Wrench
    left_grf_n: Vec3
    right_grf_n: Vec3


class SwingSample(_Record):
    """One frame on both the elapsed-time and normalized phase axes."""

    time_s: float = Field(ge=0, le=MAX_TIME_S)
    phase: float = Field(ge=0, le=1)
    body_q: Vector
    shaft_q: Vector | None
    loads: AllocatedLoads | SwingLoads | None

    def dimensions(self) -> tuple[int, int, int]:
        """Zero denotes an absent channel. Present vectors must be nonempty."""
        return (
            len(self.body_q),
            len(self.shaft_q) if self.shaft_q else 0,
            len(self.loads.joint_torques_nm) if self.loads else 0,
        )


class SwingVariationBundle(_Record):
    """A single variation with measured pre-contact speed and indexed events.

    spec_hash is the lowercase SHA-256 hex digest supplied by the spec producer;
    content_sha256() independently digests this record's canonical JSON.
    arc_length_scale is the requested grip-center backswing arc ratio.
    A failed solve carries only metadata and a reason, with no event indices.
    """

    schema_version: Literal["1.0"]
    bundle_id: Identifier
    baseline_id: Identifier
    shaft_model: Literal["flexible"]
    shaft_model_id: Identifier
    spec_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    source: Literal["fixture", "solver", "measured"]
    validity: ValidityStatus
    arc_length_scale: float = Field(gt=0, le=MAX_ARC_LENGTH_SCALE)
    achieved_chs_mph: float | None = Field(gt=0, le=MAX_CHS_MPH)
    failure_reason: Identifier | None
    samples: tuple[SwingSample, ...]
    top_index: int | None
    impact_index: int | None

    @property
    def achieved_chs_mps(self) -> float | None:
        """Clubhead speed in SI m/s; the wire field is tagged imperial mph."""
        if self.achieved_chs_mph is None:
            return None
        return self.achieved_chs_mph * MPH_TO_MPS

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

        allocated = isinstance(first.loads, AllocatedLoads)
        if allocated and self.validity is not ValidityStatus.MODEL_DEPENDENT:
            raise ValueError("Allocated loads require model-dependent validity")
        dimensions = first.dimensions()
        previous = first
        for sample in self.samples[1:]:
            if sample.phase <= previous.phase or sample.time_s <= previous.time_s:
                raise ValueError("Time and phase must both increase strictly")
            if sample.dimensions() != dimensions or (
                isinstance(sample.loads, AllocatedLoads) != allocated
            ):
                raise ValueError("Channel presence and dimensions must remain constant")
            previous = sample


class SwingVariationSet(_Record):
    """A nonempty collection of variations sharing one baseline and schema."""

    schema_version: Literal["1.0"]
    baseline_id: Identifier
    bundles: tuple[SwingVariationBundle, ...]

    @model_validator(mode="after")
    def validate_members(self) -> Self:
        """Reject empty sets, duplicate ids, and mixed baselines or schemas."""
        if not self.bundles:
            raise ValueError("A variation set requires at least one bundle")
        seen: set[str] = set()
        for bundle in self.bundles:
            if bundle.bundle_id in seen:
                raise ValueError(f"Duplicate bundle_id: {bundle.bundle_id}")
            seen.add(bundle.bundle_id)
            if bundle.baseline_id != self.baseline_id:
                raise ValueError(f"Bundle {bundle.bundle_id} has a foreign baseline_id")
            if bundle.schema_version != self.schema_version:
                raise ValueError(
                    f"Bundle {bundle.bundle_id} has a foreign schema_version"
                )
        return self
