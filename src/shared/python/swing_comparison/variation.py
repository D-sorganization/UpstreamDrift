"""Versioned, engine-independent exchange contract for swing variations (#17860).

Read JSON with SwingVariationBundle.model_validate_json. Coordinates use the
baseline model's generalized coordinate order and SI units (m, rad, s, N.m).
Clubhead speed uses tagged mph fields for the request and achieved result.
The achieved_chs_mps property exposes the measured speed in SI. A fixture is
synthetic and must be watermarked by consumers, regardless of validity.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator, validate_call

Identifier = Annotated[str, Field(pattern=r"\S")]

MAX_ABS_COORDINATE = 1e4
MAX_ABS_TORQUE_NM = 1e5
MAX_ARC_LENGTH_SCALE = 10.0
MAX_CHS_MPH = 268.0
MAX_TIME_S = 60.0
MPH_TO_MPS = 0.44704

_ElapsedTime = Annotated[float, Field(ge=0, le=MAX_TIME_S)]
_ArcScale = Annotated[float, Field(gt=0, le=MAX_ARC_LENGTH_SCALE)]
_ClubheadSpeed = Annotated[float, Field(gt=0, le=MAX_CHS_MPH)]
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


class SwingVariationSpec(_Record):
    """Prescribe a speed target or a body tempo multiplier for a flexible shaft.

    Omit both to keep baseline timing. The arc scale is relative to the
    baseline grip-center backswing length. Use content_sha256() as spec_hash.
    """

    target_chs_mph: _ClubheadSpeed | None = None
    tempo_scale: float | None = Field(default=None, gt=0)
    arc_length_scale: _ArcScale = 1.0
    shaft_model: Literal["flexible"] = "flexible"

    @model_validator(mode="after")
    def validate_speed_mode(self) -> Self:
        """A target speed requires solving for tempo instead of prescribing it."""
        if self.target_chs_mph is not None and self.tempo_scale is not None:
            raise ValueError("target_chs_mph and tempo_scale are mutually exclusive")
        return self


def _check_event_order(top_index: int, impact_index: int, count: int) -> None:
    if not 0 < top_index < impact_index < count:
        raise ValueError("Expected address before top before impact within samples")


@validate_call(config=ConfigDict(strict=True, allow_inf_nan=False))
def normalized_phase(
    times_s: tuple[_ElapsedTime, ...], *, top_index: int, impact_index: int
) -> tuple[float, ...]:
    """Map a strictly increasing address-to-finish time grid to v1 phase.

    Interpolate elapsed time within each event interval. The v1 fixture
    anchors top at 0.5 and impact at 0.8. If impact ends the record it
    takes the final phase of 1. This alignment is for comparing paths,
    not for differentiating trajectories across event boundaries.
    """
    last = len(times_s) - 1
    _check_event_order(top_index, impact_index, len(times_s))
    if any(a >= b for a, b in pairwise(times_s)):
        raise ValueError("Elapsed times must increase strictly")

    anchors = [(0, 0.0), (top_index, 0.5)]
    if impact_index < last:
        anchors.append((impact_index, 0.8))
    anchors.append((last, 1.0))

    phases = [0.0]
    for (start, left), (end, right) in pairwise(anchors):
        duration = times_s[end] - times_s[start]
        for index in range(start + 1, end):
            fraction = (times_s[index] - times_s[start]) / duration
            phases.append(left + fraction * (right - left))
        phases.append(right)
    if any(a >= b for a, b in pairwise(phases)):
        raise ValueError("Time samples collapse to indistinguishable phases")
    return tuple(phases)


class SwingLoads(_Record):
    """Net joint torques ordered by the baseline's actuated degrees of freedom."""

    joint_torques_nm: TorqueVector


class SwingSample(_Record):
    """One frame on both the elapsed-time and normalized phase axes."""

    time_s: _ElapsedTime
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
    arc_length_scale: _ArcScale
    achieved_chs_mph: _ClubheadSpeed | None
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
        if self.top_index is None or self.impact_index is None:
            raise ValueError("A trajectory requires top and impact indices")
        _check_event_order(self.top_index, self.impact_index, len(self.samples))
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
