"""Immutable swing family requests and Swing Library interchange (#17860 WP-11)."""

from __future__ import annotations

import math
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from .variation import (
    MAX_ABS_TORQUE_NM,
    MAX_ARC_LENGTH_SCALE,
    MAX_CHS_MPH,
    Identifier,
    SwingVariationSpec,
    _Record,
)

Positive = Annotated[float, Field(gt=0)]
Phase = Annotated[float, Field(ge=0, le=1)]
Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ExecutionStatus = Literal["not_run", "completed", "solver_failed"]
ValidityBadge = Literal["verified", "unverified", "diagnostic_failed"]
RetimingMode = Literal["uniform", "nonuniform"]


class SwingFamilySpec(_Record):
    """Six composable axes. Omit both speed controls for baseline timing."""

    club: Literal["driver", "7iron"]
    shaft_model: Literal["flexible"] = "flexible"
    target_chs_mph: float | None = Field(default=None, gt=0, le=135)
    tempo_scale: Positive | None = None
    lateral_shift_scale: Positive = 1.0
    arc_length_scale: float = Field(default=1.0, gt=0, le=MAX_ARC_LENGTH_SCALE)
    plane_tilt_deg: float = 0.0
    lag_delta_deg: float = 0.0
    face_rotation_scale: Positive = 1.0

    @model_validator(mode="after")
    def check_speed(self) -> Self:
        if self.target_chs_mph is not None and self.tempo_scale is not None:
            raise ValueError("target_chs_mph and tempo_scale are mutually exclusive")
        return self

    def accepts_spec_hash(self, digest: str) -> bool:
        """Check a bundle's spec hash against this request.

        WP-1 producers hash a SwingVariationSpec. Accept that digest only if
        this request changes nothing that spec cannot express. The club is
        not covered by it, so bind the shaft and record IDs separately.
        """
        if digest == self.content_sha256():
            return True
        changes = self.model_dump(exclude_defaults=True, exclude={"club"})
        if not changes.keys() <= SwingVariationSpec.model_fields.keys():
            return False
        return digest == SwingVariationSpec.model_validate(changes).content_sha256()


class AchievedParams(_Record):
    """Measured channels. An absent value never implies the requested value."""

    achieved_chs_mph: float | None = Field(default=None, gt=0, le=MAX_CHS_MPH)
    lateral_shift_scale: float | None = None
    arc_length_scale: Positive | None = None
    plane_tilt_deg: float | None = None
    lag_delta_deg: float | None = None
    face_rotation_scale: float | None = None
    achieved_peak_lag_phase: Phase | None = None
    achieved_release_phase: Phase | None = None
    peak_wrist_torque_nm: float | None = Field(default=None, ge=0, le=MAX_ABS_TORQUE_NM)
    min_friction_margin_n: float | None = None
    min_left_cop_margin_m: float | None = None
    min_right_cop_margin_m: float | None = None
    max_force_residual_n: float | None = Field(default=None, ge=0)
    max_moment_residual_nm: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_measurements(self) -> Self:
        if not self.model_dump(exclude_none=True):
            raise ValueError("Supply at least one measurement or omit achieved data")
        return self


class SwingLibraryRecord(_Record):
    """One immutable attempt. Admission is external to this wire contract."""

    schema_version: Literal["1.0"]
    record_id: Identifier
    requested_params: SwingFamilySpec
    achieved_params: AchievedParams | None
    shaft_model_id: Identifier
    operator_pipeline_version: Identifier
    unretimed_ref_id: Identifier
    achieved_retiming_alpha: Positive | None
    limiting_constraint: Identifier | None
    provenance_hash: Digest
    execution_status: ExecutionStatus
    validity_badge: ValidityBadge
    retiming_mode: RetimingMode
    admission_receipt_hash: Digest | None = None

    @model_validator(mode="after")
    def check_outcome(self) -> Self:
        completed = self.execution_status == "completed"
        verified = self.validity_badge == "verified"
        failed = self.validity_badge == "diagnostic_failed"
        if completed != (self.achieved_params is not None):
            raise ValueError("Only completed runs carry achieved parameters")
        if (completed and self.retiming_mode == "uniform") != (
            self.achieved_retiming_alpha is not None
        ):
            raise ValueError("Exactly uniform completed runs require measured alpha")
        if self.alpha_squared is not None and not math.isfinite(self.alpha_squared):
            raise ValueError("Squared retiming ratio must be finite")
        if self.execution_status == "not_run" and self.validity_badge != "unverified":
            raise ValueError("Unrun requests must be unverified")
        if self.execution_status == "solver_failed" and not failed:
            raise ValueError("Solver failure requires a failed diagnostic")
        if failed != (self.limiting_constraint is not None):
            raise ValueError("Failed diagnostics require a limiting constraint")
        if verified != (self.admission_receipt_hash is not None):
            raise ValueError("Only verified runs require an admission receipt")
        if verified and (
            self.achieved_params is None
            or self.achieved_params.achieved_chs_mph is None
        ):
            raise ValueError("Admission requires delivered speed")
        return self

    @property
    def alpha_squared(self) -> float | None:
        """Uniform-time diagnostic relative to this variant's unretimed reference."""
        alpha = self.achieved_retiming_alpha
        return None if alpha is None else alpha * alpha
