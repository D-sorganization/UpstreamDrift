"""Constrained inverse-dynamics admission of completed flexible swings (#17891)."""

import math
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from src.shared.python.biomechanics.ground_reaction import center_of_pressure
from src.shared.python.motion_matching.force_nullspace import FrictionCone
from src.shared.python.motion_matching.strength_surface import StrengthSurface

from .swing_family import Digest, Positive, SwingLibraryRecord
from .variation import Identifier, SwingSample, SwingVariationBundle, _Record

Vector = tuple[float, float, float]
Grid = tuple[tuple[float, ...], ...]
Magnitude = Annotated[float, Field(ge=0)]
BALANCE_TOLERANCE = 1e-6  # WP-6 absolute equality tolerance in N and N m


class Support(_Record):
    mu: Positive = Field(le=2)
    half_length_m: Positive
    half_width_m: Positive


class Foot(_Record):
    """World Z up, plane z=0. Moments about world origin, yaw from +X."""

    touching: bool
    force_n: Vector
    moment_nm: Vector
    centre_m: tuple[float, float]
    yaw_rad: float

    def violation(self, support: Support) -> str | None:
        if not self.touching or self.force_n[2] == 0:
            return "unloaded" if any(self.force_n + self.moment_nm) else None
        cone = FrictionCone((0, 1, 2), np.eye(3), support.mu)
        normal, margin = cone.margins(np.asarray(self.force_n))
        if normal < 0:
            return "normal"
        if not math.isfinite(margin) or margin < 0:
            return "friction"
        point = center_of_pressure(self.force_n, self.moment_nm, min_fz=0)
        if point is None:
            return "cop"
        x, y = point[:2] - self.centre_m
        c, s = math.cos(self.yaw_rad), math.sin(self.yaw_rad)
        if not (
            abs(c * x + s * y) <= support.half_length_m
            and abs(c * y - s * x) <= support.half_width_m
        ):
            return "cop"
        return None


class Frame(_Record):
    """Independent root wrench demand after accounting for non-ground loads."""

    time_s: Magnitude
    required_force_n: Vector
    required_moment_nm: Vector
    left: Foot
    right: Foot
    velocity_rad_s: tuple[float, ...]


class Joint(_Record):
    """One measured strength surface per actuator, indexed into body_q."""

    index: int = Field(ge=0)
    source: Identifier
    angle_rad: tuple[float, ...]
    velocity_rad_s: tuple[float, ...]
    positive_nm: Grid
    negative_nm: Grid


def _within(value: float, limit: float) -> bool:
    """Inclusive limit, up to the float rounding WP-20 also allows."""
    return value <= limit or math.isclose(value, limit, rel_tol=1e-12)


class Halving(_Record):
    """Serialized WP-20 report. Reject a falsely empty failure list."""

    club: Literal["driver", "iron7"]
    step_s: Positive
    step_limit_s: Positive
    speed_change_mph: Magnitude
    strain_change: Magnitude
    load_changes: tuple[Magnitude, ...] = Field(min_length=1)
    failures: tuple[str, ...]

    def passes(self) -> bool:
        return (
            not self.failures
            and _within(self.step_s, self.step_limit_s)
            and _within(self.speed_change_mph, 0.05)
            and _within(self.strain_change, 0.02)
            and _within(max(self.load_changes), 0.03)
        )


class Evidence(_Record):
    """Bind every constraint, calibration and frame to this exact attempt."""

    schema_version: Literal["1.0"] = "1.0"
    record_hash: Digest
    bundle_hash: Digest
    load_sharing_model: Identifier
    left: Support
    right: Support
    halving: Halving
    bounds: tuple[tuple[float, float], ...]
    joints: tuple[Joint, ...] = Field(min_length=1)
    frames: tuple[Frame, ...] = Field(min_length=1)


def _bind(row: SwingLibraryRecord, run: SwingVariationBundle, proof: Evidence) -> None:
    spec = row.requested_params
    if (
        row.execution_status != "completed"
        or row.validity_badge != "unverified"
        or row.achieved_params is None
        or run.achieved_chs_mph is None
        or row.achieved_params.achieved_chs_mph != run.achieved_chs_mph
        or row.record_id != run.bundle_id
        or row.shaft_model_id != run.shaft_model_id
        or spec.arc_length_scale != run.arc_length_scale
        or not spec.accepts_spec_hash(run.spec_hash)
        or run.source != "solver"
        or row.content_sha256() != proof.record_hash
        or run.content_sha256() != proof.bundle_hash
        or proof.halving.club != ("iron7" if spec.club == "7iron" else "driver")
    ):
        raise ValueError("Expected evidence bound to this unverified solver result")
    size, _, count = run.samples[0].dimensions()
    indices = {joint.index for joint in proof.joints}
    if (
        len(proof.bounds) != size
        or any(lo > hi for lo, hi in proof.bounds)
        or len(indices) != count
        or len(proof.joints) != count
        or max(indices) >= size
        or len(proof.halving.load_changes) != count
    ):
        raise ValueError("Invalid coordinate bounds or joint mapping")
    for sample, frame in zip(run.samples, proof.frames, strict=True):
        if frame.time_s != sample.time_s or len(frame.velocity_rad_s) != count:
            raise ValueError("Misaligned frame clock or velocity channels")


def _violation(
    sample: SwingSample,
    frame: Frame,
    proof: Evidence,
    profiles: tuple[StrengthSurface, ...],
) -> str | None:
    for side in ("left", "right"):
        reason = getattr(frame, side).violation(getattr(proof, side))
        if reason:
            return f"{side}.{reason}"
    for kind, required, left, right in (
        ("force", frame.required_force_n, frame.left.force_n, frame.right.force_n),
        (
            "moment",
            frame.required_moment_nm,
            frame.left.moment_nm,
            frame.right.moment_nm,
        ),
    ):
        total = tuple(a + b for a, b in zip(left, right, strict=True))
        if math.dist(required, total) > BALANCE_TOLERANCE:
            return f"{kind}_balance"
    for q, (lo, hi) in zip(sample.body_q, proof.bounds, strict=True):
        if not lo <= q <= hi:
            return "joint_limit"
    if sample.loads is None:
        raise ValueError("Missing actuator loads")
    for joint, profile, v, tau in zip(
        proof.joints,
        profiles,
        frame.velocity_rad_s,
        sample.loads.joint_torques_nm,
        strict=True,
    ):
        try:
            low, high = profile.bounds(sample.body_q[joint.index], v)
        except ValueError:
            return "uncalibrated"
        if not low <= tau <= high:
            return "torque_velocity"
    return None


def admit(
    record: SwingLibraryRecord, bundle: SwingVariationBundle, evidence: Evidence
) -> SwingLibraryRecord:
    """Return a new verified or diagnostic_failed record. Malformed evidence raises.

    The trusted solver must supply constrained active torques in profile order,
    native derivatives, an independent floating-base demand and both foot wrenches.
    """
    row = SwingLibraryRecord.model_validate(record.model_dump())
    run = SwingVariationBundle.model_validate(bundle.model_dump())
    proof = Evidence.model_validate(evidence.model_dump())
    _bind(row, run, proof)
    profiles = tuple(
        StrengthSurface(**j.model_dump(exclude={"index"})) for j in proof.joints
    )
    target = row.requested_params.target_chs_mph
    reported = row.achieved_params
    if reported is None:
        raise ValueError("Missing measured parameters")
    margins = (
        reported.min_friction_margin_n,
        reported.min_left_cop_margin_m,
        reported.min_right_cop_margin_m,
    )
    residuals = (reported.max_force_residual_n, reported.max_moment_residual_nm)
    limit = None
    if not proof.halving.passes():
        limit = "timestep_halving"
    elif any(x is not None and x < 0 for x in margins):
        limit = "reported_contact"
    elif any(x is not None and x > BALANCE_TOLERANCE for x in residuals):
        limit = "reported_balance"
    elif target is not None and (
        run.achieved_chs_mph is None or abs(run.achieved_chs_mph - target) > 0.1
    ):
        limit = "delivery_speed"
    else:
        for i, (sample, frame) in enumerate(
            zip(run.samples, proof.frames, strict=True)
        ):
            reason = _violation(sample, frame, proof, profiles)
            if reason:
                limit = f"frame[{i}].{reason}"
                break
    return SwingLibraryRecord.model_validate(
        row.model_dump()
        | {
            "validity_badge": "diagnostic_failed" if limit else "verified",
            "limiting_constraint": limit,
            "admission_receipt_hash": None if limit else proof.content_sha256(),
        }
    )
