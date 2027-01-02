"""Grip contact contracts (#16112, Spec: gemini-tasks/ud_16112_tdd)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from src.shared.python.contracts import ContractViolationError, require

STAGE_ORDER = ("STAGE_1_LEAD_DIAGONAL", "STAGE_2_LEAD_CURL", "STAGE_3_TRAIL_SEAT")
PRESETS = ("neutral_overlap", "weak_overlap", "strong_overlap")
CONTACT_KINDS = ("hand-club", "hand-hand")
ACTIVE_PRELOAD_ZONE_IDS = frozenset({"lead_hypothenar", "trail_middle_pad"})
GENERIC_FIXTURE_PATTERN = re.compile(r"^fixture_[a-z0-9_]+$")
_PRESET = {
    "neutral_overlap": (0.0, (-0.0873, 0.0873), 1.0),
    "weak_overlap": (-0.2618, (-0.4363, -0.0873), 1.15),
    "strong_overlap": (0.2618, (0.0873, 0.5236), 0.90),
}


class GripContactConfigConflictError(ContractViolationError):
    """Raised when mutually exclusive grip contact modes are enabled together."""


class GripRelaxationQCError(ContractViolationError):
    """Raised when post-relaxation grip QC violates a hard invariant."""


def _finite(value: object, name: str, shape: tuple[int, ...] = ()) -> Any:
    """Return value as a finite float64 array of the given shape, rejecting bool."""
    require(not isinstance(value, (bool, np.bool_)), f"{name} must not be bool", value)
    array = np.asarray(value, dtype=np.float64)
    require(array.shape == shape, f"{name} shape", value)
    require(bool(np.all(np.isfinite(array))), f"{name} finite", value)
    return float(array) if shape == () else array


def _gate(ok: bool, message: str) -> None:
    if not ok:
        raise GripRelaxationQCError("invariant", message)


@dataclass(frozen=True)
class GripSpec:
    """Stature-scaled, preset-driven staged procedural grip specification."""

    stature_m: float
    preset: str
    hand_length_m: float
    hand_breadth_m: float
    shaft_roll_rad: float
    wrist_set_gamma_rad: float
    v_ray_angle_rad: float
    effort_bias: float
    stage_order: tuple[str, str, str] = STAGE_ORDER
    thumb_after_fingers: bool = True


@dataclass(frozen=True)
class UnilateralGripContactConfig:
    """Unilateral compliant contact parameters, exclusive with #16099 playback."""

    unilateral_contact_enabled: bool
    projected_playback_enabled: bool
    dt_s: float
    hand_club_stiffness_n_per_m: float
    hand_club_damping_ns_per_m: float
    hand_club_friction: float
    hand_hand_stiffness_n_per_m: float
    hand_hand_damping_ns_per_m: float
    hand_hand_friction: float

    def __post_init__(self) -> None:
        """Enforce DBC-16112-01/04 mode exclusion and positive parameters."""
        if self.unilateral_contact_enabled and self.projected_playback_enabled:
            raise GripContactConfigConflictError(
                "pre-condition", "conflicts with #16099 projected playback"
            )
        for value in (
            self.dt_s,
            self.hand_club_stiffness_n_per_m,
            self.hand_hand_stiffness_n_per_m,
            self.hand_club_friction,
            self.hand_hand_friction,
        ):
            require(_finite(value, "param") > 0.0, "param", value)
        for value in (self.hand_club_damping_ns_per_m, self.hand_hand_damping_ns_per_m):
            require(_finite(value, "damping") >= 0.0, "damping", value)
        require(
            self.hand_hand_stiffness_n_per_m < self.hand_club_stiffness_n_per_m,
            "hand-hand softer than hand-club",
        )


@dataclass(frozen=True)
class GripZoneContactPatch:
    """One grip-zone contact patch with signed penetration and trial friction."""

    zone_id: str
    contact_kind: Literal["hand-club", "hand-hand"]
    penetration_m: float
    normal_vel_mps: float
    normal_unit: np.ndarray
    contact_point_m: np.ndarray
    tangential_trial_force_n: np.ndarray

    def __post_init__(self) -> None:
        """Enforce finite geometry and a unit contact normal."""
        require(bool(self.zone_id), "zone_id", self.zone_id)
        require(self.contact_kind in CONTACT_KINDS, "contact_kind", self.contact_kind)
        _finite(self.penetration_m, "penetration_m")
        _finite(self.normal_vel_mps, "normal_vel_mps")
        normal = _finite(self.normal_unit, "normal_unit", (3,))
        require(bool(np.isclose(np.linalg.norm(normal), 1.0, atol=1e-9)), "unit normal")
        _finite(self.contact_point_m, "contact_point_m", (3,))
        _finite(self.tangential_trial_force_n, "trial force", (3,))


@dataclass(frozen=True)
class EvaluatedGripContactPatch:
    source: GripZoneContactPatch
    normal_force_n: float
    tangential_force_n: np.ndarray
    is_slipping: bool
    is_recaptured: bool
    include_in_club_wrench: bool


@dataclass(frozen=True)
class GripSeamState:
    wrist_distal_m: np.ndarray
    palm_proximal_m: np.ndarray
    rotation_error_rad: float


@dataclass(frozen=True)
class GripRelaxationQCReport:
    passed: bool


def build_staged_procedural_grip(
    stature_m: float, preset: str, wrist_set_gamma_rad: float = 0.0
) -> GripSpec:
    """Build a stature-scaled staged grip spec for a named overlap preset."""
    stature = _finite(stature_m, "stature_m")
    require(1.4 <= stature <= 2.2, "stature_m range", stature_m)
    require(preset in PRESETS, "preset", preset)
    gamma = _finite(wrist_set_gamma_rad, "wrist_set_gamma_rad")
    require(abs(gamma) <= 0.4363, "gamma (#13757)", gamma)
    roll, _, effort = _PRESET[preset]
    v_ray = 0.10 + 0.2 * abs(roll) + 0.1 * abs(gamma)
    return GripSpec(
        stature, preset, 0.108 * stature, 0.045 * stature, roll, gamma, v_ray, effort
    )


def _solve_patch(
    config: UnilateralGripContactConfig, patch: GripZoneContactPatch
) -> EvaluatedGripContactPatch:
    """Solve one unilateral patch: no adhesion, Coulomb cone clamping."""
    hand_club = patch.contact_kind == "hand-club"
    prefix = "club" if hand_club else "hand"
    stiffness = getattr(config, f"hand_{prefix}_stiffness_n_per_m")
    damping = getattr(config, f"hand_{prefix}_damping_ns_per_m")
    friction = getattr(config, f"hand_{prefix}_friction")
    delta = max(0.0, patch.penetration_m)
    normal_force = (
        max(0.0, stiffness * delta + damping * patch.normal_vel_mps) if delta else 0.0
    )
    tangential = np.zeros(3, dtype=np.float64)
    slipping = False
    if normal_force > 0.0:
        trial = np.asarray(patch.tangential_trial_force_n, dtype=np.float64)
        trial_norm = float(np.linalg.norm(trial))
        cone = friction * normal_force
        tangential = -min(1.0, cone / (trial_norm + 1e-12)) * trial
        slipping = trial_norm > cone
    return EvaluatedGripContactPatch(
        patch, normal_force, tangential, slipping, False, hand_club
    )


def evaluate_unilateral_grip_step(
    config: UnilateralGripContactConfig,
    patches: Sequence[GripZoneContactPatch],
) -> tuple[EvaluatedGripContactPatch, ...]:
    """Solve one unilateral compliant contact step for all grip patches."""
    evaluated: list[EvaluatedGripContactPatch] = []
    for patch in patches:
        require(isinstance(patch, GripZoneContactPatch), "patch", type(patch))
        evaluated.append(_solve_patch(config, patch))
    return tuple(evaluated)


def sum_club_origin_wrench(
    evaluated: Sequence[EvaluatedGripContactPatch], club_origin_m: np.ndarray
) -> np.ndarray:
    """Sum the single-club-origin net wrench over hand-club patches (#13191)."""
    origin = _finite(club_origin_m, "club_origin_m", (3,))
    wrench = np.zeros(6, dtype=np.float64)
    for patch in evaluated:
        if not patch.include_in_club_wrench:
            continue
        force = patch.normal_force_n * patch.source.normal_unit
        wrench[:3] += force + patch.tangential_force_n
        wrench[3:] += np.cross(patch.source.contact_point_m - origin, force)
    return wrench


def validate_post_relaxation_qc(
    *,
    seam_state: GripSeamState,
    max_landmark_displacement_m: float,
    zone_penetrations_m: Mapping[str, float],
    min_bone_shaft_clearance_m: float,
) -> GripRelaxationQCReport:
    """Enforce GRIP-SEAM, displacement, banded penetration and bone clearance."""
    wrist = _finite(seam_state.wrist_distal_m, "wrist", (3,))
    palm = _finite(seam_state.palm_proximal_m, "palm", (3,))
    seam_m = float(np.linalg.norm(wrist - palm))
    seam_rad = _finite(seam_state.rotation_error_rad, "rotation")
    _gate(seam_m <= 1e-4, f"GRIP-SEAM seam gap {seam_m} m")
    _gate(seam_rad <= 1e-3, f"GRIP-SEAM seam rotation {seam_rad} rad")
    displacement = _finite(max_landmark_displacement_m, "max_landmark_displacement_m")
    _gate(displacement <= 0.008, f"landmark displacement {displacement} m")
    zones = zone_penetrations_m
    require(isinstance(zones, Mapping), "zones", type(zones))
    for zone_id, penetration in zones.items():
        value = _finite(penetration, f"zone[{zone_id}]")
        low, high = (
            (2e-4, 3.5e-3) if zone_id in ACTIVE_PRELOAD_ZONE_IDS else (0.0, 2e-3)
        )
        _gate(low <= value <= high, f"zone {zone_id} penetration {value} m")
    clearance = _finite(min_bone_shaft_clearance_m, "clearance")
    _gate(clearance > 0.0, f"metacarpal bone volume hit: clearance {clearance}")
    return GripRelaxationQCReport(passed=True)


def compute_grip_template_hash(
    *,
    spec_version: str,
    stature_m: float,
    preset: str,
    relaxation_params: Mapping[str, float],
    fixture_id: str,
) -> str:
    """Return the canonical SHA-256 provenance hash for a generic grip template."""
    require(
        isinstance(fixture_id, str) and bool(GENERIC_FIXTURE_PATTERN.match(fixture_id)),
        "generic fixture_id",
        fixture_id,
    )
    require(bool(relaxation_params), "relaxation_params", type(relaxation_params))
    params = {str(k): _finite(v, k) + 0.0 for k, v in relaxation_params.items()}
    stature = _finite(stature_m, "stature_m")
    payload = [spec_version, round(stature + 0.0, 9), preset, params]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
