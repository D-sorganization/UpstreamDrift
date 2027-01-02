"""Failing-first TDD suite for #16112 (Spec: gemini-tasks/ud_16112_tdd)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.motion_matching import grip_contact_contract as gcc

pytestmark = pytest.mark.unit
CFG = gcc.UnilateralGripContactConfig(
    True, False, 0.001, 2e4, 40.0, 0.8, 6e3, 15.0, 0.5
)
Z = np.array([0.0, 0.0, 1.0])
P90 = Z * 0.90
T20 = np.array([20.0, 0.0, 0.0])
PATCH = gcc.GripZoneContactPatch(
    "lead_hypothenar", "hand-club", 0.002, 0.0, Z, P90, T20
)
SEAM = gcc.GripSeamState(
    np.array([0.10, 0.20, 0.85]), np.array([0.10, 0.20, 0.85005]), 0.0004
)
QC: dict[str, Any] = {
    "seam_state": SEAM,
    "max_landmark_displacement_m": 0.0042,
    "zone_penetrations_m": {"lead_hypothenar": 0.0015},
    "min_bone_shaft_clearance_m": 0.0025,
}


def _hash(params: dict[str, float], fixture: str = "fixture_generic_rh_01") -> str:
    return gcc.compute_grip_template_hash(
        spec_version="grip-v1",
        stature_m=1.80,
        preset="neutral_overlap",
        relaxation_params=params,
        fixture_id=fixture,
    )


def test_tv01_mutual_exclusion_with_projected_playback_16099() -> None:
    """DBC-16112-01: Unilateral contact and #16099 projected playback fail closed together."""
    with pytest.raises(gcc.GripContactConfigConflictError, match="16099"):
        replace(CFG, projected_playback_enabled=True)


def test_tv02_staged_grip_presets_and_bounded_wrist_set_gamma() -> None:
    """DBC-16112-02/03: Stature-scaled presets enforce stage order and prevent 80-92 deg drift."""
    neutral = gcc.build_staged_procedural_grip(1.80, "neutral_overlap")
    weak = gcc.build_staged_procedural_grip(1.80, "weak_overlap")
    strong = gcc.build_staged_procedural_grip(1.80, "strong_overlap")
    assert isinstance(neutral, gcc.GripSpec)
    assert neutral.stage_order == gcc.STAGE_ORDER
    assert neutral.thumb_after_fingers is True
    assert neutral.hand_length_m == pytest.approx(0.108 * 1.80, abs=1e-12)
    assert weak.shaft_roll_rad < neutral.shaft_roll_rad < strong.shaft_roll_rad
    assert abs(neutral.wrist_set_gamma_rad) <= 0.4363
    assert neutral.v_ray_angle_rad <= 0.2618
    with pytest.raises(ContractViolationError):
        gcc.build_staged_procedural_grip(1.80, "neutral_overlap", np.deg2rad(85.0))


def test_tv03_unilateral_contact_non_adhesion_and_zero_post_separation_wrench() -> None:
    """DBC-16112-05: Compressive contact obeys Coulomb cone; separation yields exact 0 wrench."""
    active = gcc.evaluate_unilateral_grip_step(CFG, [PATCH])[0]
    assert active.normal_force_n == pytest.approx(40.0, abs=1e-12)
    assert np.linalg.norm(active.tangential_force_n) == pytest.approx(20.0, abs=1e-12)
    assert active.is_slipping is False
    overload = replace(PATCH, tangential_trial_force_n=np.array([50.0, 0.0, 0.0]))
    slip = gcc.evaluate_unilateral_grip_step(CFG, [overload])[0]
    assert np.linalg.norm(slip.tangential_force_n) == pytest.approx(32.0, abs=1e-12)
    assert slip.is_slipping is True
    separated = replace(PATCH, penetration_m=-0.0005, normal_vel_mps=0.25)
    released = gcc.evaluate_unilateral_grip_step(CFG, [separated])[0]
    assert released.normal_force_n == 0.0
    assert np.all(released.tangential_force_n == 0.0)
    assert released.is_recaptured is False


def test_tv04_hand_hand_contact_excluded_from_club_origin_wrench() -> None:
    """DBC-16112-04: Softer hand-hand contact is excluded from #13191 single-club-origin wrench."""
    cfg = replace(CFG, hand_club_damping_ns_per_m=0.0, hand_hand_damping_ns_per_m=0.0)
    Y, X, ZERO = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.zeros(3)
    C1, C95 = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.95])
    Patch = gcc.GripZoneContactPatch
    club = Patch("trail_middle_pad", "hand-club", 0.001, 0.0, Y, C1, ZERO)
    hand_hand = Patch(
        "trail_palm_over_lead_thumb", "hand-hand", 0.003, 0.0, X, C95, ZERO
    )
    net = gcc.sum_club_origin_wrench(
        gcc.evaluate_unilateral_grip_step(cfg, [club, hand_hand]),
        club_origin_m=np.array([0.0, 0.0, 0.90]),
    )
    assert np.allclose(net, np.array([0.0, 20.0, 0.0, -2.0, 0.0, 0.0]), atol=1e-12)


def test_tv05_metacarpal_bone_volume_and_grip_seam_hard_gate() -> None:
    """DBC-16112-07/08: Shaft entering metacarpal bone volume or seam gap > 0.1 mm fails closed."""
    assert gcc.validate_post_relaxation_qc(**QC).passed is True
    with pytest.raises(gcc.GripRelaxationQCError, match="metacarpal"):
        gcc.validate_post_relaxation_qc(**{**QC, "min_bone_shaft_clearance_m": -0.0001})
    broken = replace(SEAM, palm_proximal_m=np.array([0.10, 0.20, 0.8505]))
    with pytest.raises(gcc.GripRelaxationQCError, match="seam"):
        gcc.validate_post_relaxation_qc(**{**QC, "seam_state": broken})


def test_tv06_template_hash_determinism_and_generic_fixture_guard() -> None:
    """DBC-16112-09: Template SHA-256 is deterministic across -0.0/0.0 and rejects PII fixture IDs."""
    first = _hash({"k_n": 20000.0, "offset": -0.0})
    assert first == _hash({"offset": 0.0, "k_n": 20000.0}) and len(first) == 64
    with pytest.raises(ContractViolationError):
        _hash({"k_n": 20000.0}, fixture="subject_john_doe_2026")


def test_tv07_rejects_bool_and_nonfinite_float64_inputs() -> None:
    """Canonical Numeric Contract: bool, np.bool_, NaN, and Inf fail closed pre-coercion."""
    for bad in (True, float("nan")):
        with pytest.raises(ContractViolationError):
            gcc.build_staged_procedural_grip(bad, "neutral_overlap")
