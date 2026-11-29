"""Unit tests for golf address position joint norm audit (#15297)."""

from __future__ import annotations

import math

import pytest

from src.shared.python.motion_matching.address_position_audit import (
    AddressPositionReport,
    BeforeAfterAddressComparison,
    audit_address_posture,
    compare_address_before_after,
    load_golf_address_norms,
)

pytestmark = pytest.mark.unit

REQUIRED_JOINTS = (
    "trail_shoulder_axial_rotation_deg",
    "lead_shoulder_axial_rotation_deg",
    "trail_shoulder_elevation_deg",
    "lead_shoulder_elevation_deg",
    "trail_elbow_flexion_deg",
    "lead_elbow_flexion_deg",
    "trail_forearm_pronation_deg",
    "lead_forearm_pronation_deg",
    "trail_wrist_flexion_deg",
    "lead_wrist_flexion_deg",
    "lumbar_flexion_deg",
    "thoracic_flexion_deg",
    "hip_flexion_deg",
    "knee_flexion_deg",
    "ankle_dorsiflexion_deg",
)


def _mid_range_angles() -> dict[str, float]:
    """Return mid-norm-band angles for every required address joint."""
    norms = load_golf_address_norms()
    return {
        name: 0.5 * (spec.norm_min_deg + spec.norm_max_deg)
        for name, spec in norms.joints.items()
    }


def test_load_golf_address_norms_has_required_joints() -> None:
    """Norms config loads with schema v1, deg units, and all 15 joints."""
    norms = load_golf_address_norms()
    assert norms.schema_version == "golf-address-norms-v1"
    assert norms.units == "deg"
    assert norms.provenance
    for joint in REQUIRED_JOINTS:
        assert joint in norms.joints
        spec = norms.joints[joint]
        assert (
            spec.rom_min_deg
            <= spec.norm_min_deg
            <= spec.norm_max_deg
            <= spec.rom_max_deg
        )
        assert spec.min_limit_margin_deg > 0.0


def test_audit_address_posture_passes_mid_range() -> None:
    """Mid-range address posture passes with no outliers or limit risks."""
    angles = _mid_range_angles()
    report = audit_address_posture(angles, marker_residual_m=0.008)
    assert isinstance(report, AddressPositionReport)
    assert report.passed is True
    assert report.outlier_joints == []
    assert report.limit_risk_joints == []
    assert report.marker_residual_m == pytest.approx(0.008)
    payload = report.to_dict()
    assert payload["passed"] is True
    assert len(payload["rows"]) == len(REQUIRED_JOINTS)


def test_audit_flags_trail_shoulder_external_rotation_outlier() -> None:
    """Extreme trail shoulder external rotation is flagged with clear reason."""
    angles = _mid_range_angles()
    angles["trail_shoulder_axial_rotation_deg"] = -82.0
    report = audit_address_posture(angles, marker_residual_m=0.012)
    assert report.passed is False
    assert "trail_shoulder_axial_rotation_deg" in report.outlier_joints
    assert "trail_shoulder_axial_rotation_deg" in report.limit_risk_joints
    row = next(
        r for r in report.rows if r.joint_name == "trail_shoulder_axial_rotation_deg"
    )
    assert row.within_norm is False
    assert row.near_or_past_limit is True
    assert row.outlier_reason is not None
    assert "external rotation" in row.outlier_reason.lower()


def test_audit_flags_near_limit_margin() -> None:
    """Joint within min_limit_margin_deg of ROM limit is flagged as limit risk."""
    angles = _mid_range_angles()
    angles["knee_flexion_deg"] = 2.0
    report = audit_address_posture(angles)
    assert report.passed is False
    assert "knee_flexion_deg" in report.limit_risk_joints


def test_audit_fail_closed_on_non_finite_or_missing_joint() -> None:
    """Non-finite angles or missing required joints raise ValueError."""
    angles = _mid_range_angles()
    angles["hip_flexion_deg"] = math.nan
    with pytest.raises(ValueError, match="non-finite"):
        audit_address_posture(angles)

    incomplete = _mid_range_angles()
    del incomplete["ankle_dorsiflexion_deg"]
    with pytest.raises(ValueError, match="Missing"):
        audit_address_posture(incomplete)


def test_compare_address_before_after_residual_non_regression() -> None:
    """Before/after comparison tracks improved joints and residual non-regression."""
    before = _mid_range_angles()
    before["trail_shoulder_axial_rotation_deg"] = -78.0
    after = _mid_range_angles()

    comp = compare_address_before_after(
        before,
        after,
        before_residual_m=0.015,
        after_residual_m=0.012,
    )
    assert isinstance(comp, BeforeAfterAddressComparison)
    assert comp.before.passed is False
    assert comp.after.passed is True
    assert comp.residual_non_regression is True
    assert "trail_shoulder_axial_rotation_deg" in comp.improved_joints
    assert comp.to_dict()["residual_non_regression"] is True

    regressed = compare_address_before_after(
        before,
        after,
        before_residual_m=0.010,
        after_residual_m=0.025,
    )
    assert regressed.residual_non_regression is False
