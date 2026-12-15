"""TDD & DbC tests for UpstreamDrift#15297 address position review (Refs #15150)."""

from __future__ import annotations
import copy
import math
import pytest
from src.shared.python.motion_matching.address_position_audit import (
    AddressDiagnosticTelemetry,
    AddressPositionContractError,
    audit_address_posture as audit,
    classify_outlier_cause as classify,
    format_address_review_table as fmt,
    load_golf_address_joint_norms,
)

pytestmark = pytest.mark.unit

JOINTS = tuple(  # noqa: SIM905 - canonical 29 ISB keys
    "trail_shoulder_plane_of_elevation trail_shoulder_elevation trail_shoulder_axial_rotation lead_shoulder_plane_of_elevation lead_shoulder_elevation lead_shoulder_axial_rotation lead_elbow_flexion trail_elbow_flexion lead_forearm_pronation trail_forearm_pronation lead_wrist_flexion trail_wrist_flexion lead_wrist_deviation trail_wrist_deviation lead_scapula_elevation trail_scapula_elevation spine_flexion spine_lateral_bend spine_axial_rot lead_hip_flexion trail_hip_flexion lead_hip_adduction trail_hip_adduction lead_hip_rotation trail_hip_rotation lead_knee_flexion trail_knee_flexion lead_ankle_dorsiflexion trail_ankle_dorsiflexion".split()  # noqa: SIM905
)


def _nominal() -> dict[str, float]:
    norms = load_golf_address_joint_norms()
    return {k: float(norms[k].norm_deg) for k in JOINTS}


def _row(result: object, joint: str) -> object:
    return next(r for r in result.rows if r.joint_name == joint)  # type: ignore[attr-defined]


def _tele(**kw: float) -> AddressDiagnosticTelemetry:
    vals: dict[str, float] = {
        "neutral_frame_offset_deg": 1.0,
        "segment_length_error_m": 0.002,
        "local_marker_residual_m": 0.010,
        "neighbor_marker_residual_m": 0.010,
        "posture_prior_offset_deg": 2.0,
        "posture_weight": 0.05,
    }
    vals.update(kw)
    return AddressDiagnosticTelemetry(joint_name="x", **vals)  # type: ignore[arg-type]


def test_tv15297_01_complete_coverage_and_table() -> None:
    before, after = _nominal(), _nominal()
    before["trail_shoulder_axial_rotation"] = -62.3
    after["trail_shoulder_axial_rotation"] = -14.5
    r = audit(before, after, 0.0182, 0.0179, handedness="right")
    assert tuple(x.joint_name for x in r.rows) == JOINTS and r.passed is True
    assert r.marker_rms_before_m == pytest.approx(0.0182, abs=1e-12)
    assert r.marker_rms_after_m == pytest.approx(0.0179, abs=1e-12)
    table = fmt(r)
    assert (
        "trail_shoulder_axial_rotation" in table
        and "-62.3" in table
        and "-14.5" in table
    )


def test_tv15297_02_trail_shoulder_er_band_and_headroom() -> None:
    before, bad = _nominal(), _nominal()
    before["trail_shoulder_axial_rotation"] = -62.3
    bad["trail_shoulder_axial_rotation"] = -48.0
    failed = audit(before, bad, 0.0180, 0.0180)
    assert _row(failed, "trail_shoulder_axial_rotation").within_norm_band is False  # type: ignore[attr-defined]
    assert failed.passed is False
    good = _nominal()
    good["trail_shoulder_axial_rotation"] = -12.0
    ok = audit(before, good, 0.0180, 0.0178)
    row = _row(ok, "trail_shoulder_axial_rotation")
    assert row.within_norm_band is True and ok.passed is True  # type: ignore[attr-defined]
    assert row.after_deg - row.rom_min_deg >= 45.0  # type: ignore[attr-defined]


def test_tv15297_03_margin_gate_and_marker_override() -> None:
    before, after = _nominal(), _nominal()
    after["lead_wrist_deviation"] = 32.0  # margin 3 < 6 deg
    ov = {"lead_wrist_deviation": True}
    assert audit(before, after, 0.0150, 0.0150).passed is False
    weak = audit(
        before,
        after,
        0.0150,
        0.0150,
        marker_evidence_override=ov,
        marker_sensitivity_m_per_rad={"lead_wrist_deviation": 0.001},
    )
    assert weak.passed is False
    valid = audit(
        before,
        after,
        0.0150,
        0.0150,
        marker_evidence_override=ov,
        marker_sensitivity_m_per_rad={"lead_wrist_deviation": 0.018},
    )
    assert _row(valid, "lead_wrist_deviation").margin_ok is True  # type: ignore[attr-defined]


def test_tv15297_04_classifier_discriminates_four_causes() -> None:
    cases = [
        ({"neutral_frame_offset_deg": 45.0}, "frame_neutral_misalignment"),
        ({"segment_length_error_m": 0.026}, "segment_length"),
        (
            {"local_marker_residual_m": 0.028, "neighbor_marker_residual_m": 0.011},
            "marker_registration",
        ),
        ({"posture_prior_offset_deg": 35.0, "posture_weight": 0.0}, "fit_posture_term"),
    ]
    for kw, expected in cases:
        assert classify(_tele(**kw)) == expected


def test_tv15297_05_rms_non_regression_gate() -> None:
    r = audit(_nominal(), _nominal(), 0.0180, 0.0192)
    assert r.marker_rms_non_regression_ok is False and r.passed is False


def test_tv15297_06_bool_nan_missing_fail_closed() -> None:
    base = _nominal()

    def _bad(key: str, val: object) -> dict[str, float]:
        bad = dict(base)
        bad[key] = val  # type: ignore[assignment]
        return bad

    missing = dict(base)
    missing.pop("trail_ankle_dorsiflexion")
    for bad in [
        _bad("lead_knee_flexion", True),
        _bad("spine_flexion", math.nan),
        missing,
    ]:
        with pytest.raises(AddressPositionContractError):
            audit(bad, base, 0.018, 0.018)
    with pytest.raises(AddressPositionContractError):
        audit(base, base, 0.018, 0.018, handedness="sideways")  # type: ignore[arg-type]


def test_tv15297_07_determinism_no_mutation() -> None:
    before, after = _nominal(), _nominal()
    snap_b, snap_a = copy.deepcopy(before), copy.deepcopy(after)
    r1 = audit(before, after, 0.0175, 0.0174)
    assert r1 == audit(before, after, 0.0175, 0.0174)
    assert before == snap_b and after == snap_a
