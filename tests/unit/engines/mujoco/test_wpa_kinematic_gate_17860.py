"""Fail-closed arm/wrist refit & kinematic gate (Refs #17860 WP-A, Panel th_3cbacb8122f3)."""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.refit_kinematic_gate import (  # noqa: E402
    CLOSURE_TOL_MM,
    CLUB_CARRY_TOL_MM,
    REQUIRED_EVENTS,
    CanonicalReference,
    CanonicalRefitConfig,
    KinematicGateTolerances,
    RefitGateError,
    _check_gate_values,
    _seal_receipt,
    derive_tolerances_from_repeatability,
    detect_swing_events,
    diagnose_grip_and_wrist_axes,
    diagnostic_watermark_stamp,
    refit_and_gate_swing,
    render_verified_preview_mp4,
    trajectory_sha256,
    verify_refit_receipt,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (  # noqa: E402
    apply_skinned_hand_wrists,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(300)]
ROOT = Path(__file__).resolve().parents[4]
STALE_FIXTURE = ROOT / "tests/fixtures/club_face/swing_q_driver.npz"
FB_SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
CANONICAL_BUNDLE = (
    ROOT
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


@pytest.fixture(scope="module")
def canonical_inputs() -> tuple[dict[str, Any], dict[str, Any], np.ndarray, float]:
    with np.load(CANONICAL_BUNDLE) as bundle:
        spec_from = json.loads(bytes(bundle["spec"]))
        q_sub = bundle["reference_q"].astype(float)[::50].copy()
        dt_s = float(bundle["target_time_s"][50] - bundle["target_time_s"][0])
    return spec_from, apply_skinned_hand_wrists(spec_from), q_sub, dt_s


@pytest.fixture(scope="module")
def canonical_gated(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
) -> tuple[np.ndarray, dict[str, Any]]:
    spec_from, spec_to, q_sub, dt_s = canonical_inputs
    cfg = CanonicalRefitConfig(dt_s=dt_s)
    return refit_and_gate_swing(spec_from, spec_to, q_sub, config=cfg)


def test_stale_swing_q_driver_refused_with_no_mp4(tmp_path: Path) -> None:
    """Negative test FIRST (WP-A #1): stale swing_q_driver.npz fails closed with NO .mp4."""
    spec_from = json.loads(FB_SPEC.read_text(encoding="utf-8"))
    spec_to = apply_skinned_hand_wrists(spec_from)
    q_stale = np.load(STALE_FIXTURE)["q"].astype(float)[::60]
    out_mp4, calls = tmp_path / "stale_driver_preview.mp4", []

    with pytest.raises(RefitGateError) as exc_info:
        refit_and_gate_swing(
            spec_from, spec_to, q_stale, config=CanonicalRefitConfig(dt_s=0.12)
        )

    rec = exc_info.value.receipt
    assert rec is not None and rec["passed"] is False
    assert (
        rec["max_closure_refit_mm"] > CLOSURE_TOL_MM
        or rec["max_club_carry_mm"] > CLUB_CARRY_TOL_MM
    )
    with pytest.raises(RefitGateError):
        render_verified_preview_mp4(
            spec_to, q_stale, out_mp4, rec, encode_fn=lambda p, _q: calls.append(p)
        )
    assert not out_mp4.exists() and calls == []


def test_diagnose_grip_and_wrist_axes_before_shoulder_motion(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
) -> None:
    spec_from, spec_to, _, _ = canonical_inputs
    diag = diagnose_grip_and_wrist_axes(spec_from, spec_to)
    assert diag.has_skinned_hand_wrists is True
    assert diag.lead_wrist_shift_mm > 50.0 and diag.trail_wrist_shift_mm > 50.0
    assert set(diag.wrist_zero_to_cuff_deg) == {"lead", "trail"}
    assert all(val > 0.0 for val in diag.wrist_zero_to_cuff_deg.values())


def test_canonical_warm_start_passes_gate_and_renders_verified_mp4(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
    tmp_path: Path,
) -> None:
    spec_from, spec_to, q_sub, dt_s = canonical_inputs
    q_refit, rec = canonical_gated
    assert rec["passed"] is True
    assert rec["max_closure_refit_mm"] <= CLOSURE_TOL_MM
    assert rec["max_club_carry_mm"] <= CLUB_CARRY_TOL_MM
    assert set(rec["events"]) == set(REQUIRED_EVENTS)
    assert rec["tolerances_source"] == "frozen_measured_canonical_v2"
    meas = rec["tolerances_measurements"]
    assert set(meas) == set(rec["tolerances"])
    assert all(0.0 <= meas[k] <= rec["tolerances"][k] for k in rec["tolerances"])
    out_mp4 = tmp_path / "driver_base_verified.mp4"
    render_verified_preview_mp4(
        spec_to,
        q_refit,
        out_mp4,
        rec,
        encode_fn=lambda p, _q: p.write_bytes(b"ok"),
        canonical=CanonicalReference(spec=spec_from, trajectory_q=q_sub, dt_s=dt_s),
        allowed_root=tmp_path,
    )
    assert out_mp4.exists()


def test_no_override_hash_bound_gate_rejects_tampering_and_flips(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
    tmp_path: Path,
) -> None:
    _, spec_to, _, _ = canonical_inputs
    q_refit, rec = canonical_gated
    for fn in (verify_refit_receipt, render_verified_preview_mp4):
        assert not any(
            k in p
            for p in inspect.signature(fn).parameters
            for k in ("override", "force", "skip")
        )

    q_bad = q_refit.copy()
    q_bad[0, 10] += 0.05
    out_mp4 = tmp_path / "tampered.mp4"
    with pytest.raises(RefitGateError, match="trajectory_sha256"):
        render_verified_preview_mp4(
            spec_to, q_bad, out_mp4, rec, encode_fn=lambda p, _q: p.write_bytes(b"x")
        )
    assert not out_mp4.exists()

    spec_shaft = copy.deepcopy(spec_to)
    spec_shaft["club"]["shaft"] = {"model": "chain", "flex": "TX"}
    with pytest.raises(RefitGateError, match="sha256"):
        verify_refit_receipt(rec, model_spec=spec_shaft, trajectory_q=q_refit)

    for key, bad_val in (
        ("max_closure_refit_mm", 2.5),
        ("max_club_carry_mm", 2.5),
        ("max_trail_elbow_swivel_deg", 45.0),
        ("max_joint_vel_jump_deg_s", 2500.0),
    ):
        forged = copy.deepcopy(rec)
        forged[key] = bad_val
        forged["receipt_sha256"] = _seal_receipt(forged)
        with pytest.raises(RefitGateError):
            verify_refit_receipt(forged, model_spec=spec_to, trajectory_q=q_refit)


def test_diagnostic_watermark_stamp_marks_failures_wip(
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
) -> None:
    _, rec = canonical_gated
    failed = {
        **rec,
        "passed": False,
        "max_closure_refit_mm": 46.008,
        "max_club_carry_mm": 23.088,
    }
    stamp = diagnostic_watermark_stamp(failed)
    assert "WIP / diagnostic" in stamp and "46.008" in stamp and "23.088" in stamp
    assert "verified" not in stamp.lower()


def test_config_and_tolerance_contracts_fail_closed(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
) -> None:
    _, spec_to, _, _ = canonical_inputs
    q_refit, rec = canonical_gated
    with pytest.raises(ValueError, match="stay_weight"):
        CanonicalRefitConfig(stay_weight=0.0)
    with pytest.raises(ValueError, match="max_shoulder_center_mm"):
        KinematicGateTolerances(max_shoulder_center_mm=999.0)
    forged = copy.deepcopy(rec)
    forged["failures"] = ["injected failure"]
    forged["receipt_sha256"] = _seal_receipt(forged)
    with pytest.raises(RefitGateError, match="did not pass"):
        verify_refit_receipt(forged, model_spec=spec_to, trajectory_q=q_refit)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stay_weight": True},
        {"stay_weight": float("nan")},
        {"stay_weight": float("inf")},
        {"stay_weight": "1.5"},
        {"stay_weight": 10**400},
        {"dt_s": True},
        {"dt_s": 0.0},
        {"alignment_weight": -1.0},
        {"alignment_weight": float("nan")},
    ],
)
def test_refit_config_rejects_bool_nan_inf_and_wrong_types(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError):
        CanonicalRefitConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_wrist_center_mm": True},
        {"max_wrist_center_mm": float("nan")},
        {"max_wrist_center_mm": float("inf")},
        {"max_wrist_center_mm": "3"},
        {"max_wrist_center_mm": 10**400},
        {"max_wrist_center_mm": 0.0},
        {"max_wrist_center_mm": -1.0},
    ],
)
def test_tolerances_reject_bool_nan_inf_and_wrong_types(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        KinematicGateTolerances(**kwargs)


def test_negative_metrics_fail_gate_values() -> None:
    metrics = {
        "max_closure_refit_mm": -5.0,
        "max_club_carry_mm": -1.0,
        "max_shoulder_center_mm": 1.0,
        "max_elbow_center_mm": 1.0,
        "max_wrist_center_mm": 1.0,
        "max_forearm_hand_deg": 1.0,
        "max_trail_elbow_swivel_deg": 1.0,
        "max_joint_vel_jump_deg_s": 1.0,
    }
    tol = {
        k: 10.0
        for k in metrics
        if k not in ("max_closure_refit_mm", "max_club_carry_mm")
    }
    assert _check_gate_values(metrics, tol)  # non-empty: negatives fail closed


def test_watermark_forged_unsealed_and_negative_never_verified() -> None:
    forged = {"passed": True, "max_closure_refit_mm": 0.0, "max_club_carry_mm": 0.0}
    assert "verified" not in diagnostic_watermark_stamp(forged).lower()
    with pytest.raises(RefitGateError):
        diagnostic_watermark_stamp(
            {"passed": True, "max_closure_refit_mm": -5.0, "max_club_carry_mm": 0.0}
        )


def test_trajectory_sha256_normalizes_negative_zero() -> None:
    q = np.zeros((3, 4))
    q_neg = q.copy()
    q_neg[0, 0] = -0.0
    assert trajectory_sha256(q) == trajectory_sha256(q_neg)


def test_diagnose_rejects_non_orthonormal_and_reflection_frames(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
) -> None:
    spec_from, spec_to, _, _ = canonical_inputs
    bad = copy.deepcopy(spec_to)
    bad["closure"]["placement_a"][0][0] += 0.5
    with pytest.raises(ValueError):
        diagnose_grip_and_wrist_axes(spec_from, bad)
    refl = copy.deepcopy(spec_to)
    refl["closure"]["placement_a"][0][0] = -refl["closure"]["placement_a"][0][0]
    with pytest.raises(ValueError):
        diagnose_grip_and_wrist_axes(spec_from, refl)


def test_detect_events_rejects_bad_dt(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
) -> None:
    spec_from, _, q_sub, _ = canonical_inputs
    for bad_dt in (True, 0.0, -1.0, float("nan"), float("inf"), "0.05"):
        with pytest.raises((ValueError, RefitGateError)):
            detect_swing_events(spec_from, q_sub, bad_dt)  # type: ignore[arg-type]


def test_forged_resealed_receipt_on_bad_trajectory_rejected_by_recomputation(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
) -> None:
    spec_from, spec_to, q_sub, dt_s = canonical_inputs
    q_refit, rec = canonical_gated
    q_zero = np.zeros_like(q_refit)
    forged = copy.deepcopy(rec)
    forged["trajectory_sha256"] = trajectory_sha256(q_zero)
    forged["receipt_sha256"] = _seal_receipt(forged)
    with pytest.raises(RefitGateError):
        verify_refit_receipt(
            forged,
            model_spec=spec_to,
            trajectory_q=q_zero,
            canonical_spec=spec_from,
            canonical_q=q_sub,
            dt_s=dt_s,
        )
    # The genuine receipt verifies only with recomputation inputs.
    verify_refit_receipt(
        rec,
        model_spec=spec_to,
        trajectory_q=q_refit,
        canonical_spec=spec_from,
        canonical_q=q_sub,
        dt_s=dt_s,
    )
    with pytest.raises(RefitGateError):
        verify_refit_receipt(rec, model_spec=spec_to, trajectory_q=q_refit)


def test_render_confines_output_to_allowed_root(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
    tmp_path: Path,
) -> None:
    spec_from, spec_to, q_sub, dt_s = canonical_inputs
    q_refit, rec = canonical_gated
    canon = CanonicalReference(spec=spec_from, trajectory_q=q_sub, dt_s=dt_s)
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "escape.mp4"
    with pytest.raises(RefitGateError):
        render_verified_preview_mp4(
            spec_to,
            q_refit,
            outside,
            rec,
            encode_fn=lambda p, _q: p.write_bytes(b"x"),
            canonical=canon,
            allowed_root=root,
        )
    assert not outside.exists()
    with pytest.raises((ValueError, RefitGateError)):
        render_verified_preview_mp4(
            spec_to,
            q_refit,
            root / "bad.txt",
            rec,
            encode_fn=lambda p, _q: p.write_bytes(b"x"),
            canonical=canon,
            allowed_root=root,
        )
    with pytest.raises(ValueError, match="traversal"):
        render_verified_preview_mp4(
            spec_to,
            q_refit,
            root / ".." / "escape.mp4",
            rec,
            encode_fn=lambda p, _q: p.write_bytes(b"x"),
            canonical=canon,
            allowed_root=root,
        )


def test_watermark_rejects_resealed_receipt_missing_events(
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
) -> None:
    _, rec = canonical_gated
    stripped = copy.deepcopy(rec)
    stripped.pop("events", None)
    stripped["receipt_sha256"] = _seal_receipt(stripped)
    assert "verified" not in diagnostic_watermark_stamp(stripped).lower()


def test_watermark_rejects_edited_resealed_forged_and_inconsistent_receipts(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
) -> None:
    """Blocking finding #1: never stamp verified without full bound verification."""
    spec_from, spec_to, q_sub, dt_s = canonical_inputs
    q_refit, rec = canonical_gated
    canon = CanonicalReference(spec=spec_from, trajectory_q=q_sub, dt_s=dt_s)

    # 1. Failing receipt edited to pass and resealed must never be stamped verified.
    q_zero = np.zeros_like(q_refit)
    edited_pass = copy.deepcopy(rec)
    edited_pass["trajectory_sha256"] = trajectory_sha256(q_zero)
    edited_pass["passed"] = True
    edited_pass["failures"] = []
    edited_pass["max_closure_refit_mm"] = 0.0
    edited_pass["max_club_carry_mm"] = 0.0
    edited_pass["receipt_sha256"] = _seal_receipt(edited_pass)
    assert "verified" not in diagnostic_watermark_stamp(edited_pass).lower()
    assert (
        "verified"
        not in diagnostic_watermark_stamp(
            edited_pass,
            model_spec=spec_to,
            trajectory_q=q_zero,
            canonical=canon,
        ).lower()
    )

    # 2. Hand-written sealed receipt with no model/trajectory/shaft hashes.
    handwritten: dict[str, Any] = {
        "schema_version": rec["schema_version"],
        "tolerances_source": rec["tolerances_source"],
        "tolerances": copy.deepcopy(rec["tolerances"]),
        "events": copy.deepcopy(rec["events"]),
        "max_closure_refit_mm": 0.0,
        "max_club_carry_mm": 0.0,
        "max_shoulder_center_mm": 0.0,
        "max_elbow_center_mm": 0.0,
        "max_wrist_center_mm": 0.0,
        "max_forearm_hand_deg": 0.0,
        "max_trail_elbow_swivel_deg": 0.0,
        "max_joint_vel_jump_deg_s": 0.0,
        "passed": True,
        "failures": [],
    }
    handwritten["receipt_sha256"] = _seal_receipt(handwritten)
    assert "verified" not in diagnostic_watermark_stamp(handwritten).lower()

    # 3. Sealed receipt with event closure 1.9 mm > stated max 0.0 mm.
    inconsistent = copy.deepcopy(rec)
    inconsistent["max_closure_refit_mm"] = 0.0
    inconsistent["events"]["impact"]["closure_mm"] = 1.9
    inconsistent["receipt_sha256"] = _seal_receipt(inconsistent)
    assert "verified" not in diagnostic_watermark_stamp(inconsistent).lower()
    with pytest.raises(RefitGateError):
        verify_refit_receipt(
            inconsistent,
            model_spec=spec_to,
            trajectory_q=q_refit,
            canonical_spec=spec_from,
            canonical_q=q_sub,
            dt_s=dt_s,
        )

    # 4. Genuine receipt is WIP/diagnostic without bound inputs, verified with them.
    assert "verified" not in diagnostic_watermark_stamp(rec).lower()
    verified_stamp = diagnostic_watermark_stamp(
        rec, model_spec=spec_to, trajectory_q=q_refit, canonical=canon
    )
    assert verified_stamp.startswith("verified |")


def test_degraded_refit_below_hard_caps_rejected_by_frozen_and_derived_gates(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
) -> None:
    """Blocking finding #2: degraded refit below hard caps must fail closed."""
    spec_from, spec_to, q_sub, dt_s = canonical_inputs
    degraded_cfg = CanonicalRefitConfig(twist_weight=2.0, dt_s=dt_s)
    frozen = KinematicGateTolerances()

    with pytest.raises(RefitGateError) as exc_info:
        refit_and_gate_swing(spec_from, spec_to, q_sub, config=degraded_cfg)

    rec = exc_info.value.receipt
    assert rec is not None and rec["passed"] is False
    assert rec["max_closure_refit_mm"] <= CLOSURE_TOL_MM
    assert rec["max_club_carry_mm"] <= CLUB_CARRY_TOL_MM
    # Every metric is below the hard caps, yet exceeds the frozen limit.
    assert rec["max_joint_vel_jump_deg_s"] > frozen.max_joint_vel_jump_deg_s
    assert rec["max_joint_vel_jump_deg_s"] < 1000.0
    assert rec["max_shoulder_center_mm"] <= 85.0
    assert rec["max_elbow_center_mm"] <= 135.0
    assert rec["max_wrist_center_mm"] <= 4.0
    assert rec["max_forearm_hand_deg"] <= 35.0
    assert rec["max_trail_elbow_swivel_deg"] <= 20.0

    # Derived tolerances must never widen beyond frozen limits to admit it.
    derived = derive_tolerances_from_repeatability(
        spec_from, spec_to, q_sub, config=degraded_cfg
    )
    assert derived.max_joint_vel_jump_deg_s <= frozen.max_joint_vel_jump_deg_s
    with pytest.raises(RefitGateError):
        refit_and_gate_swing(
            spec_from, spec_to, q_sub, config=degraded_cfg, tolerances=derived
        )


def test_verify_receipt_rejects_arbitrary_tolerance_source_and_loosened_limits(
    canonical_inputs: tuple[dict[str, Any], dict[str, Any], np.ndarray, float],
    canonical_gated: tuple[np.ndarray, dict[str, Any]],
) -> None:
    """Blocking finding #2: verification checks tolerance limits, source, and measurements."""
    spec_from, spec_to, q_sub, dt_s = canonical_inputs
    q_refit, rec = canonical_gated

    bad_source = copy.deepcopy(rec)
    bad_source["tolerances_source"] = "arbitrary_unverified_source"
    bad_source["receipt_sha256"] = _seal_receipt(bad_source)
    with pytest.raises(RefitGateError, match="tolerances_source"):
        verify_refit_receipt(
            bad_source,
            model_spec=spec_to,
            trajectory_q=q_refit,
            canonical_spec=spec_from,
            canonical_q=q_sub,
            dt_s=dt_s,
        )

    loosened = copy.deepcopy(rec)
    loosened["tolerances"]["max_joint_vel_jump_deg_s"] = 999.0
    loosened["receipt_sha256"] = _seal_receipt(loosened)
    with pytest.raises(RefitGateError, match="tolerances"):
        verify_refit_receipt(
            loosened,
            model_spec=spec_to,
            trajectory_q=q_refit,
            canonical_spec=spec_from,
            canonical_q=q_sub,
            dt_s=dt_s,
        )

    missing_meas = copy.deepcopy(rec)
    missing_meas.pop("tolerances_measurements", None)
    missing_meas["receipt_sha256"] = _seal_receipt(missing_meas)
    with pytest.raises(RefitGateError, match="tolerances_measurements"):
        verify_refit_receipt(
            missing_meas,
            model_spec=spec_to,
            trajectory_q=q_refit,
            canonical_spec=spec_from,
            canonical_q=q_sub,
            dt_s=dt_s,
        )
