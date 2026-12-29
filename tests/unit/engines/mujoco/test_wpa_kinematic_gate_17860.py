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
    CanonicalRefitConfig,
    KinematicGateTolerances,
    RefitGateError,
    _seal_receipt,
    derive_tolerances_from_repeatability,
    diagnose_grip_and_wrist_axes,
    diagnostic_watermark_stamp,
    refit_and_gate_swing,
    render_verified_preview_mp4,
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
    tols = derive_tolerances_from_repeatability(spec_from, spec_to, q_sub, config=cfg)
    return refit_and_gate_swing(spec_from, spec_to, q_sub, config=cfg, tolerances=tols)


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
    _, spec_to, _, _ = canonical_inputs
    q_refit, rec = canonical_gated
    assert rec["passed"] is True
    assert rec["max_closure_refit_mm"] <= CLOSURE_TOL_MM
    assert rec["max_club_carry_mm"] <= CLUB_CARRY_TOL_MM
    assert set(rec["events"]) == set(REQUIRED_EVENTS)
    assert rec["tolerances_source"] == "canonical_replay_repeatability"
    out_mp4 = tmp_path / "driver_base_verified.mp4"
    render_verified_preview_mp4(
        spec_to, q_refit, out_mp4, rec, encode_fn=lambda p, _q: p.write_bytes(b"ok")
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
