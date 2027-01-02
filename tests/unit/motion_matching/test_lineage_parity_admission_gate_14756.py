"""Failing-first offline zero-mock suite for UpstreamDrift#14756 Slice 4."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import src.shared.python.motion_matching.lineage_parity_admission_gate as g

pytestmark = pytest.mark.unit

H1, H_TIP, H_TAU = "1" * 64, "4" * 64, "5" * 64
_Z2, _Z3 = np.zeros((10, 2), dtype=np.float64), np.zeros((10, 3, 3), dtype=np.float64)
_Q1 = np.full((10, 2), 0.01, dtype=np.float64)


def _anc(tip=H_TIP, idx=3):
    return g.LineageChainAnchorV1(H1, H1, H1, tip, idx)


def _tau(tot=10, ev=10, cap=None, err=4e-4):
    return g.BoundedTorqueSummaryV1(
        True,
        tot,
        ev,
        cap,
        err,
        H_TAU,
        chain_tip_sha256=H_TIP,
        chain_index=3,
        engine_id="drake",
    )


def _sub(eng, q, p, rmse=0.01, anc=None):
    t = np.linspace(0.0, 0.9, q.shape[0], dtype=np.float64)
    return g.EngineFitSubmissionV1(eng, "z_up_rh", "SI", t, q, p, rmse, anc or _anc())


def _eval(ref, cand, tau=None):
    return g.evaluate_lineage_parity_admission(ref, cand, tau or _tau(), H_TIP, 3)


def test_tv01_nominal_admission_passes_and_seals_receipt() -> None:
    rec = _eval(
        _sub("mujoco", _Q1, _Z3),
        _sub("drake", _Q1 + 5e-4, _Z3 + 2e-5),
        _tau(10, 10, 10),
    )
    ok = (
        rec.admitted and not rec.reason_codes and g.verify_admission_receipt_sha256(rec)
    )
    forged_ok = True
    try:
        forged_ok = g.verify_admission_receipt_sha256(
            replace(rec, q_pairwise_rms_rad=0.5)
        )
    except g.LineageAdmissionContractError:
        forged_ok = False
    if not ok or forged_ok:
        raise AssertionError(f"Nominal receipt check failed: {rec}")


def test_tv02_rejects_10350_equal_rmse_opposite_trajectory_negative_control() -> None:
    rec = _eval(_sub("mujoco", _Q1, _Z3), _sub("pinocchio", -_Q1, _Z3))
    bad = "TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350"
    if (
        rec.admitted
        or bad not in rec.reason_codes
        or abs(rec.q_pairwise_max_rad - 0.02) > 1e-12
    ):
        raise AssertionError(f"Equal-RMSE mirror must fail closed: {rec}")


def test_tv03_rejects_stale_16789_hash_chain_and_truncated_16812_torque_bound() -> None:
    rec = _eval(
        _sub("mujoco", _Z2, _Z3),
        _sub("drake", _Z2, _Z3, anc=_anc("9" * 64, 2)),
        _tau(10, 6, 6),
    )
    need = {"STALE_LINEAGE_HASH_CHAIN_16789", "TORQUE_GATE_FRAME_TRUNCATION_16812"}
    if rec.admitted or not need.issubset(rec.reason_codes):
        raise AssertionError(f"Stale + truncated must fail closed: {rec.reason_codes}")


def test_tv04_rejects_widening_context_mismatch_and_empty_digest() -> None:
    with pytest.raises(g.AdmissionToleranceWideningError):
        g.AdmissionPolicyV1(max_q_pairwise_rms_rad=5e-3)
    with pytest.raises(g.LineageAdmissionContractError):
        _anc(tip=g.EMPTY_SHA256)
    with pytest.raises(g.LineageAdmissionContextError):
        _eval(_sub("mujoco", _Z2, _Z3), _sub("mujoco", _Z2, _Z3))


@pytest.mark.parametrize(
    "bad", [True, np.bool_(False), float("nan"), float("inf"), -1e-4]
)
def test_tv05_pre_coercion_rejects_bool_nan_inf_and_preserves_caller_buffers(
    bad: object,
) -> None:
    with pytest.raises((TypeError, g.LineageAdmissionContractError)):
        _tau(err=bad)
    q_raw = np.linspace(0.0, 0.02, 20, dtype=np.float64).reshape(10, 2)
    q_snap, sub = q_raw.copy(), _sub("mujoco", q_raw, _Z3)
    with pytest.raises(ValueError):
        sub.q_rad[0, 0] = 99.0
    if not np.array_equal(q_raw, q_snap):
        raise AssertionError("Caller array mutated")


@pytest.mark.parametrize("marker_count", [1, 4000])
@pytest.mark.parametrize("terminal_only", [False, True])
def test_each_marker_is_bounded_without_pooling(
    marker_count: int, terminal_only: bool
) -> None:
    reference = np.zeros((10, marker_count, 3), dtype=np.float64)
    candidate = reference.copy()
    candidate[8 if terminal_only else 0 :, -1, 0] = 0.0109
    rec = _eval(_sub("mujoco", _Z2, reference), _sub("drake", _Z2, candidate))
    if rec.admitted or rec.reason_codes != ("TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350",):
        raise AssertionError(f"A 10.9 mm marker must fail independently: {rec}")
    if rec.pos_pairwise_rms_m != pytest.approx(
        0.0109 * np.sqrt(0.2 if terminal_only else 1.0)
    ) or rec.terminal_pos_rms_m != pytest.approx(0.0109):
        raise AssertionError(f"Receipt must report the worst marker RMS: {rec}")
    if not g.verify_admission_receipt_sha256(rec):
        raise AssertionError("Rejected receipt must retain a valid seal")


@pytest.mark.parametrize("terminal_only", [False, True])
@pytest.mark.parametrize("scale, admitted", [(0.99, True), (1.01, False)])
def test_marker_euclidean_rms_at_unchanged_ceilings(
    terminal_only: bool, scale: float, admitted: bool
) -> None:
    reference = np.zeros((10, 3, 3), dtype=np.float64)
    candidate = reference.copy()
    ceiling = 1.5e-4 if terminal_only else 1.0e-4
    candidate[8 if terminal_only else 0 :, -1, :] = scale * ceiling / np.sqrt(3)
    rec = _eval(_sub("mujoco", _Z2, reference), _sub("drake", _Z2, candidate))
    if rec.admitted != admitted:
        raise AssertionError(f"Each marker's 3D RMS must obey its ceiling: {rec}")
    if rec.terminal_pos_rms_m != pytest.approx(scale * ceiling):
        raise AssertionError(f"XYZ components must not dilute marker distance: {rec}")
