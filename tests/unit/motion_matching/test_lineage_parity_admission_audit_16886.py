"""Audit-16886 failing-first tests for lineage parity admission gate P0-P2."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

import src.shared.python.motion_matching.lineage_parity_admission_gate as g

pytestmark = pytest.mark.unit

H1, H_TIP, H_TAU = "1" * 64, "a" * 64, "5" * 64


def _anc(tip=H_TIP, idx=1, model=H1):  # type: ignore[no-untyped-def]
    return g.LineageChainAnchorV1(model, H1, H1, tip, idx)


def _tau(tot=4, ev=4, cap=None, err=1e-4, tip=H_TIP, idx=1, eng="drake"):  # type: ignore[no-untyped-def]
    return g.BoundedTorqueSummaryV1(
        True,
        tot,
        ev,
        cap,
        err,
        H_TAU,
        chain_tip_sha256=tip,
        chain_index=idx,
        engine_id=eng,
    )


def _sub(eng, q, p=None, anc=None, t=None, rmse=0.01):  # type: ignore[no-untyped-def]
    n = q.shape[0]
    if t is None:
        t = np.linspace(0.0, 0.03, n)
    if p is None:
        p = np.zeros((n, 1, 3))
    return g.EngineFitSubmissionV1(eng, "z_up_rh", "SI", t, q, p, rmse, anc or _anc())


def _eval(ref, cand, tau=None, slices=()):  # type: ignore[no-untyped-def]
    return g.evaluate_lineage_parity_admission(
        ref, cand, tau or _tau(), H_TIP, 1, quat_wxyz_slices=slices
    )


def test_rejects_duck_typed_lineage_and_unbound_torque() -> None:
    fake = SimpleNamespace(
        model_sha256="",
        source_capture_sha256=g.EMPTY_SHA256,
        fit_params_sha256="x",
        chain_tip_sha256=H_TIP,
        chain_index=1,
    )
    q = np.zeros((4, 2))
    with pytest.raises(TypeError):
        g.EngineFitSubmissionV1(
            "drake",
            "z_up_rh",
            "SI",
            np.linspace(0, 0.03, 4),
            q,
            np.zeros((4, 1, 3)),
            0.01,
            fake,
        )  # type: ignore[arg-type]
    rec = _eval(_sub("mujoco", q), _sub("drake", q), tau=_tau(tip="b" * 64))
    assert rec.admitted is False
    unbound = g.BoundedTorqueSummaryV1(True, 4, 4, None, 1e-4, H_TAU)
    assert _eval(_sub("mujoco", q), _sub("drake", q), tau=unbound).admitted is False


def test_rejects_newline_smuggled_empty_sha256() -> None:
    for bad in (g.EMPTY_SHA256 + "\n", "a" * 64 + "\n"):
        with pytest.raises(g.LineageAdmissionContractError):
            g.LineageChainAnchorV1(bad, H1, H1, H_TIP, 1)
        with pytest.raises(g.LineageAdmissionContractError):
            g.BoundedTorqueSummaryV1(True, 4, 4, None, 0.0, bad)
        with pytest.raises(g.LineageAdmissionContractError):
            _eval(
                _sub("mujoco", np.zeros((4, 2))),
                _sub("drake", np.zeros((4, 2))),
                tau=_tau(),
            ) if False else g.evaluate_lineage_parity_admission(
                _sub("mujoco", np.zeros((4, 2))),
                _sub("drake", np.zeros((4, 2))),
                _tau(),
                bad,
                1,
            )


def _receipt(**kw):  # type: ignore[no-untyped-def]
    base = {
        "admitted": True,
        "reason_codes": (),
        "reference_engine_id": "mujoco",
        "candidate_engine_id": "drake",
        "frame_count": 4,
        "q_pairwise_rms_rad": 0.0,
        "q_pairwise_max_rad": 0.0,
        "pos_pairwise_rms_m": 0.0,
        "terminal_pos_rms_m": 0.0,
        "max_torque_rel_err": 0.0,
        "chain_tip_sha256": H_TIP,
        "chain_index": 1,
        "torque_receipt_sha256": H_TAU,
        "model_sha256": H1,
        "source_capture_sha256": H1,
        "fit_params_sha256": H1,
    }
    return g.LineageParityAdmissionReceiptV1(**{**base, **kw})


def test_verify_receipt_rejects_forged_over_ceiling_admitted() -> None:
    with pytest.raises(g.LineageAdmissionContractError):
        _receipt(
            q_pairwise_rms_rad=10.0,
            q_pairwise_max_rad=50.0,
            pos_pairwise_rms_m=5.0,
            terminal_pos_rms_m=9.0,
            max_torque_rel_err=100.0,
        )
    assert (
        g.verify_admission_receipt_sha256(SimpleNamespace(receipt_sha256="a" * 64))
        is False
    )  # type: ignore[arg-type]


def test_quat_unit_norm_and_geodesic_angle_gate() -> None:
    q_ref = np.zeros((4, 16))
    q_ref[:, 0] = 1e-4
    q_cand = np.zeros((4, 16))
    q_cand[:, 1] = 1e-4
    with pytest.raises(g.LineageAdmissionContractError):
        _eval(_sub("mujoco", q_ref), _sub("drake", q_cand), slices=((0, 4),))
    theta = 0.015
    axis = np.full(3, 1.0 / math.sqrt(3.0))
    u = np.concatenate([[math.cos(theta / 2)], math.sin(theta / 2) * axis])
    qr = np.zeros((4, 16))
    qr[:, 0] = 1.0
    qc = np.zeros((4, 16))
    qc[:, :4] = u
    rec = _eval(_sub("mujoco", qr), _sub("drake", qc), slices=((0, 4),))
    assert rec.admitted is False
    assert "TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350" in rec.reason_codes


@pytest.mark.parametrize(
    "bad,exc",
    [
        (True, TypeError),
        (np.bool_(True), TypeError),
        ("1e-12", TypeError),
        (None, TypeError),
        (float("nan"), g.LineageAdmissionContractError),
        (float("inf"), g.LineageAdmissionContractError),
        (-1e-12, g.LineageAdmissionContractError),
        (0.0, g.LineageAdmissionContractError),
    ],
)
def test_compute_pairwise_metrics_max_skew_hygiene(bad, exc) -> None:  # type: ignore[no-untyped-def]
    q = np.zeros((4, 2))
    with pytest.raises(exc):
        _sub("drake", q).compute_pairwise_metrics(_sub("mujoco", q), max_skew_s=bad)


def test_freeze_rejects_int64_above_2_pow_53() -> None:
    q_ref = np.full((4, 1), 2**53, dtype=np.int64)
    q_cand = np.full((4, 1), 2**53 + 1, dtype=np.int64)
    with pytest.raises(g.LineageAdmissionContractError):
        _sub("drake", q_cand)
    assert _sub("mujoco", q_ref).q_rad.shape == (4, 1)


def test_simscape_allowed_and_receipt_numpy_scalars_normalized() -> None:
    q = np.zeros((4, 2))
    assert _sub("simscape", q).engine_id == "simscape"
    rec = _receipt(
        frame_count=np.int64(4),
        chain_index=np.int64(1),
        q_pairwise_rms_rad=np.float32(-0.0),
    )
    assert type(rec.frame_count) is int and type(rec.chain_index) is int
    assert math.copysign(1.0, float(rec.q_pairwise_rms_rad)) > 0
    assert g.verify_admission_receipt_sha256(rec) is True


def test_terminal_time_window_and_torque_cap_and_bad_slice() -> None:
    t = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.85, 0.95, 1.0])
    q = np.zeros((10, 2))
    p_ref = np.zeros((10, 1, 3))
    p_cand = np.zeros((10, 1, 3))
    p_cand[7] = 4.0e-4
    anc = g.LineageChainAnchorV1(H1, H1, H1, H_TIP, 1)
    tau = g.BoundedTorqueSummaryV1(
        True,
        10,
        10,
        None,
        0.0,
        "c" * 64,
        chain_tip_sha256=H_TIP,
        chain_index=1,
        engine_id="drake",
    )
    rec = g.evaluate_lineage_parity_admission(
        _sub("mujoco", q, p_ref, anc=anc, t=t),
        _sub("drake", q, p_cand, anc=anc, t=t),
        tau,
        H_TIP,
        1,
    )
    assert "TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350" in rec.reason_codes
    with pytest.raises(g.LineageAdmissionContractError):
        g.BoundedTorqueSummaryV1(
            True,
            10,
            10,
            5,
            0.0,
            "c" * 64,
            chain_tip_sha256=H_TIP,
            chain_index=1,
            engine_id="drake",
        )
    with pytest.raises(g.LineageAdmissionContextError):
        g._check_quat_slices((("bad", 4), (0, 4)), 8)  # type: ignore[arg-type]
