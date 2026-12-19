"""Failing-first offline zero-mock suite for UpstreamDrift#14756 drift ledger."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_matching.cross_engine_drift_ledger import (
    CANONICAL_ENGINES,
    CrossEngineDriftLedgerV1,
    DriftLedgerContextError,
    DriftLedgerContractError,
    DriftToleranceGatesV1,
    DriftToleranceWideningError,
    EngineMetricSnapshotV1,
    aggregate_cross_engine_drift_ledger,
    verify_drift_ledger_sha256,
)

pytestmark = pytest.mark.unit

T_S = np.array([0.0, 0.01, 0.02, 0.03], dtype=np.float64)


def _snap(
    engine_id: str,
    *,
    q_rad: np.ndarray | None = None,
    grf_n: np.ndarray | None = None,
    vel_mps: np.ndarray | None = None,
    run_id: str = "swing-14756-01",
    t_s: np.ndarray = T_S,
) -> EngineMetricSnapshotV1:
    return EngineMetricSnapshotV1(
        engine_id=engine_id,
        run_id=run_id,
        frame_id="z_up_rh",
        units="SI",
        timestamps_s=t_s,
        q_rad=q_rad,
        grf_n=grf_n,
        clubhead_vel_mps=vel_mps,
    )


def test_tv01_nominal_pairwise_pass_canonical_order_and_sha256_invariance() -> None:
    q_mj = np.zeros((4, 2), dtype=np.float64)
    q_dr = np.full((4, 2), 2.0e-3, dtype=np.float64)
    grf_mj = np.tile(np.array([0.0, 0.0, 700.0], dtype=np.float64), (4, 1))
    grf_dr = np.tile(np.array([3.0, 4.0, 700.0], dtype=np.float64), (4, 1))
    vel_mj = np.tile(np.array([40.0, 0.0, 0.0], dtype=np.float64), (4, 1))
    vel_dr = np.tile(np.array([40.0, 0.12, 0.16], dtype=np.float64), (4, 1))

    s_mj = _snap("mujoco", q_rad=q_mj, grf_n=grf_mj, vel_mps=vel_mj)
    s_dr = _snap("drake", q_rad=q_dr, grf_n=grf_dr, vel_mps=vel_dr)

    led_a = aggregate_cross_engine_drift_ledger([s_dr, s_mj])
    led_b = aggregate_cross_engine_drift_ledger([s_mj, s_dr])

    if not isinstance(led_a, CrossEngineDriftLedgerV1):
        raise AssertionError(f"Expected CrossEngineDriftLedgerV1, got {type(led_a)}")
    if led_a.overall_status != "PASS":
        raise AssertionError(f"Expected PASS, got {led_a.overall_status}")
    if led_a.ledger_sha256 != led_b.ledger_sha256:
        raise AssertionError("Ledger digest must be invariant to snapshot order")
    if not verify_drift_ledger_sha256(led_a):
        raise AssertionError("Valid ledger failed SHA-256 verification")
    if verify_drift_ledger_sha256(replace(led_a, overall_status="FAIL")):
        raise AssertionError("Tampered ledger unexpectedly verified")

    pair = led_a.pairs[0]
    if (pair.engine_a, pair.engine_b) != ("mujoco", "drake"):
        raise AssertionError(
            f"Wrong canonical pair order: {pair.engine_a}, {pair.engine_b}"
        )
    if abs((pair.joint_kinematics.rms or -1.0) - 2.0e-3) > 1.0e-12:
        raise AssertionError(f"Unexpected q rms: {pair.joint_kinematics.rms}")
    if abs((pair.grf.rms or -1.0) - 5.0) > 1.0e-12:
        raise AssertionError(f"Unexpected GRF rms: {pair.grf.rms}")
    if abs((pair.clubhead_velocity.peak or -1.0) - 0.20) > 1.0e-12:
        raise AssertionError(
            f"Unexpected clubhead vel peak: {pair.clubhead_velocity.peak}"
        )


def test_tv02_missing_metrics_stay_none_unavailable_never_zero_coerced() -> None:
    q_base = np.zeros((4, 2), dtype=np.float64)
    grf_mj = np.tile(np.array([0.0, 0.0, 700.0], dtype=np.float64), (4, 1))
    vel_mj = np.tile(np.array([40.0, 0.0, 0.0], dtype=np.float64), (4, 1))

    s_mj = _snap("mujoco", q_rad=q_base, grf_n=grf_mj, vel_mps=vel_mj)
    s_os9 = _snap("os9", q_rad=q_base + 1.0e-3, grf_n=None, vel_mps=None)

    led = aggregate_cross_engine_drift_ledger([s_mj, s_os9])
    pair = led.pairs[0]
    if led.overall_status != "INCOMPLETE":
        raise AssertionError(f"Expected INCOMPLETE, got {led.overall_status}")
    if (
        led.available_channel_count,
        led.unavailable_channel_count,
        led.failed_channel_count,
    ) != (1, 2, 0):
        raise AssertionError(f"Wrong counts: {led}")
    for ch in (pair.grf, pair.clubhead_velocity):
        if ch.status != "UNAVAILABLE" or ch.rms is not None or ch.peak is not None:
            raise AssertionError(
                f"Missing channel coerced instead of UNAVAILABLE/None: {ch}"
            )


def test_tv03_tolerance_breach_fails_closed_across_six_canonical_engines() -> None:
    if CANONICAL_ENGINES != ("mujoco", "os9", "msk", "pinocchio", "myosuite", "drake"):
        raise AssertionError(f"Unexpected canonical engines: {CANONICAL_ENGINES}")
    q_base = np.zeros((4, 2), dtype=np.float64)
    vel_ok = np.tile(np.array([40.0, 0.0, 0.0], dtype=np.float64), (4, 1))
    vel_bad = np.tile(
        np.array([40.0, 0.6, 0.8], dtype=np.float64), (4, 1)
    )  # norm=1.0 m/s

    snaps = [
        _snap("mujoco", q_rad=q_base, vel_mps=vel_ok),
        _snap("os9", q_rad=q_base, vel_mps=vel_ok),
        _snap("msk", q_rad=q_base, vel_mps=vel_ok),
        _snap("pinocchio", q_rad=q_base, vel_mps=vel_bad),
        _snap("myosuite", q_rad=q_base, vel_mps=vel_ok),
        _snap("drake", q_rad=q_base, vel_mps=vel_ok),
    ]
    led = aggregate_cross_engine_drift_ledger(snaps)
    if len(led.pairs) != 15:  # C(6, 2) == 15
        raise AssertionError(f"Expected 15 pairs, got {len(led.pairs)}")
    if led.overall_status != "FAIL" or led.failed_channel_count != 5:
        raise AssertionError(f"Expected FAIL with 5 failed vel channels, got {led}")


def test_tv04_rejects_tolerance_widening_unknown_engine_and_context_mismatch() -> None:
    with pytest.raises(DriftToleranceWideningError):
        DriftToleranceGatesV1(max_q_rms_rad=1.0e-2)
    with pytest.raises(DriftLedgerContractError):
        _snap("unknown_sim", q_rad=np.zeros((4, 2), dtype=np.float64))

    q_base = np.zeros((4, 2), dtype=np.float64)
    with pytest.raises(DriftLedgerContextError):
        aggregate_cross_engine_drift_ledger(
            [
                _snap("mujoco", q_rad=q_base, run_id="run-A"),
                _snap("drake", q_rad=q_base, run_id="run-B"),
            ]
        )
    with pytest.raises(DriftLedgerContextError):
        aggregate_cross_engine_drift_ledger(
            [
                _snap("mujoco", q_rad=q_base, t_s=T_S),
                _snap("drake", q_rad=q_base, t_s=T_S + 1.0e-3),
            ]
        )


@pytest.mark.parametrize("bad_val", [True, np.bool_(False), float("nan"), float("inf")])
def test_tv05_pre_coercion_hygiene_and_buffer_immutability(bad_val: object) -> None:
    with pytest.raises((TypeError, DriftLedgerContractError)):
        DriftToleranceGatesV1(max_grf_rms_n=bad_val)  # type: ignore[arg-type]

    q_bool = np.array([[True, False], [False, True]], dtype=np.bool_)
    with pytest.raises((TypeError, DriftLedgerContractError)):
        _snap("mujoco", q_rad=q_bool, t_s=np.array([0.0, 0.01], dtype=np.float64))

    q_raw = np.zeros((4, 2), dtype=np.float64)
    q_copy = q_raw.copy()
    snap = _snap("mujoco", q_rad=q_raw)
    with pytest.raises(ValueError):
        if snap.q_rad is None:
            raise AssertionError("snap.q_rad should not be None")
        snap.q_rad[0, 0] = 1.0
    if not np.array_equal(q_raw, q_copy):
        raise AssertionError("Caller array mutated")
