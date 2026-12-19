"""Failing-first offline zero-mock suite for UpstreamDrift#14756 drift ledger."""

from __future__ import annotations

from dataclasses import replace
import math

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
    _canonical_sha256,
    _ledger_payload,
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
    # Relative comparisons only (scaled by expected magnitude), never bare absolute.
    if not math.isclose(pair.joint_kinematics.rms or -1.0, 2.0e-3, rel_tol=1e-9):
        raise AssertionError(f"Unexpected q rms: {pair.joint_kinematics.rms}")
    if not math.isclose(pair.grf.rms or -1.0, 5.0, rel_tol=1e-9):
        raise AssertionError(f"Unexpected GRF rms: {pair.grf.rms}")
    if not math.isclose(pair.clubhead_velocity.peak or -1.0, 0.20, rel_tol=1e-9):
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


def _resealed(ledger: CrossEngineDriftLedgerV1) -> CrossEngineDriftLedgerV1:
    """Attacker helper: recompute a valid digest over forged fields."""
    return replace(ledger, ledger_sha256=_canonical_sha256(_ledger_payload(ledger)))


def _valid_pair() -> CrossEngineDriftLedgerV1:
    q = np.zeros((4, 2), dtype=np.float64)
    return aggregate_cross_engine_drift_ledger(
        [_snap("mujoco", q_rad=q), _snap("drake", q_rad=q + 1.0e-3)]
    )


def test_tv06_forged_resealed_records_rejected_by_recomputed_verdicts() -> None:
    led = _valid_pair()
    pair = led.pairs[0]
    # Forge 1: flip a PASS channel to FAIL, fix counts/overall, reseal.
    forged_ch = replace(pair.joint_kinematics, status="FAIL")
    forged = _resealed(
        replace(
            led,
            pairs=(replace(pair, joint_kinematics=forged_ch),),
            failed_channel_count=1,
            overall_status="FAIL",
        )
    )
    if verify_drift_ledger_sha256(forged):
        raise AssertionError("Resealed forged channel verdict verified")
    # Forge 2: hide a real failure behind PASS without changing rms, reseal.
    bad_q = np.zeros((4, 2), dtype=np.float64)
    failing = aggregate_cross_engine_drift_ledger(
        [_snap("mujoco", q_rad=bad_q), _snap("drake", q_rad=bad_q + 0.5)]
    )
    fpair = failing.pairs[0]
    forged2 = _resealed(
        replace(
            failing,
            pairs=(
                replace(
                    fpair,
                    joint_kinematics=replace(fpair.joint_kinematics, status="PASS"),
                ),
            ),
            failed_channel_count=0,
            overall_status="PASS",
        )
    )
    if verify_drift_ledger_sha256(forged2):
        raise AssertionError("Resealed hidden-failure ledger verified")
    # Forge 3: wrong counts only, resealed.
    if verify_drift_ledger_sha256(_resealed(replace(led, available_channel_count=99))):
        raise AssertionError("Resealed forged count verified")
    # Forge 4: UNAVAILABLE channel carrying numeric rms, resealed.
    unavail = replace(led.pairs[0].grf, rms=0.0, peak=0.0)
    forged4 = _resealed(replace(led, pairs=(replace(led.pairs[0], grf=unavail),)))
    if verify_drift_ledger_sha256(forged4):
        raise AssertionError("Resealed UNAVAILABLE-with-values ledger verified")
    # Forge 5: drop a pair from a 3-engine ledger, reseal.
    q = np.zeros((4, 2), dtype=np.float64)
    three = aggregate_cross_engine_drift_ledger(
        [_snap("mujoco", q_rad=q), _snap("os9", q_rad=q), _snap("drake", q_rad=q)]
    )
    if verify_drift_ledger_sha256(_resealed(replace(three, pairs=three.pairs[:2]))):
        raise AssertionError("Resealed incomplete-pair ledger verified")
    if not verify_drift_ledger_sha256(led):
        raise AssertionError("Valid ledger rejected")


@pytest.mark.parametrize(
    "bad_val", ["1.0", None, [1.0], {"x": 1}, 0.0, -1.0, float("-inf"), True, 10**400]
)
def test_tv07_gate_wrong_type_and_out_of_range_rejected(bad_val: object) -> None:
    with pytest.raises((TypeError, DriftLedgerContractError)):
        DriftToleranceGatesV1(max_grf_rms_n=bad_val)  # type: ignore[arg-type]
    with pytest.raises((TypeError, DriftLedgerContractError)):
        DriftToleranceGatesV1(max_q_peak_rad=-0.1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_arr",
    [
        np.array([[np.nan, 0.0], [0.0, 0.0]]),
        np.array([[np.inf, 0.0], [0.0, 0.0]]),
        np.array([[1.0 + 1.0j, 0.0], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, 0.0]], dtype=object),
        np.array([["a", "b"], ["c", "d"]]),
    ],
)
def test_tv08_array_dtype_and_finiteness_rejected(bad_arr: np.ndarray) -> None:
    with pytest.raises((TypeError, DriftLedgerContractError)):
        _snap("mujoco", q_rad=bad_arr, t_s=np.array([0.0, 0.01]))


def test_tv09_snapshot_count_and_duplicate_rejected() -> None:
    q = np.zeros((4, 2), dtype=np.float64)
    with pytest.raises(DriftLedgerContractError):
        aggregate_cross_engine_drift_ledger([_snap("mujoco", q_rad=q)])
    with pytest.raises(DriftLedgerContractError):
        aggregate_cross_engine_drift_ledger(
            [_snap("mujoco", q_rad=q), _snap("mujoco", q_rad=q)]
        )
    with pytest.raises(DriftLedgerContractError):
        _snap("mujoco", q_rad=q, t_s=np.array([0.0]))


def test_tv10_time_alignment_tolerance_is_relative_to_magnitude() -> None:
    q = np.zeros((4, 2), dtype=np.float64)
    big = 1.0e6 + T_S  # magnitude-scaled alignment must not use bare 1e-12
    led = aggregate_cross_engine_drift_ledger(
        [
            _snap("mujoco", q_rad=q, t_s=big),
            _snap("drake", q_rad=q, t_s=big + 5.0e-7),
        ]
    )
    # Only q is available, so a relative-aligned ledger is INCOMPLETE, not PASS.
    if led.overall_status != "INCOMPLETE":
        raise AssertionError(f"Relative-aligned ledger wrong: {led.overall_status}")
    with pytest.raises(DriftLedgerContextError):
        aggregate_cross_engine_drift_ledger(
            [
                _snap("mujoco", q_rad=q, t_s=big),
                _snap("drake", q_rad=q, t_s=big + 5.0),
            ]
        )
