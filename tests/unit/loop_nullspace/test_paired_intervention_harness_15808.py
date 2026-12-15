"""Tests for paired balance-preserving intervention harness (#15808 WP-3)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.loop_nullspace import paired_intervention_harness as pih
from src.shared.python.optimization import canonical_baseline_admission as cba

pytestmark = pytest.mark.unit


def _make_baseline(
    n_frames: int = 11,
    n_joints: int = 4,
    *,
    drift_deg: float = 0.2,
) -> tuple[
    np.ndarray,
    pih.CentroidalBalanceSettings,
    pih.InterventionRolloutData,
    pih.InterventionRolloutData,
]:
    """Build deterministic baseline reference, balance settings, and zero-int rollout."""
    times = np.linspace(0.0, 0.5, n_frames)
    ref_q = np.linspace(0.0, 0.4, n_frames)[:, None] * np.ones((1, n_joints))
    ref_v = np.full((n_frames, n_joints), 0.8)
    ff = np.tile(np.array([12.0, -8.0, 6.0, 4.0]), (n_frames, 1))
    zeros = np.zeros_like(ff)
    bal_base = np.full_like(ff, 0.25)
    sat_base = np.zeros_like(ff)
    realized_base = ff + zeros + bal_base + sat_base
    cap = np.full(n_joints, 100.0)

    settings = pih.CentroidalBalanceSettings(
        kp_balance=20.0,
        kd_balance=4.0,
        reference_point_m=(0.0, 0.0, 0.0),
        torque_capacity_nm=cap,
        replay_joint_rms_deg=2.0,
        centroidal_force_bw_fraction=0.02,
        centroidal_moment_bw_height_fraction=0.02,
    )
    ref_data = pih.InterventionRolloutData(
        times_s=times,
        q=ref_q,
        v=ref_v,
        channels=cba.TorqueChannelDecomposition(
            feedforward=ff,
            intervention=zeros,
            balance_correction=bal_base,
            saturation=sat_base,
            realized=realized_base,
        ),
        centroidal_force_bw=np.full(n_frames, 0.005),
        centroidal_moment_bw_height=np.full(n_frames, 0.004),
        balance_settings=settings,
    )
    q_zero = ref_q + np.deg2rad(drift_deg)
    zero_int = replace(ref_data, q=q_zero)
    return times, settings, ref_data, zero_int


def test_zero_intervention_baseline_reproduction_gate_and_fail_closed() -> None:
    """Zero-intervention must reproduce baseline before attributing swing changes."""
    times, settings, ref_data, zero_ok = _make_baseline(drift_deg=0.3)
    delta = np.zeros_like(ref_data.channels.feedforward)
    delta[4:7, 1] = 15.0  # active in [0.20, 0.30] s
    pert = pih.PhaseScopedPerturbation(
        name="trail_shoulder_pulse",
        scope="joint",
        start_s=0.20,
        end_s=0.30,
        delta_torque=delta,
        times_s=times,
        target_indices=(1,),
    )
    bal_pert = ref_data.channels.balance_correction + 0.1 * delta
    pert_data = pih.InterventionRolloutData(
        times_s=times,
        q=ref_data.q + 0.05 * delta[:, :1] * 0.1,
        v=ref_data.v,
        channels=cba.TorqueChannelDecomposition(
            feedforward=ref_data.channels.feedforward,
            intervention=delta,
            balance_correction=bal_pert,
            saturation=np.zeros_like(delta),
            realized=ref_data.channels.feedforward + delta + bal_pert,
        ),
        centroidal_force_bw=np.full(times.size, 0.008),
        centroidal_moment_bw_height=np.full(times.size, 0.006),
        balance_settings=settings,
    )
    rep = pih.evaluate_paired_intervention(ref_data, zero_ok, pert_data, pert)
    assert rep.baseline_reproduced is True
    assert rep.attribution_valid is True
    assert rep.badge == cba.BADGE_FORWARD_REPLAYED
    assert rep.blockers == ()
    assert rep.joint_rms_delta_deg > 0.0
    assert rep.out_of_phase_intervention_max_nm == 0.0
    assert rep.in_phase_intervention_rms_nm > 0.0
    assert rep.balance_correction_rms_delta_nm > 0.0

    # Fail-closed when zero-intervention rollout drifts >= replay_joint_rms_deg
    _, _, _, zero_bad = _make_baseline(drift_deg=2.5)
    bad_rep = pih.evaluate_paired_intervention(ref_data, zero_bad, pert_data, pert)
    assert bad_rep.baseline_reproduced is False
    assert bad_rep.attribution_valid is False
    assert bad_rep.badge == cba.BADGE_ALLOCATION_ONLY
    assert "zero_intervention_reproduction_failed" in bad_rep.blockers


def test_phase_scoped_hand_perturbation_and_work_audit_separation() -> None:
    """Hand-scoped perturbation preserves channel separation and balance identity."""
    times, settings, ref_data, zero_ok = _make_baseline(drift_deg=0.1)
    delta = np.zeros_like(ref_data.channels.feedforward)
    delta[2:5, 2:] = -10.0  # active in [0.10, 0.20] s
    pert = pih.PhaseScopedPerturbation(
        name="lead_hand_unloading",
        scope="hand",
        start_s=0.10,
        end_s=0.20,
        delta_torque=delta,
        times_s=times,
        hand_label="left",
    )
    bal_pert = ref_data.channels.balance_correction.copy()
    bal_pert[2:5, :] += 1.5
    sat_pert = np.zeros_like(delta)
    sat_pert[3, 2] = 0.5
    pert_data = pih.InterventionRolloutData(
        times_s=times,
        q=ref_data.q + 0.02,
        v=ref_data.v,
        channels=cba.TorqueChannelDecomposition(
            feedforward=ref_data.channels.feedforward,
            intervention=delta,
            balance_correction=bal_pert,
            saturation=sat_pert,
            realized=ref_data.channels.feedforward + delta + bal_pert + sat_pert,
        ),
        centroidal_force_bw=np.full(times.size, 0.01),
        centroidal_moment_bw_height=np.full(times.size, 0.009),
        balance_settings=settings,
    )
    rep = pih.evaluate_paired_intervention(ref_data, zero_ok, pert_data, pert)
    assert rep.attribution_valid is True
    assert rep.baseline_work_audit["work_closure_error_j"] <= 1e-9
    assert rep.perturbed_work_audit["work_closure_error_j"] <= 1e-9
    assert abs(rep.perturbed_work_audit["intervention_j"]) > 0.0
    assert abs(rep.baseline_work_audit["intervention_j"]) == 0.0
    assert rep.saturation_max_abs_nm == pytest.approx(0.5)


def test_fail_closed_rejects_mismatched_balance_settings_and_out_of_phase() -> None:
    """Mismatched centroidal-balance settings or out-of-phase torque fail closed."""
    times, settings, ref_data, zero_ok = _make_baseline()
    bad_delta = np.zeros_like(ref_data.channels.feedforward)
    bad_delta[0, 0] = 5.0  # outside [0.20, 0.30]
    with pytest.raises(ValueError, match="zero outside"):
        pih.PhaseScopedPerturbation(
            name="leaky_pulse",
            scope="joint",
            start_s=0.20,
            end_s=0.30,
            delta_torque=bad_delta,
            times_s=times,
        )

    good_delta = np.zeros_like(ref_data.channels.feedforward)
    good_delta[4:7, 0] = 5.0
    pert = pih.PhaseScopedPerturbation(
        name="clean_pulse",
        scope="joint",
        start_s=0.20,
        end_s=0.30,
        delta_torque=good_delta,
        times_s=times,
    )
    other_settings = replace(settings, kp_balance=99.0)
    pert_data = pih.InterventionRolloutData(
        times_s=times,
        q=ref_data.q,
        v=ref_data.v,
        channels=cba.TorqueChannelDecomposition(
            feedforward=ref_data.channels.feedforward,
            intervention=good_delta,
            balance_correction=ref_data.channels.balance_correction,
            saturation=np.zeros_like(good_delta),
            realized=ref_data.channels.feedforward
            + good_delta
            + ref_data.channels.balance_correction,
        ),
        centroidal_force_bw=np.full(times.size, 0.005),
        centroidal_moment_bw_height=np.full(times.size, 0.005),
        balance_settings=other_settings,
    )
    with pytest.raises(ValueError, match="identical"):
        pih.evaluate_paired_intervention(ref_data, zero_ok, pert_data, pert)


def test_admitted_interval_cropping_and_badge_downgrade_on_balance_violation() -> None:
    """Tail centroidal balance violation crops admitted interval and downgrades badge."""
    times, settings, ref_data, zero_ok = _make_baseline(drift_deg=0.1)
    delta = np.zeros_like(ref_data.channels.feedforward)
    delta[4:7, 0] = 8.0
    pert = pih.PhaseScopedPerturbation(
        name="tail_balance_break",
        scope="joint",
        start_s=0.20,
        end_s=0.30,
        delta_torque=delta,
        times_s=times,
    )
    cf = np.full(times.size, 0.005)
    cf[-2:] = 0.08  # > 0.02 threshold in tail
    pert_data = pih.InterventionRolloutData(
        times_s=times,
        q=ref_data.q + 0.01,
        v=ref_data.v,
        channels=cba.TorqueChannelDecomposition(
            feedforward=ref_data.channels.feedforward,
            intervention=delta,
            balance_correction=ref_data.channels.balance_correction,
            saturation=np.zeros_like(delta),
            realized=ref_data.channels.feedforward
            + delta
            + ref_data.channels.balance_correction,
        ),
        centroidal_force_bw=cf,
        centroidal_moment_bw_height=np.full(times.size, 0.005),
        balance_settings=settings,
    )
    rep = pih.evaluate_paired_intervention(ref_data, zero_ok, pert_data, pert)
    assert rep.baseline_reproduced is True
    assert rep.attribution_valid is False
    assert rep.badge == cba.BADGE_ALLOCATION_ONLY
    assert "perturbed_centroidal_balance_exceeded" in rep.blockers
    assert rep.admitted_interval.admitted_end_s < float(times[-1])
    assert rep.admitted_interval.badge == cba.BADGE_ALLOCATION_ONLY
