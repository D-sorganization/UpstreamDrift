"""Unit tests for #15808 WP-1 canonical-v2 MuJoCo baseline admission gate."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from typing import Any

import numpy as np
import pytest

from src.shared.python.optimization import canonical_baseline_admission as cba

pytestmark = pytest.mark.unit
N, J, BW, H, T_IMP, W_IMP, CAP = 120, 4, 800.0, 1.8, 0.75, 0.04, 100.0


def _torques(fb_amp: float = 1.5) -> cba.TorqueChannelDecomposition:
    """Build strictly separated torque channels within feedback capacity."""
    t = np.linspace(0.0, 1.0, N)
    ff = np.outer(20.0 * np.sin(np.pi * t), np.ones(J))
    iv, bal, sat = np.zeros((N, J)), np.full((N, J), fb_amp), np.full((N, J), -0.25)
    return cba.TorqueChannelDecomposition(ff, iv, bal, sat, ff + iv + bal + sat)


def _valid_input(**overrides: Any) -> cba.BaselineAdmissionInput:
    """Construct a balanced synthetic canonical-v2 baseline input."""
    t = np.linspace(0.0, 1.0, N)
    q = np.outer(0.5 * np.sin(np.pi * t), np.ones(J))
    qd = np.outer(0.5 * np.pi * np.cos(np.pi * t), np.ones(J))
    rw = np.zeros((N, 6))
    rw[:, 2], rw[:, 4] = 0.005 * BW, 0.005 * BW * H
    rw[np.abs(t - T_IMP) <= W_IMP, 1] = 2.0 * BW
    ext = np.column_stack([np.zeros((N, 2)), np.full(N, BW), np.zeros((N, 3))])
    hd = ext + np.column_stack([np.full(N, 0.004 * BW), np.zeros((N, 5))])
    lh = ((-0.25, -0.1), (-0.05, -0.1), (-0.05, 0.15), (-0.25, 0.15))
    rh = ((0.05, -0.1), (0.25, -0.1), (0.25, 0.15), (0.05, 0.15))
    fn = {"left": np.full(N, 0.5 * BW), "right": np.full(N, 0.5 * BW)}
    cop = np.column_stack([np.zeros(N), np.full(N, 0.02)])
    s = np.full(N, 1e-3)
    a1 = (t, BW, H, T_IMP, W_IMP, rw, 40.5, 40.0, s, 0.5 * s)
    a2 = (q, q + math.radians(0.4), qd, _torques(), CAP, cop, fn)
    inp = cba.BaselineAdmissionInput(*a1, *a2, {"left": lh, "right": rh}, hd, ext)
    return replace(inp, **overrides) if overrides else inp


def test_thresholds_enforce_preregistered_defaults_and_reject_loosening() -> None:
    """Default thresholds match the contract and reject loosened overrides."""
    t = cba.BaselineAdmissionThresholds()
    exp = (
        ("root_force_bw_fraction", 0.02),
        ("root_moment_bw_height_fraction", 0.02),
        ("impact_impulse_error_fraction", 0.05),
        ("stance_slip_m", 5e-3),
        ("grip_weld_gap_m", 2e-3),
        ("replay_joint_rms_deg", 2.0),
        ("feedback_rms_capacity_fraction", 0.05),
    )
    for k, v in exp:
        assert getattr(t, k) == pytest.approx(v)
        with pytest.raises(ValueError):
            cba.BaselineAdmissionThresholds(**{k: v * 2.0})  # type: ignore[arg-type]
    assert t.replay_joint_rms_rad == pytest.approx(math.radians(2.0))


def test_valid_balanced_baseline_is_admitted_and_serializable() -> None:
    """A valid balanced canonical-v2 synthetic baseline passes all gates."""
    res = cba.evaluate_canonical_baseline_admission(_valid_input())
    r = res.interval_record
    assert res.admitted and not res.blockers and res.root_wrench_audit.admitted
    assert r.badge == cba.BADGE_FORWARD_REPLAYED and r.n_valid_frames == N
    assert res.mechanical_work_audit["work_closure_error_j"] == pytest.approx(0.0)
    p = json.loads(json.dumps(res.to_dict()))
    assert p["admitted"] and p["interval_record"]["badge"] == cba.BADGE_FORWARD_REPLAYED


def test_torque_channel_decomposition_identity_and_work_audit() -> None:
    """Torque channels reject broken identity and audit mechanical work."""
    d = _torques()
    work = d.mechanical_work_audit(np.linspace(0.0, 1.0, N), np.ones((N, J)))
    assert work["work_closure_error_j"] == pytest.approx(0.0, abs=1e-9)
    ch = (d.feedforward, d.intervention, d.balance_correction, d.saturation)
    with pytest.raises(ValueError, match="realized"):
        cba.TorqueChannelDecomposition(*ch, d.realized + 0.5)


def test_admitted_interval_cropping_and_badge_downgrade() -> None:
    """Cropping restricts valid frames; missing or failing replay downgrades badge."""
    t, span = np.linspace(0.0, 1.0, N), (0.2, 0.8)
    ok, no = cba.BADGE_FORWARD_REPLAYED, cba.BADGE_ALLOCATION_ONLY
    build = cba.AdmittedIntervalRecord.build
    rec = build(t, candidate_interval=span, replay_passed=True)
    assert rec.badge == ok and rec.badge_for_time(0.5) == ok
    assert rec.badge_for_time(0.05) == no
    assert rec.crop_array(t).size == rec.n_valid_frames
    rw = np.zeros((N, 6))
    rw[t < 0.2, 2], rw[t > 0.8, 2] = 0.20 * BW, 0.20 * BW
    ev = cba.evaluate_canonical_baseline_admission
    res = ev(_valid_input(root_wrench=rw, candidate_interval_s=span))
    assert res.admitted and res.interval_record.badge == ok
    m = res.interval_record.frame_valid_mask
    assert not any(m[i] for i, v in enumerate(t) if v < 0.2 or v > 0.8)


def test_each_gate_violation_fails_closed_with_named_blocker() -> None:
    """Any single gate violation fails closed with a named blocker and diagnostics."""
    base, z5 = _valid_input(), np.zeros((N, 5))
    q, ext = np.asarray(base.reference_q_rad), np.asarray(base.external_wrench_com)
    ok_b, no_b = cba.BADGE_FORWARD_REPLAYED, cba.BADGE_ALLOCATION_ONLY
    bad_fz = {"left": np.full(N, BW), "right": np.zeros(N)}
    rf = np.column_stack([np.full(N, 0.03 * BW), z5])
    rm = np.column_stack([z5, np.full(N, 0.03 * BW * H)])
    cd = ext + np.column_stack([np.full(N, 0.05 * BW), z5])
    cop_ov = {"cop_xy_m": np.full((N, 2), 0.5), "foot_normal_forces_n": bad_fz}
    cases: tuple[tuple[str, str, dict[str, Any]], ...] = (
        ("root_force", ok_b, {"root_wrench": rf}),
        ("root_moment", ok_b, {"root_wrench": rm}),
        ("impact_impulse_error", ok_b, {"impact_impulse_realized": 43.0}),
        ("stance_slip", ok_b, {"stance_slip_m": np.full(N, 6e-3)}),
        ("grip_weld_gap", ok_b, {"grip_weld_gap_m": np.full(N, 2.5e-3)}),
        ("replay_joint_rms", no_b, {"replay_q_rad": q + math.radians(2.5)}),
        ("replay_joint_rms", no_b, {"replay_q_rad": None}),
        ("cop_outside_support_hull", ok_b, cop_ov),
        ("centroidal_momentum_closure", ok_b, {"centroidal_momentum_dot": cd}),
        ("phase_feedback_rms", ok_b, {"torque_decomposition": _torques(6.0)}),
    )
    for blocker, badge, ov in cases:
        res = cba.evaluate_canonical_baseline_admission(replace(base, **ov))
        assert not res.admitted and blocker in res.blockers
        assert res.interval_record.badge == badge and res.metrics
        assert res.mechanical_work_audit


@pytest.mark.parametrize("value", [True, False, np.bool_(True)])
@pytest.mark.parametrize(
    "name", ["replay_joint_rms_deg", "cop_min_load_bw_fraction", "stance_slip_m"]
)
def test_thresholds_reject_boolean_values(name: str, value: Any) -> None:
    """A bool is not a tolerance: True would silently become 1.0."""
    with pytest.raises(TypeError, match=name):
        cba.BaselineAdmissionThresholds(**{name: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [True, np.bool_(True)])
def test_torque_identity_tolerance_rejects_boolean(value: Any) -> None:
    """``identity_atol=True`` would loosen the torque identity to 1 N m."""
    z, one = np.zeros((3, 2)), np.ones((3, 2))
    with pytest.raises(TypeError, match="identity_atol"):
        cba.TorqueChannelDecomposition(z, z, z, z, one, identity_atol=value)


@pytest.mark.parametrize(
    "name", ["body_weight_n", "height_m", "impact_time_s", "impact_window_s"]
)
@pytest.mark.parametrize("value", [True, np.bool_(True)])
def test_admission_input_scalars_reject_boolean(name: str, value: Any) -> None:
    """Body weight, height and the impact timing must be real numbers, not bools."""
    with pytest.raises(TypeError, match=name):
        cba.evaluate_canonical_baseline_admission(_valid_input(**{name: value}))


def test_real_numbers_and_numpy_scalars_are_still_accepted() -> None:
    """Fail-closed on bool must not reject ints or numpy floats."""
    res = cba.evaluate_canonical_baseline_admission(
        _valid_input(body_weight_n=np.float64(BW), height_m=H)
    )
    assert res.admitted
    assert cba.BaselineAdmissionThresholds(replay_joint_rms_deg=np.float64(1.5))


# -- phase-wise feedback RMS (contract item 2, Owner Option A) -----------------
PHASES = {
    "backswing": (0.0, 0.6),
    "downswing": (0.6, 0.72),
    "impact": (0.72, 0.78),
    "follow_through": (0.78, 1.0),
}
BURST_NM = 12.0  # 12 % of CAP, inside the impact phase only


def _burst_torques() -> cba.TorqueChannelDecomposition:
    """Feedback within capacity except a burst confined to the impact phase."""
    d, t = _torques(), np.linspace(0.0, 1.0, N)
    bal = d.balance_correction.copy()
    lo, hi = PHASES["impact"]
    bal[(t >= lo) & (t <= hi)] = BURST_NM
    ff, iv, sat = d.feedforward, d.intervention, d.saturation
    return cba.TorqueChannelDecomposition(ff, iv, bal, sat, ff + iv + bal + sat)


def test_phase_feedback_rms_reports_each_phase() -> None:
    """Each phase gets its own capacity-normalized feedback RMS."""
    t = np.linspace(0.0, 1.0, N)
    rms = _burst_torques().phase_feedback_rms_normalized(CAP, t, PHASES)
    assert list(rms) == list(PHASES)
    assert rms["impact"] == pytest.approx(BURST_NM / CAP)
    for name in ("backswing", "follow_through"):
        assert rms[name] == pytest.approx(1.5 / CAP)


def test_whole_interval_rms_hides_an_impact_burst() -> None:
    """Without phases the burst averages out; with phases it blocks admission."""
    ev = cba.evaluate_canonical_baseline_admission
    burst = _valid_input(torque_decomposition=_burst_torques())
    whole = ev(burst)
    assert whole.admitted
    assert whole.metrics["feedback_rms_capacity"] < 0.05
    phased = ev(replace(burst, swing_phases_s=PHASES))
    assert not phased.admitted
    assert phased.blockers == ("phase_feedback_rms:impact",)
    assert phased.metrics["feedback_rms_capacity.impact"] == pytest.approx(
        BURST_NM / CAP
    )


def test_phased_valid_baseline_is_admitted_with_per_phase_metrics() -> None:
    res = cba.evaluate_canonical_baseline_admission(_valid_input(swing_phases_s=PHASES))
    assert res.admitted and not res.blockers
    for name in PHASES:
        assert res.metrics[f"feedback_rms_capacity.{name}"] < 0.05
    assert json.loads(json.dumps(res.to_dict()))["admitted"]


BAD_PHASES: list[Any] = [
    {},
    [("impact", (0.72, 0.78))],
    {"": (0.0, 0.5)},
    {7: (0.0, 0.5)},
    {"impact": (0.78, 0.72)},
    {"impact": (0.5, 0.5)},
    {"impact": (math.nan, 0.78)},
    {"impact": (0.72, math.inf)},
    {"impact": (True, 0.78)},
    {"impact": ("0.72", 0.78)},
    {"impact": (0.72,)},
    {"impact": (0.0, 0.001)},  # fewer than two samples in the phase
]


@pytest.mark.parametrize("phases", BAD_PHASES)
def test_phase_feedback_rms_rejects_bad_phases(phases: Any) -> None:
    t = np.linspace(0.0, 1.0, N)
    with pytest.raises((ValueError, TypeError)):
        _torques().phase_feedback_rms_normalized(CAP, t, phases)


def test_phase_outside_the_admitted_interval_fails_closed() -> None:
    """A phase with no admitted samples is a caller error, not a silent pass."""
    inp = _valid_input(swing_phases_s=PHASES, candidate_interval_s=(0.0, 0.785))
    with pytest.raises(ValueError, match="follow_through"):
        cba.evaluate_canonical_baseline_admission(inp)
