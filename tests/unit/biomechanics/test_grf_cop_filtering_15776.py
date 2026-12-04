# fmt: off
"""Tests for #15776 WP-3: Contact hysteresis, zero-phase Butterworth wrench filtering & BoS validity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.biomechanics.cop_grf_replay_harness import ContactPointRecord, point_in_polygon_2d
from src.shared.python.biomechanics.grf_cop_filtering import (
    FilterProvenance, FilteredGrfCopStream, GrfHysteresisConfig,
    compute_raw_fz_hysteresis, process_grf_cop_stream, zero_phase_filter_wrench_6d,
)

pytestmark = pytest.mark.unit


def _make_frames(
    times_s: np.ndarray, forces: np.ndarray, *,
    point: tuple[float, float, float] = (0.1, 0.0, 0.0), torques: np.ndarray | None = None,
) -> list[list[ContactPointRecord]]:
    """Build per-frame single-contact lists for deterministic stream tests."""
    zero = (0.0, 0.0, 0.0)
    return [[ContactPointRecord(
        f"c_{i}", "calcn_l", "left", point,
        (float(forces[i, 0]), float(forces[i, 1]), float(forces[i, 2])),
        zero if torques is None else (float(torques[i, 0]), float(torques[i, 1]), float(torques[i, 2])),
    )] for i in range(len(times_s))]


def test_hysteresis_thresholds_bw_scaling_and_floors() -> None:
    """Hysteresis config enforces max(20 N, 0.03*BW) engage and max(10 N, 0.015*BW) release."""
    c0, c1, c2 = GrfHysteresisConfig(), GrfHysteresisConfig(body_weight_n=1000.0, dwell_s=0.02), GrfHysteresisConfig(body_weight_n=500.0)
    assert (c0.engage_n, c0.release_n, c0.dwell_s) == pytest.approx((20.0, 10.0, 0.015))
    assert (c1.engage_n, c1.release_n, c1.dwell_s) == pytest.approx((30.0, 15.0, 0.02))
    assert (c2.engage_n, c2.release_n) == pytest.approx((20.0, 10.0))


def test_raw_fz_hysteresis_dwell_gate_alpha_and_segment_id() -> None:
    """Raw-Fz hysteresis gates chatter via dwell_s, bounds gate_alpha in [0, 1], and breaks segments."""
    times = np.arange(20, dtype=float) * 0.005
    raw_fz = np.array([300.0, 300.0, 300.0, 300.0, 5.0, 15.0, 15.0, 5.0, 5.0, 5.0, 5.0, 5.0, 25.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0, 250.0])
    gate = compute_raw_fz_hysteresis(times, raw_fz, GrfHysteresisConfig(dwell_s=0.015))
    assert all(0.0 <= a <= 1.0 for a in gate.gate_alpha)
    assert gate.in_contact[0] is True and gate.gate_alpha[0] == pytest.approx(1.0)
    assert gate.in_contact[4] is True and gate.gate_alpha[4] == pytest.approx(0.0) and gate.cop_segment_id[4] > gate.cop_segment_id[3]
    assert gate.gate_alpha[5] == pytest.approx(0.5)
    assert gate.in_contact[10] is False and gate.contact_state[10] == "flight"
    assert gate.in_contact[16] is True and gate.cop_segment_id[16] == 2


def test_zero_phase_butterworth_6d_cutoff_design_and_attenuation() -> None:
    """Dual-pass 2nd-order Butterworth uses ~22.4 Hz design for 18 Hz effective cutoff with zero phase."""
    t = np.arange(250, dtype=float) / 250.0
    pulse = 500.0 * np.exp(-0.5 * ((t - 0.5) / 0.08) ** 2)
    noise = 40.0 * np.sin(2.0 * math.pi * 60.0 * t)
    wrench = np.column_stack([0.1 * pulse + 0.5 * noise, -0.05 * pulse + 0.5 * noise, pulse + noise, 0.02 * pulse + 0.2 * noise, -0.04 * pulse + 0.2 * noise, 0.01 * pulse + 0.1 * noise])
    filtered, prov = zero_phase_filter_wrench_6d(t, wrench, effective_cutoff_hz=18.0, order=2)

    assert isinstance(prov, FilterProvenance) and prov.applied is True and (prov.filter_order, prov.passes) == (2, 2)
    assert prov.effective_cutoff_hz == pytest.approx(18.0)
    assert prov.design_cutoff_hz == pytest.approx(18.0 / ((math.sqrt(2.0) - 1.0) ** 0.25), rel=1e-4)
    assert prov.design_cutoff_hz == pytest.approx(22.4369, abs=0.05)
    assert abs(int(np.argmax(filtered[:, 2])) - 125) <= 1
    assert float(np.std(filtered[50:200, 2] - pulse[50:200])) < 0.1 * float(np.std(wrench[50:200, 2] - pulse[50:200]))

    w_tone = np.zeros_like(wrench)
    w_tone[:, 2] = np.sin(2.0 * math.pi * 18.0 * t)
    f_tone, _ = zero_phase_filter_wrench_6d(t, w_tone, effective_cutoff_hz=18.0, order=2)
    assert float(np.std(f_tone[50:200, 2]) / np.std(w_tone[50:200, 2])) == pytest.approx(1.0 / math.sqrt(2.0), abs=0.04)


def test_zero_phase_butterworth_short_span_and_low_fs_raw_fallback() -> None:
    """Short spans and low sample rates fall back cleanly to raw wrench with provenance recorded."""
    t_s, w_s = np.arange(5, dtype=float) * 0.005, np.ones((5, 6), dtype=float) * 100.0
    f_s, p_s = zero_phase_filter_wrench_6d(t_s, w_s)
    assert p_s.applied is False and p_s.mode == "raw_fallback" and p_s.label == "raw_fallback" and np.allclose(f_s, w_s)

    t_l, w_l = np.arange(40, dtype=float) / 30.0, np.ones((40, 6), dtype=float) * 200.0
    f_l, p_l = zero_phase_filter_wrench_6d(t_l, w_l, effective_cutoff_hz=18.0)
    assert p_l.applied is False and p_l.mode == "raw_fallback" and np.allclose(f_l, w_l)


def test_impulse_preservation_across_zero_phase_filtering() -> None:
    """Vertical impulse sum(Fz * dt) is preserved across zero-phase Butterworth filtering."""
    dt, t = 0.005, np.arange(200, dtype=float) * 0.005
    wrench = np.zeros((len(t), 6), dtype=float)
    wrench[:, 2] = np.where((t >= 0.2) & (t <= 0.8), 700.0 * np.sin(math.pi * (t - 0.2) / 0.6) + 30.0 * np.sin(2.0 * math.pi * 55.0 * t), 0.0)
    filtered, prov = zero_phase_filter_wrench_6d(t, wrench)
    assert prov.applied is True and float(np.sum(filtered[:, 2]) * dt) == pytest.approx(float(np.sum(wrench[:, 2]) * dt), rel=5e-3)


def test_wrench_filtered_before_cop_and_preserves_both_streams() -> None:
    """process_grf_cop_stream filters 6D wrench about origin before CoP and preserves raw & smoothed."""
    t = np.arange(100, dtype=float) / 200.0
    noise = 25.0 * np.sin(2.0 * math.pi * 65.0 * t)
    forces = np.column_stack([20.0 + 0.5 * noise, np.full_like(t, 5.0), 400.0 + noise])
    stream = process_grf_cop_stream(t, _make_frames(t, forces, point=(0.12, 0.02, 0.0)), foot_hulls={"left": [(0.0, -0.05), (0.25, -0.05), (0.25, 0.08), (0.0, 0.08)]}, origin=(0.0, 0.0, 0.1))
    assert isinstance(stream, FilteredGrfCopStream) and stream.filter_provenance.applied is True
    raw_xs = np.array([c[0] for c in stream.raw_cop_m[25:75] if c is not None])
    filt_xs = np.array([c[0] for c in stream.filtered_cop_m[25:75] if c is not None])
    assert np.mean(filt_xs) == pytest.approx(0.12, abs=1e-3) and float(np.std(filt_xs)) <= float(np.std(raw_xs)) + 1e-12


def test_normal_torsion_mz_invariance_of_cop() -> None:
    """Normal torsion Mz (tau_z) leaves both raw and smoothed CoP strictly invariant."""
    t = np.arange(60, dtype=float) * 0.005
    forces = np.column_stack([np.full_like(t, 15.0), np.full_like(t, -5.0), np.full_like(t, 350.0)])
    torques_mz = np.column_stack([np.zeros_like(t), np.zeros_like(t), 40.0 * np.sin(2.0 * math.pi * 8.0 * t)])
    s0, s1 = process_grf_cop_stream(t, _make_frames(t, forces)), process_grf_cop_stream(t, _make_frames(t, forces, torques=torques_mz))
    for idx in range(len(t)):
        assert s0.raw_cop_m[idx] == pytest.approx(s1.raw_cop_m[idx]) and s0.filtered_cop_m[idx] == pytest.approx(s1.filtered_cop_m[idx])
    assert s0.filtered_wrench_o[10][1][2] != pytest.approx(s1.filtered_wrench_o[10][1][2], abs=1e-3)


def test_denominator_undershoot_never_divides_and_breaks_segment() -> None:
    """When Fz < release_n, CoP is None (never divided by tiny Fz), bos_valid=False, segment increments."""
    t, fz = np.arange(40, dtype=float) * 0.005, np.full(40, 300.0)
    fz[15:25] = 0.2
    forces = np.column_stack([np.full_like(t, 10.0), np.zeros_like(t), fz])
    torques = np.column_stack([np.zeros_like(t), np.full_like(t, 50.0), np.zeros_like(t)])
    stream = process_grf_cop_stream(t, _make_frames(t, forces, torques=torques), foot_hulls={"left": [(0.0, -0.05), (0.2, -0.05), (0.2, 0.05), (0.0, 0.05)]})
    assert stream.cop_segment_id[15] > stream.cop_segment_id[10]
    for idx in range(15, 25):
        assert stream.raw_cop_m[idx] is None and stream.filtered_cop_m[idx] is None and stream.bos_valid[idx] is False
    assert stream.filtered_cop_m[35] is not None and stream.cop_segment_id[35] > stream.cop_segment_id[10]


def test_bos_validity_margin_no_silent_clamping_and_pressure_centroid() -> None:
    """Out-of-hull CoP sets bos_valid=False and negative margin without clamping; pressure centroid stays inside."""
    t, hull = np.arange(30, dtype=float) * 0.005, [(0.0, -0.05), (0.2, -0.05), (0.2, 0.05), (0.0, 0.05)]
    forces = np.column_stack([np.zeros_like(t), np.zeros_like(t), np.full_like(t, 200.0)])
    torques = np.column_stack([np.zeros_like(t), np.full_like(t, -100.0), np.zeros_like(t)])
    stream = process_grf_cop_stream(t, _make_frames(t, forces, torques=torques), foot_hulls={"left": hull})
    assert stream.bos_valid[15] is False and stream.bos_margin_m[15] == pytest.approx(-0.40, abs=1e-4)
    assert stream.raw_cop_m[15] is not None and stream.raw_cop_m[15][0] == pytest.approx(0.60, abs=1e-4)
    assert stream.filtered_cop_m[15] is not None and stream.filtered_cop_m[15][0] == pytest.approx(0.60, abs=1e-4)
    pc = stream.pressure_centroid_m[15]
    assert pc is not None and point_in_polygon_2d(pc[:2], hull) is True and pc[0] == pytest.approx(0.1)


def test_double_support_active_hull_vs_single_support_collapse() -> None:
    """Active hull combines loaded feet in double support and collapses when one foot unloads."""
    left_h, right_h = [(0.0, -0.10), (0.2, -0.10), (0.2, 0.0), (0.0, 0.0)], [(0.0, 0.10), (0.2, 0.10), (0.2, 0.20), (0.0, 0.20)]
    t = np.arange(30, dtype=float) * 0.005
    frames = [
        [ContactPointRecord(f"l_{i}", "calcn_l", "left", (0.1, -0.05, 0.0), (0.0, 0.0, 150.0)), ContactPointRecord(f"r_{i}", "calcn_r", "right", (0.1, 0.15, 0.0), (0.0, 0.0, 150.0))]
        if i < 15 else
        [ContactPointRecord(f"l_{i}", "calcn_l", "left", (0.1, -0.05, 0.0), (0.0, 0.0, 300.0), (30.0, 0.0, 0.0)), ContactPointRecord(f"r_{i}", "calcn_r", "right", (0.1, 0.15, 0.0), (0.0, 0.0, 4.0))]
        for i in range(len(t))
    ]
    stream = process_grf_cop_stream(t, frames, foot_hulls={"left": left_h, "right": right_h})
    assert stream.contact_state[5] == "double_support" and stream.bos_valid[5] is True and stream.bos_margin_m[5] > 0.0
    assert stream.contact_state[25] == "left_only" and stream.bos_valid[25] is False and stream.bos_margin_m[25] < 0.0
# fmt: on
