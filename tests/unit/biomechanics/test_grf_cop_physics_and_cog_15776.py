# fmt: off
# ruff: noqa: E701, E702, E301, E302, E305
"""Failing-first physics, zero-phase filter, CoP trace & CoG symbol audit (#15776)."""
from __future__ import annotations
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from scipy import signal
from src.shared.python.biomechanics.grf_cop_filtering import GrfHysteresisConfig, process_grf_cop_stream, zero_phase_filter_wrench_6d
from src.shared.python.biomechanics.cop_trace_renderer import (
    PRESSURE_RADIUS_MAX_M, build_cop_pressure_trace_segments, build_golfer_cog_ground_symbol,
    cop_trace_segments_to_csv, cop_trace_segments_to_json, render_cop_pressure_trace_figure,
    render_golfer_cog_symbol_figure,
)
from src.shared.python.biomechanics.grf_cop_physics import (
    GrfCopContractError, compute_cop_and_free_moment, compute_golfer_cog_ground_projection,
    evaluate_cop_bos_margin, reduce_contacts_to_origin_wrench, transport_wrench_origin,
)

GRAVITY_Z = -9.80665
pytestmark = pytest.mark.unit

def test_tv01_newton_euler_equilibrium_and_origin_transport_invariance() -> None:
    """TV-01: Contact wrench reduction, spatial transport, and CoP origin invariance."""
    rng = np.random.default_rng(15776); n_t = 40; z_g = 0.035
    o1 = np.array([0.0, 0.0, 0.0], dtype=np.float64); o2 = np.array([0.42, -0.18, 0.012], dtype=np.float64)
    p1 = np.tile(np.array([0.15, 0.22, z_g]), (n_t, 1)); p2 = np.tile(np.array([0.15, -0.22, z_g]), (n_t, 1))
    f1 = np.column_stack([rng.uniform(-40, 40, n_t), rng.uniform(-40, 40, n_t), np.full(n_t, 420.0)])
    f2 = np.column_stack([rng.uniform(-40, 40, n_t), rng.uniform(-40, 40, n_t), np.full(n_t, 360.0)])
    tau1 = np.column_stack([np.zeros(n_t), np.zeros(n_t), np.full(n_t, 3.5)])
    tau2 = np.column_stack([np.zeros(n_t), np.zeros(n_t), np.full(n_t, -1.2)])
    w_o1 = reduce_contacts_to_origin_wrench([p1, p2], [f1, f2], [tau1, tau2], origin_m=o1)
    w_o2_direct = reduce_contacts_to_origin_wrench([p1, p2], [f1, f2], [tau1, tau2], origin_m=o2)
    w_o2_transported = transport_wrench_origin(w_o1, from_origin_m=o1, to_origin_m=o2)
    np.testing.assert_allclose(w_o2_transported, w_o2_direct, rtol=1e-12, atol=1e-12)
    cop_1, tz_1 = compute_cop_and_free_moment(w_o1, origin_m=o1, z_ground_m=z_g)
    cop_2, tz_2 = compute_cop_and_free_moment(w_o2_direct, origin_m=o2, z_ground_m=z_g)
    np.testing.assert_allclose(cop_1, cop_2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cop_1[:, 2], z_g, atol=1e-15)
    np.testing.assert_allclose(tz_1, tz_2, rtol=1e-12, atol=1e-12)
    assert np.mean(tz_1) == pytest.approx(2.3, abs=0.5)

def test_tv02_zero_phase_butterworth_rejects_causal_phase_lag_and_preserves_impulse() -> None:
    """TV-02: Zero-phase sosfiltfilt has 0-sample lag & conserves vertical impulse vs causal lfilter."""
    fs_hz = 200.0; t = np.arange(0, 500, dtype=np.float64) / fs_hz; f_sig = 4.0
    fz_clean = 760.0 + 180.0 * np.sin(2.0 * np.pi * f_sig * t); hf_noise = 25.0 * np.sin(2.0 * np.pi * 65.0 * t)
    wrench = np.zeros((t.size, 6), dtype=np.float64); wrench[:, 2] = fz_clean + hf_noise; raw_snapshot = wrench.copy()
    filtered, prov = zero_phase_filter_wrench_6d(wrench, fs_hz=fs_hz, cutoff_hz=18.0, order=2)
    assert np.array_equal(wrench, raw_snapshot); assert prov.filter_applied is True
    sl = slice(80, 420); x_ref = fz_clean[sl] - np.mean(fz_clean[sl]); x_zero = filtered[sl, 2] - np.mean(filtered[sl, 2])
    lag_zero = int(np.argmax(np.correlate(x_zero, x_ref, mode="full")) - (x_ref.size - 1)); assert lag_zero == 0
    f_design = 18.0 / ((np.sqrt(2.0) - 1.0) ** 0.25)
    sos = signal.butter(2, f_design, btype="low", fs=fs_hz, output="sos"); causal_fz = signal.sosfilt(sos, wrench[:, 2])
    x_causal = causal_fz[sl] - np.mean(causal_fz[sl])
    lag_causal = int(np.argmax(np.correlate(x_causal, x_ref, mode="full")) - (x_ref.size - 1)); assert lag_causal > 0
    imp_raw = float(np.trapezoid(wrench[:, 2], x=t)); imp_filt = float(np.trapezoid(filtered[:, 2], x=t))
    assert abs(imp_filt - imp_raw) / imp_raw <= 1e-3

def test_tv03_low_fz_singularity_and_hysteresis_emit_nan_without_origin_clamping() -> None:
    """TV-03: Airborne / near-zero Fz emits NaN CoP & breaks cop_segment_id (no origin clamping)."""
    fs_hz = 200.0; n_t = 160; wrench = np.zeros((n_t, 6), dtype=np.float64)
    wrench[:, 2] = 750.0; wrench[:, 4] = -750.0 * 0.25
    wrench[50:90, 2] = 1e-7; wrench[50:90, 4] = -5.0
    cfg = GrfHysteresisConfig(body_weight_n=750.0); stream = process_grf_cop_stream(wrench, fs_hz=fs_hz, config=cfg)
    assert np.all(np.isnan(stream.cop_xy[55:85])); assert np.all(stream.cop_segment_id[55:85] == -1)
    assert stream.cop_segment_id[20] == 0; assert stream.cop_segment_id[120] == 1

def test_tv04_bos_convex_hull_flags_exterior_cop_without_silent_clamping() -> None:
    """TV-04: Exterior CoP sets bos_valid=False & bos_margin_m < 0 while preserving unclipped CoP."""
    hull_xy = np.array([[0.0, 0.0], [0.28, 0.0], [0.28, 0.12], [0.0, 0.12]], dtype=np.float64)
    cop_xy = np.array([[0.14, 0.06], [0.43, 0.06], [np.nan, np.nan]], dtype=np.float64)
    res = evaluate_cop_bos_margin(cop_xy, hull_xy)
    assert res.bos_valid.tolist() == [True, False, False]
    assert res.bos_margin_m[0] == pytest.approx(0.06, abs=1e-12)
    assert res.bos_margin_m[1] == pytest.approx(-0.15, abs=1e-12)
    assert np.isnan(res.bos_margin_m[2]); np.testing.assert_array_equal(res.cop_xy[1], np.array([0.43, 0.06]))

def test_tv05_cop_pressure_trace_breaks_across_unloaded_segments() -> None:
    """TV-05: Pressure trace renderer emits disjoint polylines per cop_segment_id."""
    cop_xyz = np.array([[0.10, 0.02, 0.0], [0.12, 0.03, 0.0], [np.nan, np.nan, np.nan], [0.20, -0.01, 0.0], [0.22, -0.02, 0.0]], dtype=np.float64)
    fz = np.array([600.0, 720.0, 0.0, 680.0, 750.0], dtype=np.float64); seg_ids = np.array([0, 0, -1, 1, 1], dtype=np.int64)
    segments = build_cop_pressure_trace_segments(cop_xyz, fz_n=fz, cop_segment_id=seg_ids)
    assert len(segments) == 2
    assert segments[0].segment_id == 0 and segments[0].points_xy.shape == (2, 2)
    assert segments[1].segment_id == 1 and segments[1].points_xy.shape == (2, 2)
    assert np.all(np.isfinite(segments[0].points_xy)) and np.all(np.isfinite(segments[1].points_xy))

def test_tv06_golfer_cog_ground_projection_and_static_cop_closure() -> None:
    """TV-06: Whole-body CoG ground projection matches static CoP and builds quadrant symbol."""
    masses = np.array([45.0, 20.0, 12.6], dtype=np.float64); m_tot = float(np.sum(masses))
    coms = np.array([[[0.10, 0.00, 1.05], [0.22, 0.06, 0.85], [0.02, -0.10, 0.45]], [[0.11, 0.01, 1.04], [0.23, 0.07, 0.84], [0.03, -0.09, 0.45]], [[0.12, 0.02, 1.03], [0.24, 0.08, 0.83], [0.04, -0.08, 0.45]]], dtype=np.float64)
    hull_xy = np.array([[-0.10, -0.25], [0.35, -0.25], [0.35, 0.25], [-0.10, 0.25]], dtype=np.float64); z_g = 0.02
    proj = compute_golfer_cog_ground_projection(masses, coms, z_ground_m=z_g, bos_hull_xy=hull_xy)
    expected_cog0 = np.sum(masses[:, None] * coms[0], axis=0) / m_tot
    np.testing.assert_allclose(proj.cog_xyz[0], expected_cog0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(proj.cog_ground_z, z_g, atol=1e-15); assert bool(proj.cog_in_bos[0]) is True
    fz = m_tot * abs(GRAVITY_Z)
    wrench_static = np.array([[0.0, 0.0, fz, expected_cog0[1] * fz, -expected_cog0[0] * fz, 0.0]], dtype=np.float64)
    cop_static, _ = compute_cop_and_free_moment(wrench_static, origin_m=np.zeros(3), z_ground_m=z_g)
    np.testing.assert_allclose(cop_static[0, :2], proj.cog_ground_xy[0], atol=1e-11)
    sym = build_golfer_cog_ground_symbol(proj.cog_ground_xy[0], radius_m=0.020)
    assert sym.radius_m == pytest.approx(0.020, abs=1e-15); assert len(sym.quadrants) == 4

def test_tv07_short_span_raw_fallback_provenance() -> None:
    """TV-07: T <= 9 falls back cleanly to raw wrench without ValueError & logs FilterProvenance."""
    wrench_short = np.ones((7, 6), dtype=np.float64) * 500.0
    out, prov = zero_phase_filter_wrench_6d(wrench_short, fs_hz=200.0, cutoff_hz=18.0, order=2)
    np.testing.assert_array_equal(out, wrench_short)
    assert prov.filter_applied is False; assert prov.fallback_reason == "short_span"; assert prov.min_required_samples == 10

@pytest.mark.parametrize("bad_fn", [
    # Python list keeps bool visible pre-coercion (np.array mixes bool+float to float64).
    lambda: compute_cop_and_free_moment([[True, 0.0, 700.0, 0.0, 0.0, 0.0]], origin_m=np.zeros(3), z_ground_m=0.0),
    lambda: compute_cop_and_free_moment(np.array([[0.0, 0.0, np.nan, 0.0, 0.0, 0.0]]), origin_m=np.zeros(3), z_ground_m=0.0),
    lambda: compute_cop_and_free_moment(np.array([[0.0, 0.0, np.inf, 0.0, 0.0, 0.0]]), origin_m=np.zeros(3), z_ground_m=0.0),
    lambda: compute_golfer_cog_ground_projection([True, 50.0], np.zeros((2, 2, 3), dtype=np.float64), z_ground_m=0.0, bos_hull_xy=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])),
])
def test_tv08_dbc_rejects_bool_and_nonfinite_pre_coercion(bad_fn: object) -> None:
    """TV-08: Fail-closed pre-coercion rejection of bool / np.bool_ and NaN/Inf."""
    with pytest.raises((GrfCopContractError, ValueError, TypeError)):
        bad_fn()  # type: ignore[operator]

def test_tv09_contact_reduction_rejects_mismatched_time_lengths() -> None:
    """TV-09: Contacts with different time lengths raise instead of silently broadcasting."""
    short = np.zeros((1, 3), dtype=np.float64); long = np.ones((10, 3), dtype=np.float64)
    with pytest.raises(GrfCopContractError, match="time length"):
        reduce_contacts_to_origin_wrench([short, long], [short, long], [short, long])

def test_tv10_filter_scalar_contracts_are_strict_and_fs_is_forwarded() -> None:
    """TV-10: bool/NaN scalars are rejected pre-coercion, np.integer fs_hz is accepted, and fs_hz reaches provenance."""
    w = np.full((40, 6), 500.0, dtype=np.float64); t = np.arange(40, dtype=np.float64) / 200.0
    for bad_cutoff in (True, np.bool_(True), np.nan, np.inf, "200"):
        with pytest.raises(GrfCopContractError):
            zero_phase_filter_wrench_6d(w, fs_hz=200.0, cutoff_hz=bad_cutoff)  # type: ignore[arg-type]
    for bad_effective in (True, np.bool_(True), np.nan):
        with pytest.raises(GrfCopContractError):
            zero_phase_filter_wrench_6d(w, fs_hz=200.0, effective_cutoff_hz=bad_effective)  # type: ignore[arg-type]
        with pytest.raises(GrfCopContractError):
            zero_phase_filter_wrench_6d(w, fs_hz=200.0, order=bad_effective)  # type: ignore[arg-type]
    with pytest.raises(GrfCopContractError):
        zero_phase_filter_wrench_6d(t, w, fs_hz=np.nan)
    with pytest.raises(GrfCopContractError):
        zero_phase_filter_wrench_6d(w, fs_hz=np.bool_(True))  # type: ignore[arg-type]
    with pytest.raises(GrfCopContractError):
        process_grf_cop_stream(w, fs_hz=np.nan)
    stream = process_grf_cop_stream(w, fs_hz=np.int64(200))
    assert stream.filter_provenance.sample_rate_hz == pytest.approx(200.0)
    single = process_grf_cop_stream(np.full((1, 6), 500.0), fs_hz=200.0)
    assert single.filter_provenance.sample_rate_hz == pytest.approx(200.0)

def test_tv11_pressure_radius_normalization_ignores_non_finite_cop_samples() -> None:
    """TV-11: A finite-Fz sample with non-finite CoP never inflates the shared Fz normalization."""
    cop_xyz = np.array([[0.10, 0.00, 0.0], [np.nan, np.nan, np.nan], [0.20, 0.00, 0.0]], dtype=np.float64)
    segments = build_cop_pressure_trace_segments(cop_xyz, fz_n=np.array([500.0, 1000.0, 500.0]), cop_segment_id=np.array([0, 0, 1], dtype=np.int64))
    assert [s.segment_id for s in segments] == [0, 1]
    for seg in segments:
        np.testing.assert_allclose(seg.pressure_radius_m, PRESSURE_RADIUS_MAX_M)

def test_tv12_trace_exporters_and_headless_figure_renderers() -> None:
    """TV-12: JSON/CSV exporters are deterministic and both Agg renderers produce titled figures."""
    cop_xyz = np.array([[0.10, 0.02, 0.0], [0.12, 0.03, 0.0], [np.nan, np.nan, np.nan], [0.20, -0.01, 0.0]], dtype=np.float64)
    fz = np.array([600.0, 720.0, 0.0, 680.0], dtype=np.float64); seg_ids = np.array([0, 0, -1, 1], dtype=np.int64)
    segments = build_cop_pressure_trace_segments(cop_xyz, fz_n=fz, cop_segment_id=seg_ids)
    payload = json.loads(cop_trace_segments_to_json(segments))
    assert [row["segment_id"] for row in payload] == [0, 1]
    assert payload[0]["points_xy"] == segments[0].points_xy.tolist()
    assert cop_trace_segments_to_json(segments) == cop_trace_segments_to_json(segments)
    rows = cop_trace_segments_to_csv(segments).strip().splitlines()
    assert rows[0] == "segment_id,x_m,y_m,fz_n,pressure_radius_m"
    assert len(rows) == 1 + sum(len(s.points_xy) for s in segments)
    assert rows[1].startswith("0,")
    pytest.importorskip("matplotlib")
    fig = render_cop_pressure_trace_figure(cop_xyz, fz, seg_ids)
    assert fig.axes[0].get_title() == "CoP Pressure Trace"
    sym = build_golfer_cog_ground_symbol((0.1, 0.2), radius_m=0.02)
    cog_fig = render_golfer_cog_symbol_figure(sym)
    assert cog_fig.axes[0].get_title() == "Golfer CoG Symbol"

def test_tv13_trace_module_imports_without_optional_matplotlib() -> None:
    """TV-13: Pure helpers import and run when matplotlib is unavailable (optional plotting extra)."""
    code = (
        "import sys\n"
        "sys.modules['matplotlib'] = None\n"
        "import numpy as np\n"
        "from src.shared.python.biomechanics.cop_trace_renderer import build_cop_pressure_trace_segments, cop_trace_segments_to_json\n"
        "seg = build_cop_pressure_trace_segments(np.array([[0.0, 0.0, 0.0]]), np.array([1.0]), np.array([0]))\n"
        "assert cop_trace_segments_to_json(seg)\n"
        "print('ok')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"
# fmt: on
