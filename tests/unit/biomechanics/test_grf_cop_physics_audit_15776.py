"""Failing-first TDD & DbC audit tests for UpstreamDrift#15776 (TV-01..TV-07)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from src.shared.python.biomechanics.grf_cop_filtering import (
    GrfHysteresisConfig,
    process_grf_cop_stream,
    zero_phase_filter_wrench_6d,
)
from src.shared.python.biomechanics.grf_cop_physics import (
    GrfCopContractError,
    audit_cog_cop_moment_balance,
    compute_cop_and_free_moment,
    evaluate_cop_bos_margin,
    reduce_contacts_to_origin_wrench,
)

pytestmark = pytest.mark.unit

GRAVITY_Z = -9.80665


def test_tv01_zero_phase_filtfilt_symmetry_on_synthetic_step_and_impulse() -> None:
    """TV-01: Dual-pass filtfilt exhibits symmetric zero-lag response & conserves impulse."""
    fs_hz = 200.0
    n_t = 401
    t = np.arange(n_t, dtype=np.float64) / fs_hz
    wrench = np.zeros((n_t, 6), dtype=np.float64)
    # Symmetric rectangular step + centered impulse at index 200
    wrench[150:251, 2] = 800.0
    wrench[200, 2] += 400.0
    raw_copy = wrench.copy()

    filtered, prov = zero_phase_filter_wrench_6d(
        wrench, fs_hz=fs_hz, cutoff_hz=18.0, order=2
    )
    assert np.array_equal(wrench, raw_copy)
    assert prov.filter_applied is True

    # Time-reversal symmetry around center sample 200 proves zero phase distortion
    left = filtered[120:200, 2]
    right = filtered[201:281, 2][::-1]
    np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)

    # Contrast with causal single-pass filter (breaks symmetry)
    f_design = 18.0 / ((np.sqrt(2.0) - 1.0) ** 0.25)
    sos = signal.butter(2, f_design, btype="low", fs=fs_hz, output="sos")
    causal = signal.sosfilt(sos, wrench[:, 2])
    assert not np.allclose(causal[120:200], causal[201:281][::-1], atol=1.0)

    # Vertical impulse preservation within 0.1%
    imp_raw = float(np.trapezoid(wrench[:, 2], x=t))
    imp_filt = float(np.trapezoid(filtered[:, 2], x=t))
    assert abs(imp_filt - imp_raw) / imp_raw <= 1e-3


def test_tv02_cop_nan_guard_during_flight_unloading_and_tensile_fz_rejection() -> None:
    """TV-02: Airborne unload emits NaN CoP (no origin clamp); tensile Fz < 0 fails closed."""
    fs_hz = 200.0
    wrench = np.zeros((160, 6), dtype=np.float64)
    wrench[:, 2] = 750.0
    wrench[:, 4] = -750.0 * 0.22  # CoP x = 0.22 m
    # Flight / unloading window (frames 50..89 = 200 ms > 15 ms dwell) with tiny moment residual
    wrench[50:90, 2] = 1e-8
    wrench[50:90, 4] = -2.5

    stream = process_grf_cop_stream(
        wrench, fs_hz=fs_hz, config=GrfHysteresisConfig(body_weight_n=750.0)
    )
    assert np.all(np.isnan(stream.cop_xy[55:85]))
    assert np.all(stream.cop_segment_id[55:85] == -1)
    assert stream.cop_segment_id[20] == 0 and stream.cop_segment_id[120] == 1

    # Tensile vertical GRF (Fz < 0) violates unilateral contact contract
    wrench_tensile = wrench.copy()
    wrench_tensile[15, 2] = -15.0
    with pytest.raises(GrfCopContractError):
        compute_cop_and_free_moment(
            wrench_tensile, origin_m=np.zeros(3), z_ground_m=0.0
        )


def test_tv03_cop_bos_containment_and_no_silent_clamping() -> None:
    """TV-03: CoP bounded within support polygon when Fz > threshold; exterior flagged unclipped."""
    hull_xy = np.array(
        [[0.0, 0.0], [0.28, 0.0], [0.28, 0.12], [0.0, 0.12]], dtype=np.float64
    )
    cop_xy = np.array([[0.14, 0.06], [0.43, 0.06], [np.nan, np.nan]], dtype=np.float64)

    res = evaluate_cop_bos_margin(cop_xy, hull_xy)
    assert res.bos_valid.tolist() == [True, False, False]
    assert res.bos_margin_m[0] == pytest.approx(0.06, abs=1e-12)
    assert res.bos_margin_m[1] == pytest.approx(-0.15, abs=1e-12)
    assert np.isnan(res.bos_margin_m[2])
    np.testing.assert_array_equal(res.cop_xy[1], np.array([0.43, 0.06]))


def test_tv04_cog_cop_moment_balance_and_elevated_origin_transport() -> None:
    """TV-04: Whole-body CoG-CoP Euler moment balance & origin-transport invariance at z_g != 0."""
    masses = np.array([45.0, 20.0, 12.6], dtype=np.float64)  # 77.6 kg golfer
    m_tot = float(np.sum(masses))
    coms = np.array(
        [[[0.12, 0.02, 1.04], [0.24, 0.08, 0.84], [0.04, -0.08, 0.45]]],
        dtype=np.float64,
    )
    cog = np.sum(masses[:, None] * coms[0], axis=0) / m_tot
    z_g = 0.035
    o1 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    o2 = np.array([0.30, -0.15, 0.01], dtype=np.float64)

    p_contact = np.array([[cog[0], cog[1], z_g]], dtype=np.float64)
    f_contact = np.array([[0.0, 0.0, m_tot * abs(GRAVITY_Z)]], dtype=np.float64)
    tau_contact = np.array([[0.0, 0.0, 1.8]], dtype=np.float64)

    w1 = reduce_contacts_to_origin_wrench(
        [p_contact], [f_contact], [tau_contact], origin_m=o1
    )
    w2 = reduce_contacts_to_origin_wrench(
        [p_contact], [f_contact], [tau_contact], origin_m=o2
    )
    cop1, tz1 = compute_cop_and_free_moment(w1, origin_m=o1, z_ground_m=z_g)
    cop2, tz2 = compute_cop_and_free_moment(w2, origin_m=o2, z_ground_m=z_g)

    np.testing.assert_allclose(cop1, cop2, atol=1e-12)
    np.testing.assert_allclose(cop1[0, :2], cog[:2], atol=1e-12)
    assert tz1[0] == pytest.approx(1.8, abs=1e-12) and tz2[0] == pytest.approx(
        1.8, abs=1e-12
    )

    balance = audit_cog_cop_moment_balance(
        masses_kg=masses,
        body_coms_m=coms,
        wrench_origin_w=w1,
        origin_m=o1,
        z_ground_m=z_g,
        cog_accel_mps2=np.zeros((1, 3), dtype=np.float64),
        ang_mom_rate_nm=np.array([[0.0, 0.0, 1.8]], dtype=np.float64),
    )
    assert float(np.max(np.abs(balance.moment_residual_nm))) <= 1e-11


def test_tv05_dbc_pre_coercion_rejects_bool_and_nonfinite() -> None:
    """TV-05: Fail-closed pre-coercion rejection of bool/np.bool_ and NaN/Inf."""
    # Raw Python list: np.array([[True, 0.0, ...]]) would already promote the bool to 1.0.
    with pytest.raises(GrfCopContractError):
        compute_cop_and_free_moment(
            [[True, 0.0, 750.0, 0.0, 0.0, 0.0]], origin_m=np.zeros(3), z_ground_m=0.0
        )
    with pytest.raises(GrfCopContractError):
        compute_cop_and_free_moment(
            np.array([[0.0, 0.0, 750.0, np.nan, 0.0, 0.0]]),
            origin_m=np.zeros(3),
            z_ground_m=0.0,
        )
    with pytest.raises(GrfCopContractError):
        evaluate_cop_bos_margin(
            np.array([[0.1, np.inf]], dtype=np.float64),
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        )


def _single_contact_wrench(
    p: np.ndarray, f: np.ndarray, tau: np.ndarray, origin: np.ndarray
) -> np.ndarray:
    return reduce_contacts_to_origin_wrench(
        [p[None, :]], [f[None, :]], [tau[None, :]], origin_m=origin
    )


def test_tv06_cop_height_preserving_sign_with_shear_at_elevated_origin() -> None:
    """TV-06: With shear F_x/F_y and O_z != z_g, CoP recovers the true contact point (sign check)."""
    z_g = 0.035
    p_true = np.array([0.21, -0.07, z_g], dtype=np.float64)
    f = np.array([120.0, -45.0, 700.0], dtype=np.float64)
    tau = np.array([0.0, 0.0, -2.2], dtype=np.float64)
    origin = np.array([0.40, 0.25, 0.90], dtype=np.float64)

    cop, tz = compute_cop_and_free_moment(
        _single_contact_wrench(p_true, f, tau, origin), origin_m=origin, z_ground_m=z_g
    )
    np.testing.assert_allclose(cop[0], p_true, atol=1e-12)
    assert tz[0] == pytest.approx(-2.2, abs=1e-12)


def test_tv07_moment_balance_detects_unbalanced_lever_arm_and_rejects_bad_shapes() -> (
    None
):
    """TV-07: CoP offset from CoG under vertical GRF yields residual (r_cop - r_G) x F; shapes enforced."""
    masses = np.array([50.0, 30.0], dtype=np.float64)
    m_tot = float(np.sum(masses))
    coms = np.array([[[0.0, 0.0, 1.0], [0.0, 0.0, 0.5]]], dtype=np.float64)
    cog_z = (50.0 * 1.0 + 30.0 * 0.5) / m_tot
    fz = m_tot * abs(GRAVITY_Z)
    origin = np.zeros(3, dtype=np.float64)
    p_cop = np.array([0.05, 0.0, 0.0], dtype=np.float64)  # 5 cm anterior of the CoG
    f = np.array([0.0, 0.0, fz], dtype=np.float64)
    wrench = _single_contact_wrench(p_cop, f, np.zeros(3), origin)

    kwargs = {
        "masses_kg": masses,
        "body_coms_m": coms,
        "wrench_origin_w": wrench,
        "origin_m": origin,
        "z_ground_m": 0.0,
        "cog_accel_mps2": np.zeros((1, 3), dtype=np.float64),
        "ang_mom_rate_nm": np.zeros((1, 3), dtype=np.float64),
    }
    res = audit_cog_cop_moment_balance(**kwargs)
    expected = np.cross(p_cop - np.array([0.0, 0.0, cog_z]), f)
    np.testing.assert_allclose(res.moment_residual_nm[0], expected, atol=1e-9)
    assert (
        res.moment_residual_nm[0, 1] < 0.0
    )  # anterior CoP pitches the body backwards (-y)
    np.testing.assert_allclose(res.force_residual_n, np.zeros((1, 3)), atol=1e-9)
    assert res.mass_total_kg == pytest.approx(m_tot)
    np.testing.assert_allclose(res.cop_xyz[0], p_cop, atol=1e-12)

    with pytest.raises(GrfCopContractError):
        audit_cog_cop_moment_balance(**{**kwargs, "cog_accel_mps2": np.zeros((2, 3))})
    with pytest.raises(GrfCopContractError):
        audit_cog_cop_moment_balance(
            **{**kwargs, "wrench_origin_w": np.vstack([wrench, wrench])}
        )
