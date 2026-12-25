"""Unit tests for ISP WP-2 MacKenzie force decomposition and plane motion (#16017)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math

import numpy as np
import pytest

from src.shared.python.biomechanics.isp_force_metrics import (
    IspForceDecomposition,
    IspPlaneMotionMetrics,
    compute_isp_plane_motion,
    decompose_mackenzie_force,
)
from src.shared.python.biomechanics.shallowing.passive_squaring import (
    ShallowingMetrics,
    classify_swing_plane,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _rotated_triad() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a non-axis-aligned right-handed orthonormal triad (s, t, n)."""
    s = np.array([1.0, 2.0, -1.0]) / math.sqrt(6.0)
    raw_t = np.array([0.5, -1.0, 2.0])
    raw_t -= float(np.dot(raw_t, s)) * s
    t = raw_t / np.linalg.norm(raw_t)
    return s, t, np.cross(s, t)


def _sph(inc_deg: float, dir_deg: float) -> np.ndarray:
    """Return unit normal from inclination and azimuth in degrees."""
    inc, az = math.radians(inc_deg), math.radians(dir_deg)
    sin_i = math.sin(inc)
    return np.array([sin_i * math.cos(az), sin_i * math.sin(az), math.cos(inc)])


def _bad_force(r: IspForceDecomposition) -> None:
    """Assert that a force decomposition result is invalid with NaNs."""
    vals = (
        r.f_shaft_n,
        r.f_tangent_n,
        r.f_normal_n,
        r.force_magnitude_n,
        r.force_elevation_deg,
    )
    assert not r.valid and all(math.isnan(v) for v in vals)


def _bad_motion(r: IspPlaneMotionMetrics) -> None:
    """Assert that a plane-motion sample is invalid with NaN rates."""
    rates = (
        r.plane_rotation_speed_rad_s,
        r.inclination_rate_deg_s,
        r.direction_rate_deg_s,
    )
    assert not r.valid and all(math.isnan(c) for c in r.omega_plane_rad_s + rates)


def test_decompose_mackenzie_force_projection_elevation_and_frozen() -> None:
    """Decompose world forces onto rotated triad, verify elevation and frozenness."""
    s, t, n = _rotated_triad()
    dec = decompose_mackenzie_force
    res = dec(12.0 * s - 5.0 * t + 13.0 * n, s, t, n)
    assert isinstance(res, IspForceDecomposition) and res.valid
    comps = (res.f_shaft_n, res.f_tangent_n, res.f_normal_n)
    assert comps == pytest.approx((12.0, -5.0, 13.0))
    mag = math.hypot(math.hypot(12.0, -5.0), 13.0)
    elev = math.degrees(math.atan2(13.0, math.hypot(12.0, -5.0)))
    assert (res.force_magnitude_n, res.force_elevation_deg) == pytest.approx(
        (mag, elev)
    )
    assert sum(c * c for c in comps) == pytest.approx(mag * mag)
    with pytest.raises(FrozenInstanceError):
        res.f_shaft_n = 0.0  # type: ignore[misc]

    z = dec([0.0, 0.0, 0.0], s, t, n)
    assert z.valid and z.force_magnitude_n == 0.0 and z.force_elevation_deg == 0.0
    assert dec(7.5 * n, s, t, n).force_elevation_deg == pytest.approx(90.0)
    assert dec(-7.5 * n, s, t, n).force_elevation_deg == pytest.approx(-90.0)
    assert dec(3.0 * s + 4.0 * t, s, t, n).force_elevation_deg == pytest.approx(0.0)


def test_decompose_mackenzie_force_validation_and_invalid_frames() -> None:
    """Fail closed on bad basis when valid=True; return NaNs when invalid/non-finite."""
    s, t, n = _rotated_triad()
    dec = decompose_mackenzie_force
    bad_cases = (
        ([1.0, 0.0, 0.0], 1.5 * s, t),
        ([1.0, 0.0, 0.0], s, s + 0.1 * t),
        ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], t),
        ([1.0, 0.0, 0.0], [math.nan, 0.0, 0.0], t),
        ([1.0, 2.0], s, t),
    )
    for f, bs, bt in bad_cases:
        with pytest.raises(ValueError):
            dec(f, bs, bt, n)
    ps = (s + 5e-4 * t) / np.linalg.norm(s + 5e-4 * t)
    with pytest.raises(ValueError):
        dec([1.0, 0.0, 0.0], ps, t, n, ortho_tol=1e-4)
    assert dec([1.0, 0.0, 0.0], ps, t, n, ortho_tol=1e-2).valid

    _bad_force(dec([10.0, 0.0, 0.0], [math.nan, 0.0, 0.0], t, n, valid=False))
    _bad_force(dec([1.0, math.nan, 0.0], s, t, n))
    _bad_force(dec([1.0, math.inf, 0.0], s, t, n))


def test_compute_isp_plane_motion_validation_and_rates() -> None:
    """Verify input validation, constant plane, inclination sweep, and pi wrap."""
    mot = compute_isp_plane_motion
    assert mot([], np.empty((0, 3)), []) == ()
    z_n, bad_n = [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    for ts, ns, mk, gap in (
        ([0.0, 0.01], [[0.0, 0.0, 1.0]], [True, True], 0.05),
        ([0.0, 0.0], z_n, [True, True], 0.05),
        ([0.0, 0.01], z_n, [True, True], 0.0),
        ([0.0, 0.01], bad_n, [True, True], 0.05),
    ):
        with pytest.raises(ValueError):
            mot(ts, ns, mk, max_gap_s=gap)

    times = np.array([0.00, 0.01, 0.02, 0.03, 0.04])
    cres = mot(times, np.tile(_sph(40.0, 20.0), (5, 1)), [True] * 5)
    assert all(
        r.valid
        and not r.gap_broken
        and r.plane_rotation_speed_rad_s == pytest.approx(0.0)
        for r in cres
    )

    tilt_n = np.array([_sph(20.0 + 30.0 * float(t), 25.0) for t in times])
    tres = mot(times, tilt_n, [True] * 5)
    for i, r in enumerate(tres):
        assert (
            r.valid
            and not r.gap_broken
            and r.inclination_rate_deg_s == pytest.approx(30.0)
        )
        assert r.direction_rate_deg_s == pytest.approx(0.0, abs=1e-9)
        assert r.plane_rotation_speed_rad_s == pytest.approx(
            math.radians(30.0), rel=1e-3
        )
        tol = 1e-12 if 0 < i < 4 else 1e-4
        assert math.hypot(*r.omega_plane_rad_s) == pytest.approx(
            r.plane_rotation_speed_rad_s, abs=tol
        )
        assert float(np.dot(tilt_n[i], r.omega_plane_rad_s)) == pytest.approx(
            0.0, abs=1e-12
        )
    with pytest.raises(FrozenInstanceError):
        tres[0].valid = False  # type: ignore[misc]

    wrap_n = np.array([_sph(45.0, 176.0 + 200.0 * float(t)) for t in times])
    exp_spd = math.sin(math.radians(45.0)) * math.radians(200.0)
    for r in mot(times, wrap_n, [True] * 5):
        assert r.valid and not r.gap_broken
        assert r.direction_rate_deg_s == pytest.approx(200.0)
        assert r.plane_rotation_speed_rad_s == pytest.approx(exp_spd, rel=1e-3)


def test_compute_isp_plane_motion_gaps_isolated_and_nonuniform() -> None:
    """Verify gap isolation across invalid frames, dt > max_gap_s, and non-uniform dt."""
    mot = compute_isp_plane_motion
    times = np.array([0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    nan_v = [math.nan, math.nan, math.nan]
    tail = [_sph(50.0 + 40.0 * t, 30.0) for t in (0.04, 0.05, 0.06)]
    normals = np.array([_sph(30.0, 0.0)] * 3 + [nan_v] + tail)
    res = mot(times, normals, [True, True, True, False, True, True, True])
    broken = [r.gap_broken for r in res]
    assert broken == [False, False, True, False, True, False, False]
    assert res[2].plane_rotation_speed_rad_s == pytest.approx(0.0, abs=1e-12)
    _bad_motion(res[3])
    assert res[4].inclination_rate_deg_s == pytest.approx(40.0, abs=1e-9)

    gap_n = np.vstack(
        [np.tile(_sph(25.0, 0.0), (3, 1)), np.tile(_sph(60.0, 50.0), (3, 1))]
    )
    gap_res = mot(
        [0.00, 0.01, 0.02, 0.20, 0.21, 0.22], gap_n, [True] * 6, max_gap_s=0.05
    )
    assert [r.gap_broken for r in gap_res] == [False, False, True, True, False, False]
    assert all(
        r.valid and r.plane_rotation_speed_rad_s == pytest.approx(0.0) for r in gap_res
    )

    iso_n = [_sph(30.0, 0.0), nan_v, _sph(31.0, 0.0), _sph(32.0, 0.0), _sph(45.0, 20.0)]
    iso_t = [0.00, 0.01, 0.02, 0.03, 0.15]
    iso = mot(iso_t, iso_n, [True, False, True, True, True], max_gap_s=0.05)
    _bad_motion(iso[0])
    _bad_motion(iso[4])
    assert iso[0].gap_broken and iso[4].gap_broken
    single = mot([0.0], [[0.0, 0.0, 1.0]], [True])
    _bad_motion(single[0])
    assert not single[0].gap_broken

    nu_t = np.array([0.00, 0.01, 0.035])
    nu_res = mot(nu_t, [_sph(30.0 + 20.0 * float(t), 10.0) for t in nu_t], [True] * 3)
    assert all(r.valid and not r.gap_broken for r in nu_res)
    assert nu_res[1].inclination_rate_deg_s == pytest.approx(20.0, abs=1e-9)


def test_classify_swing_plane_preserves_labels_and_guards_invalid_inputs() -> None:
    """Preserve steep/shallow/on_plane classification while rejecting NaN/inf/invalid."""
    assert classify_swing_plane(ShallowingMetrics(0.05, 10.0, 0.15, 0.02)) == "steep"
    assert (
        classify_swing_plane(ShallowingMetrics(-0.05, -10.0, 0.02, 0.15)) == "shallow"
    )
    assert classify_swing_plane(ShallowingMetrics(0.005, 1.0, 0.05, 0.04)) == "on_plane"
    for bad in (
        ShallowingMetrics(math.nan, 1.0, 0.1, 0.02),
        ShallowingMetrics(0.05, math.inf, 0.1, 0.02),
        ShallowingMetrics(0.05, 1.0, math.nan, 0.02),
        ShallowingMetrics(0.05, 1.0, 0.1, -math.inf),
        ShallowingMetrics(0.05, 1.0, 0.1, 0.02, valid=False),
    ):
        with pytest.raises(ValueError):
            classify_swing_plane(bad)


@pytest.mark.parametrize("flipped", [(2,), (2, 3, 4), (0,), (1, 3)])
def test_plane_motion_ignores_normal_sign_flips_17410(flipped: tuple[int, ...]) -> None:
    """``n`` and ``-n`` are the same plane, so flips must not change any rate."""
    times = np.arange(5) * 0.01
    normals = np.array([_sph(40.0 + 30.0 * t, 20.0 + 50.0 * t) for t in times])
    flipped_normals = normals.copy()
    flipped_normals[list(flipped)] *= -1.0
    expected = compute_isp_plane_motion(times, normals, [True] * 5)
    actual = compute_isp_plane_motion(times, flipped_normals, [True] * 5)
    for exp, act in zip(expected, actual, strict=True):
        assert act.valid
        assert act.direction_rate_deg_s == pytest.approx(50.0)
        assert act.inclination_rate_deg_s == pytest.approx(30.0)
        assert act.plane_rotation_speed_rad_s == pytest.approx(
            exp.plane_rotation_speed_rad_s
        )
        assert act.omega_plane_rad_s == pytest.approx(exp.omega_plane_rad_s)


@pytest.mark.parametrize(
    "tilts_deg",
    [(-1.5, -0.5, 0.5, 1.5), (-1.0, 0.0, 1.0), (0.0, 1.0, 2.0), (0.0, 0.0)],
)
def test_plane_motion_pole_crossing_has_no_azimuth_spike_17410(
    tilts_deg: tuple[float, ...],
) -> None:
    """Tilting through vertical at a fixed heading does not turn the plane."""
    times = np.arange(len(tilts_deg)) * 0.01
    normals = [_sph(tilt, 35.0) for tilt in tilts_deg]
    for res in compute_isp_plane_motion(times, normals, [True] * len(tilts_deg)):
        assert res.valid
        assert res.direction_rate_deg_s == pytest.approx(0.0, abs=1e-6)
