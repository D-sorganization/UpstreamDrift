"""Offline WP2 recovery and refusal contracts."""

import numpy as np
import pytest

from src.shared.python.motion_pipeline.scaling import map_hjc_calibration as m

pytestmark = pytest.mark.unit
HASH = "a" * 64
fixture = m.generate_synthetic_hjc_fixture


def test_recovery() -> None:
    fx = fixture(17967, 160, 50, 0.0015, manifest_hash=HASH)
    points = fx.femur_points_pelvis
    r = m.estimate_map_hjc(points, fx.prior, m.MapHjcConfig(sigma_obs_m=0.003))
    e = r.mu_post - fx.ground_truth_hjc_m
    assert r.observability_status == "calibrated"
    assert np.linalg.norm(e) < 0.005
    assert 0 <= e @ np.linalg.solve(r.sigma_post, e) <= 16.27
    assert r.sigma_post.trace() < fx.prior.sigma_prior.trace()
    side = {"points": points, "prior": fx.prior}
    lengths = fx.ground_truth_segment_lengths_m
    payload = {
        "subject_id": "A",
        "manifest_hash": HASH,
        "segment_lengths_m": lengths,
        "marker_offsets_m": {"LASI": [0, 0.11, 0]},
        "hjc_left": side,
        "hjc_right": side,
    }
    tpl = {"femur_l": 0.42, "femur_r": 0.42, "pelvis_w": 0.24}
    cal = m.calibrate_subject(payload, HASH, tpl)
    assert (
        cal.manifest_hash == HASH and not cal.marker_offsets_m["LASI"].flags.writeable
    )
    assert cal.segment_scales == {k: lengths[k] / v for k, v in tpl.items()}
    with pytest.raises(m.MapHjcCalibrationError):
        m.calibrate_subject(payload, "b" * 64, tpl)
    for value in (0, -1, np.inf, 10**400):
        with pytest.raises(m.InvalidSegmentLengthError):
            m.calibrate_subject(payload, HASH, dict(tpl, femur_l=value))


def test_repeatability_and_outliers() -> None:
    def run() -> m.MapHjcResult:
        fx = fixture(777, 180, 55, 0.001, 0.15, 0.12)
        cfg = m.MapHjcConfig(huber_delta_m=0.008)
        r = m.estimate_map_hjc(fx.femur_points_pelvis, fx.prior, cfg)
        assert r.inlier_fraction < 0.95 and r.observability_status == "calibrated"
        assert np.linalg.norm(r.mu_post - fx.ground_truth_hjc_m) < 0.006
        return r

    a, b = run(), run()
    np.testing.assert_array_equal(a.mu_post, b.mu_post)
    np.testing.assert_array_equal(a.sigma_post, b.sigma_post)


def test_fallback_and_refusals() -> None:
    fx = fixture(99, 80, 6, 0.001)
    p = fx.prior
    r = m.estimate_map_hjc(fx.femur_points_pelvis, p)
    assert r.observability_status == "prior_fallback_low_rom" and r.iterations == 0
    np.testing.assert_array_equal(r.mu_post, p.mu_prior)
    np.testing.assert_allclose(r.sigma_post, 1.05 * p.sigma_prior)

    displaced = fx.femur_points_pelvis.copy()
    displaced[40] += [0.2, 0.0, 0.0]
    r_outlier = m.estimate_map_hjc(displaced, p)
    assert r_outlier.observability_status == "prior_fallback_low_rom"
    assert r_outlier.iterations == 0
    np.testing.assert_array_equal(r_outlier.mu_post, p.mu_prior)
    np.testing.assert_allclose(r_outlier.sigma_post, 1.05 * p.sigma_prior)

    fx_outliers = fixture(99, 80, 6, 0.001, outlier_fraction=0.05, outlier_scale_m=0.2)
    r_frac = m.estimate_map_hjc(fx_outliers.femur_points_pelvis, fx_outliers.prior)
    assert r_frac.observability_status == "prior_fallback_low_rom"
    assert r_frac.iterations == 0

    # Unequal one-sided hold-move-hold (~12 deg true span) with and without displacement.
    rng = np.random.default_rng(123)
    center = p.mu_prior - np.array([0.009, -0.006, 0.002])
    radius = 0.44
    n_hold = 60
    angles_hmh = np.concatenate(
        [
            np.zeros(33),
            np.linspace(0.0, np.radians(12.0), 9),
            np.full(18, np.radians(12.0)),
        ]
    )
    hmh = center + radius * np.column_stack(
        (np.sin(angles_hmh), np.zeros(n_hold), -np.cos(angles_hmh))
    )
    hmh += rng.normal(0.0, 0.001, hmh.shape)
    r_hmh = m.estimate_map_hjc(hmh, p)
    assert r_hmh.observability_status == "prior_fallback_low_rom"
    assert r_hmh.iterations == 0
    hmh_outlier = hmh.copy()
    hmh_outlier[30] += [0.2, 0.0, 0.0]
    r_hmh_outlier = m.estimate_map_hjc(hmh_outlier, p)
    assert r_hmh_outlier.observability_status == "prior_fallback_low_rom"
    assert r_hmh_outlier.iterations == 0

    # Post-fit < min_frames inliers and post-fit low-ROM inliers must both fall back.
    fx_30_high = fixture(99, 30, 45, 0.001)
    one_bad = fx_30_high.femur_points_pelvis.copy()
    one_bad[5] += [0.0, 0.0, -0.2]
    r_few_inliers = m.estimate_map_hjc(one_bad, fx_30_high.prior)
    assert r_few_inliers.observability_status == "prior_fallback_low_rom"
    assert r_few_inliers.iterations == 0

    fx_30pct = fixture(3, 120, 6, 0.001, 0.3)
    r_postfit_low = m.estimate_map_hjc(fx_30pct.femur_points_pelvis, fx_30pct.prior)
    assert r_postfit_low.observability_status == "prior_fallback_low_rom"
    assert r_postfit_low.iterations == 0
    with pytest.raises(m.InsufficientFramesError):
        m.estimate_map_hjc(fx.femur_points_pelvis[:10], p)
    for cov in (np.zeros((3, 3)), -np.eye(3), np.triu(np.ones((3, 3)))):
        with pytest.raises(m.NonPsdCovarianceError):
            m.HjcPrior(p.mu_prior, cov)
    for bad in (True, np.nan, np.inf):
        with pytest.raises(m.MapHjcCalibrationError):
            m.estimate_map_hjc(np.full((40, 3), bad), p)
    with pytest.raises(m.MapHjcCalibrationError):
        fixture(True)
    with pytest.raises(m.MapHjcCalibrationError):
        m.MapHjcConfig(min_frames=True)
    cycle: dict[str, object] = {}
    cycle["self"] = cycle
    with pytest.raises(m.CyclicSubjectPayloadError):
        m.calibrate_subject(cycle, HASH, {})
