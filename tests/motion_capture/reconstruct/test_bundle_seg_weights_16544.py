"""Exercise real IRLS stages and a fresh reference refit."""

import numpy as np
import pytest

from src.motion_capture.reconstruct import PinholeCamera, look_at
from src.motion_capture.reconstruct import bundle as b
from src.motion_capture.reconstruct.cameras import intrinsics_from_fov

pytestmark = pytest.mark.unit


def _problem(options: b.BundleOptions) -> b._Problem:
    k = intrinsics_from_fov(640, 480, 60.0)
    cams = [
        PinholeCamera(str(i), k, look_at(p, np.zeros(3)), p, (640, 480))
        for i, p in enumerate(
            np.array([[0.0, 0.0, 3.0], [-3.0, 0.0, 0.0], [2.0, 2.0, 3.0]])
        )
    ]
    joints = np.zeros((5, 2, 3))
    joints[:, 1, 1] = 0.4
    joints[2, 1, 1] = 1.2
    px = np.stack(
        [cam.project(joints.reshape(-1, 3))[0].reshape(5, 2, 2) for cam in cams]
    )
    px[0, 1, 1] += [85.0, -60.0]
    obs = b.Observations(("0", "1", "2"), px, np.ones(px.shape[:-1]))
    lengths = {"neck": 0.4}
    return b._Problem(cams, obs, joints, lengths, lengths, options, ["mid_hip", "neck"])


def test_refit_matches_fresh_baseline() -> None:
    opts = b.BundleOptions(max_iterations=3)
    problem = _problem(opts)
    fresh = _problem(opts)
    x, _, _ = b._robust_fit(problem, problem.obs, opts)
    np.testing.assert_array_equal(problem.weights, fresh.weights)
    np.testing.assert_array_equal(problem.seg_weights, fresh.seg_weights)
    actual, reject, n, _ = b._reject_and_refit(problem, problem.obs, opts, x)
    assert n and reject.any()
    fresh.weights[reject] = 0
    fresh.mask[reject] = False
    expected, _, _ = b._solve(fresh, x, opts)
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-7)


def test_real_numeric_failure_restores_weights() -> None:
    opts = b.BundleOptions(max_iterations=1, huber_delta=1.5e-306)
    problem = _problem(opts)
    problem.seg_weights *= 0.75
    base = problem.weights.copy()
    # The wide Huber stage updates both weights. The narrow stage
    # underflows when dividing its width by the outlier residual.
    with (
        np.errstate(under="raise"),
        pytest.raises(FloatingPointError, match="underflow"),
    ):
        b._robust_fit(problem, problem.obs, opts)
    np.testing.assert_array_equal(problem.weights, base)
    np.testing.assert_array_equal(problem.seg_weights, 0.75)


def test_missing_joint_never_reports_optimizer_seed() -> None:
    opts = b.BundleOptions(max_iterations=2, sigma_px=3.0)
    problem = _problem(opts)
    obs = problem.obs
    obs.pixels[:, :, 1] = np.nan
    obs.confidence[:, :, 1] = 0.0
    sigma = np.full_like(obs.confidence, 2.0)
    sigma[:, :, 1] = np.inf
    masked = b.Observations(obs.camera_ids, obs.pixels, obs.confidence, sigma_px=sigma)
    lengths = {"neck": 0.4}
    names = ["mid_hip", "neck"]
    start = b.initial_joints(problem.cams, masked, gate_px=opts.gate_px)
    weighted = b._Problem(problem.cams, masked, start, lengths, lengths, opts, names)
    np.testing.assert_allclose(weighted.weights[:, :, 0] / opts.sigma_px, 0.5)
    assert not weighted.weights[:, :, 1].any()
    result = b.bundle_adjust(
        problem.cams, masked, length_prior_m=lengths, options=opts, joint_names=names
    )
    assert np.isnan(result.joints_3d_m[:, 1]).all()
    assert np.isnan(result.residuals_px[:, :, 1]).all()
    assert np.isfinite(result.joints_3d_m[:, 0]).all()
