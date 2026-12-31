"""Robust, covariance-weighted SE(3) club-frame residual (#15787 decision 2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.motion_matching.club_only.club_frame_residual import (
    ClubFrameResidualSettings,
    club_frame_residual,
    covariance_from_held_out,
)

pytestmark = pytest.mark.unit

N = 4


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _identity_poses() -> tuple[np.ndarray, np.ndarray]:
    return np.tile(np.eye(3), (N, 1, 1)), np.zeros((N, 3))


def _diag_cov(sigma_t: float, sigma_r: float) -> np.ndarray:
    return np.diag([sigma_t**2] * 3 + [sigma_r**2] * 3)


def test_identical_poses_give_zero_residual() -> None:
    r, p = _identity_poses()
    res = club_frame_residual(r, p, r, p, _diag_cov(0.01, 0.05))
    assert np.all(res.mahalanobis == 0.0)
    assert res.robust_cost == 0.0
    assert np.all(res.weights == 1.0)


def test_translation_error_is_expressed_in_observed_club_frame() -> None:
    obs_r = np.tile(_rot_z(math.pi / 2), (N, 1, 1))
    obs_p = np.zeros((N, 3))
    model_p = np.tile([0.0, 0.02, 0.0], (N, 1))  # world +y == club +x
    res = club_frame_residual(obs_r, obs_p, obs_r, model_p, _diag_cov(0.01, 0.05))
    np.testing.assert_allclose(
        res.twist_error[:, :3], [[0.02, 0.0, 0.0]] * N, atol=1e-15
    )
    np.testing.assert_allclose(res.translation_error_m, 0.02)
    np.testing.assert_allclose(res.rotation_error_rad, 0.0, atol=1e-15)
    np.testing.assert_allclose(res.mahalanobis, 2.0)


def test_rotation_error_is_relative_rotation_vector() -> None:
    r, p = _identity_poses()
    model_r = np.tile(_rot_z(0.1), (N, 1, 1))
    res = club_frame_residual(r, p, model_r, p, _diag_cov(0.01, 0.05))
    np.testing.assert_allclose(
        res.twist_error[:, 3:], [[0.0, 0.0, 0.1]] * N, atol=1e-14
    )
    np.testing.assert_allclose(res.rotation_error_rad, 0.1, atol=1e-14)
    np.testing.assert_allclose(res.mahalanobis, 2.0, atol=1e-12)


def test_covariance_correlation_changes_the_metric() -> None:
    r, p = _identity_poses()
    model_p = np.tile([0.01, 0.01, 0.0], (N, 1))
    cov = _diag_cov(0.01, 0.05)
    cov[0, 1] = cov[1, 0] = 0.9 * 0.01**2
    res = club_frame_residual(r, p, r, model_p, cov)
    # e^T C^-1 e for e = s(1,1) with unit-variance rho=0.9 block: 2/(1+rho).
    np.testing.assert_allclose(res.mahalanobis, math.sqrt(2.0 / 1.9))


def test_per_frame_covariance_is_accepted() -> None:
    r, p = _identity_poses()
    model_p = np.tile([0.02, 0.0, 0.0], (N, 1))
    covs = np.stack([_diag_cov(0.01 * (k + 1), 0.05) for k in range(N)])
    res = club_frame_residual(r, p, r, model_p, covs)
    np.testing.assert_allclose(res.mahalanobis, [2.0 / (k + 1) for k in range(N)])


def test_huber_down_weights_outliers_only() -> None:
    r, p = _identity_poses()
    model_p = np.zeros((N, 3))
    model_p[-1] = [0.05, 0.0, 0.0]  # 5 sigma outlier
    settings = ClubFrameResidualSettings(huber_delta=1.0)
    res = club_frame_residual(r, p, r, model_p, _diag_cov(0.01, 0.05), settings)
    np.testing.assert_allclose(res.weights, [1.0, 1.0, 1.0, 0.2])
    # Huber: delta * (m - delta / 2) = 4.5, versus 12.5 for least squares.
    assert res.robust_cost == pytest.approx(4.5)


def test_quadratic_region_matches_half_squared_mahalanobis() -> None:
    r, p = _identity_poses()
    model_p = np.tile([0.005, 0.0, 0.0], (N, 1))
    res = club_frame_residual(r, p, r, model_p, _diag_cov(0.01, 0.05))
    assert res.robust_cost == pytest.approx(N * 0.5 * 0.5**2)


def test_held_out_covariance_matches_sample_covariance() -> None:
    rng = np.random.default_rng(15787)
    held = rng.normal(size=(40, 6)) * [0.01, 0.01, 0.02, 0.05, 0.05, 0.1]
    cov = covariance_from_held_out(held, ClubFrameResidualSettings())
    np.testing.assert_allclose(cov, np.cov(held, rowvar=False))


def test_held_out_needs_enough_samples() -> None:
    held = np.ones((3, 6))
    with pytest.raises(ValueError, match="held-out"):
        covariance_from_held_out(held, ClubFrameResidualSettings())


def test_held_out_degenerate_covariance_is_rejected() -> None:
    held = np.zeros((40, 6))
    held[:, 0] = np.arange(40.0)
    with pytest.raises(ValueError, match="positive definite"):
        covariance_from_held_out(held, ClubFrameResidualSettings())


def _bad_rot() -> np.ndarray:
    rot = np.tile(np.eye(3), (N, 1, 1))
    rot[0] = np.diag([1.0, 1.0, -1.0])  # reflection
    return rot


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"observed_rot": np.ones((N, 3))}, "observed_rot"),
        ({"model_rot": _bad_rot()}, "model_rot"),
        ({"observed_pos": np.full((N, 3), np.nan)}, "observed_pos"),
        ({"model_pos": np.zeros((N + 1, 3))}, "model_pos"),
        ({"covariance": -np.eye(6)}, "positive definite"),
        ({"covariance": np.eye(5)}, "covariance"),
        ({"covariance": np.triu(np.ones((6, 6))) + np.eye(6)}, "symmetric"),
        ({"covariance": "eye"}, "covariance"),
    ],
)
def test_preconditions_raise(kwargs: dict[str, object], match: str) -> None:
    r, p = _identity_poses()
    args: dict[str, object] = {
        "observed_rot": r,
        "observed_pos": p,
        "model_rot": r,
        "model_pos": p,
        "covariance": np.eye(6),
    }
    args.update(kwargs)
    with pytest.raises((ValueError, TypeError), match=match):
        club_frame_residual(**args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("huber_delta", 0.0),
        ("huber_delta", float("nan")),
        ("huber_delta", True),
        ("rotation_tol", -1.0),
        ("min_held_out_samples", 6),
        ("min_held_out_samples", 2.5),
    ],
)
def test_settings_reject_bad_values(field: str, value: object) -> None:
    with pytest.raises((ValueError, TypeError), match=field):
        ClubFrameResidualSettings(**{field: value})  # type: ignore[arg-type]


def test_settings_type_checked() -> None:
    r, p = _identity_poses()
    with pytest.raises(TypeError, match="settings"):
        club_frame_residual(r, p, r, p, np.eye(6), object())  # type: ignore[arg-type]


@pytest.mark.parametrize("angle", [-1e-12, 0, -math.pi + 3e-7, math.pi])
def test_principal_log_preserves_signed_axis(angle: float) -> None:
    r, p = _identity_poses()
    model = np.tile(_rot_z(angle), (N, 1, 1))
    result = club_frame_residual(r, p, model, p, np.eye(6))
    np.testing.assert_allclose(result.twist_error[:, 5], angle, atol=1e-14, rtol=0)


def test_large_variance_elsewhere_cannot_hide_asymmetry() -> None:
    r, p = _identity_poses()
    cov = np.stack([np.eye(6)] * N)
    cov[0] *= 1e10
    cov[1, 1, 2] = 0.2
    with pytest.raises(ValueError, match="symmetric"):
        club_frame_residual(r, p, r, p, cov)
