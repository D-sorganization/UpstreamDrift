"""Robust, covariance-weighted SE(3) residual at the observed club frame (#15787).

Decision 2 of epic #15787 makes the fit objective "a robust,
covariance-weighted SE(3) residual at the observed club frame", with grip
and clubhead errors reported separately in translation and rotation, and
tolerances informed by held-out calibration. This module supplies that
residual as a pure function; the solver that minimises it is separate.

Per frame ``k`` with observed pose ``(R_o, p_o)`` and model pose
``(R_m, p_m)`` (club-to-world):

* translation error in the observed club frame ``e_t = R_o^T (p_m - p_o)``;
* rotation error ``e_r = log(R_o^T R_m)`` (rotation vector, radians);
* twist error ``e = [e_t, e_r]`` and Mahalanobis distance
  ``m = sqrt(e^T C^-1 e)`` for a 6x6 covariance ``C`` (shared or per frame,
  same ``[translation, rotation]`` order, metres and radians);
* Huber cost ``rho(m) = m^2/2`` for ``m <= delta`` else
  ``delta (m - delta/2)``, and the IRLS weight ``min(1, delta/m)``.

:func:`covariance_from_held_out` turns held-out calibration twist residuals
into the covariance, so the weighting comes from data, not hand-set tolerances.

Preconditions are explicit raises in the function bodies, so they also hold
under ``python -O``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

F64 = NDArray[np.float64]

_TWIST_DIM = 6
_VEC_DIM = 3


def _positive_real(raw: object, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(raw).__name__}")
    value = float(raw)
    if not math.isfinite(value) or value < 0.0 or (value == 0.0 and not allow_zero):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return value


@dataclass(frozen=True)
class ClubFrameResidualSettings:
    """Thresholds for the club-frame residual.

    Attributes:
        huber_delta: Huber transition, in whitened (sigma) units.
        rotation_tol: Max deviation of ``R^T R`` from identity and of
            ``det R`` from 1 accepted for an input rotation.
        symmetry_rtol: Relative tolerance for covariance symmetry.
        min_held_out_samples: Minimum held-out residual rows for a
            covariance estimate; must exceed the twist dimension (6).
    """

    huber_delta: float = 1.0
    rotation_tol: float = 1e-6
    symmetry_rtol: float = 1e-9
    min_held_out_samples: int = 12

    def __post_init__(self) -> None:
        _positive_real(self.huber_delta, "huber_delta")
        _positive_real(self.rotation_tol, "rotation_tol")
        _positive_real(self.symmetry_rtol, "symmetry_rtol", allow_zero=True)
        n = self.min_held_out_samples
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("min_held_out_samples must be an int")
        if n <= _TWIST_DIM:
            raise ValueError(f"min_held_out_samples must be > {_TWIST_DIM}, got {n}")


@dataclass(frozen=True)
class ClubFrameResidual:
    """Per-frame residual terms and the robust total.

    ``translation_error_m`` and ``rotation_error_rad`` are reported
    separately so grip and clubhead gates can apply their own tolerances.
    """

    twist_error: F64
    translation_error_m: F64
    rotation_error_rad: F64
    mahalanobis: F64
    weights: F64
    robust_cost: float
    cholesky: F64 | None = None


def _array(raw: object, name: str, shape: tuple[int, ...]) -> F64:
    if not isinstance(raw, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(raw).__name__}")
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be numeric, got dtype {raw.dtype}")
    if raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {raw.shape}")
    values = raw.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _rotations(raw: object, name: str, n: int, tol: float) -> F64:
    rot = _array(raw, name, (n, _VEC_DIM, _VEC_DIM))
    gram = np.einsum("kji,kjl->kil", rot, rot) - np.eye(_VEC_DIM)
    if np.max(np.abs(gram)) > tol or np.max(np.abs(np.linalg.det(rot) - 1.0)) > tol:
        raise ValueError(f"{name} must hold proper rotations (orthonormal, det=+1)")
    return rot


def _cholesky(cov: F64, settings: ClubFrameResidualSettings) -> F64:
    sym = np.swapaxes(cov, -1, -2)
    scale = np.max(np.abs(cov), axis=(-2, -1), keepdims=True)
    if np.any(np.abs(cov - sym) > settings.symmetry_rtol * scale):
        raise ValueError("covariance must be symmetric")
    try:
        factor = np.asarray(np.linalg.cholesky(cov), dtype=np.float64)
    except np.linalg.LinAlgError as error:
        raise ValueError("covariance must be positive definite") from error
    if np.any(np.linalg.cond(cov) > 1e12):
        raise ValueError("covariance condition number exceeds 1e12")
    return factor


def _covariance(raw: object, n: int, settings: ClubFrameResidualSettings) -> F64:
    if not isinstance(raw, np.ndarray):
        raise TypeError(f"covariance must be a numpy array, got {type(raw).__name__}")
    shared = (_TWIST_DIM, _TWIST_DIM)
    shape = shared if raw.shape == shared else (n, *shared)
    return _cholesky(_array(raw, "covariance", shape), settings)


def _whitened_norm(chol: F64, error: F64) -> F64:
    lower = np.broadcast_to(chol, (error.shape[0], _TWIST_DIM, _TWIST_DIM))
    white = np.linalg.solve(lower, error[:, :, None])[:, :, 0]
    return np.hypot.reduce(white, axis=1)


def club_frame_residual(
    observed_rot: object,
    observed_pos: object,
    model_rot: object,
    model_pos: object,
    covariance: object,
    settings: ClubFrameResidualSettings | None = None,
) -> ClubFrameResidual:
    """Robust covariance-weighted SE(3) residual of model vs observed club frame.

    Args:
        observed_rot: ``(N, 3, 3)`` observed club-to-world rotations.
        observed_pos: ``(N, 3)`` observed club-frame origins, metres.
        model_rot: ``(N, 3, 3)`` model club-to-world rotations.
        model_pos: ``(N, 3)`` model club-frame origins, metres.
        covariance: ``(6, 6)`` shared or ``(N, 6, 6)`` per-frame covariance of
            ``[e_t, e_r]`` (m^2, rad^2), symmetric positive definite.
        settings: Thresholds; defaults to :class:`ClubFrameResidualSettings`.

    Returns:
        :class:`ClubFrameResidual`.

    Raises:
        TypeError: On non-array or non-numeric inputs or wrong settings type.
        ValueError: On wrong shapes, non-finite values, improper rotations, or
            a non-symmetric / non-positive-definite covariance.
            Also raised for covariance condition numbers above 1e12.

    Postconditions:
        ``mahalanobis >= 0``, ``0 <= weights <= 1`` and ``robust_cost >= 0``.
    """
    cfg = ClubFrameResidualSettings() if settings is None else settings
    if not isinstance(cfg, ClubFrameResidualSettings):
        raise TypeError(f"settings must be ClubFrameResidualSettings, got {cfg!r}")
    if not isinstance(observed_pos, np.ndarray) or observed_pos.ndim != 2:
        raise TypeError("observed_pos must be an (N, 3) numpy array")
    n = int(observed_pos.shape[0])
    obs_p = _array(observed_pos, "observed_pos", (n, _VEC_DIM))
    mod_p = _array(model_pos, "model_pos", (n, _VEC_DIM))
    obs_r = _rotations(observed_rot, "observed_rot", n, cfg.rotation_tol)
    mod_r = _rotations(model_rot, "model_rot", n, cfg.rotation_tol)
    chol = _covariance(covariance, n, cfg)

    e_t = np.einsum("kji,kj->ki", obs_r, mod_p - obs_p)
    rel = np.einsum("kji,kjl->kil", obs_r, mod_r)
    # Quaternion-based principal log preserves the signed axis just below pi.
    e_r = Rotation.from_matrix(rel).as_rotvec()
    twist = np.hstack([e_t, e_r])
    dist = _whitened_norm(chol, twist)

    delta = cfg.huber_delta
    inlier = dist <= delta
    clipped = np.minimum(dist, delta)
    cost = clipped * (dist - 0.5 * clipped)
    weights = np.where(inlier, 1.0, delta / np.where(inlier, 1.0, dist))
    return ClubFrameResidual(
        twist_error=twist,
        translation_error_m=np.linalg.norm(e_t, axis=1),
        rotation_error_rad=np.linalg.norm(e_r, axis=1),
        mahalanobis=dist,
        weights=weights,
        robust_cost=float(np.sum(cost)),
        cholesky=chol,
    )


def covariance_from_held_out(
    held_out_twist: object, settings: ClubFrameResidualSettings | None = None
) -> F64:
    """Sample covariance of held-out calibration twist residuals.

    Args:
        held_out_twist: ``(K, 6)`` held-out ``[e_t, e_r]`` residuals.
        settings: Supplies ``min_held_out_samples``.

    Returns:
        ``(6, 6)`` unbiased sample covariance, checked positive definite.

    Raises:
        TypeError: On a non-array input or wrong settings type.
        ValueError: On too few held-out rows, non-finite values, or a
            degenerate (not positive definite) covariance.
            Also raised for covariance condition numbers above 1e12.
    """
    cfg = ClubFrameResidualSettings() if settings is None else settings
    if not isinstance(cfg, ClubFrameResidualSettings):
        raise TypeError(f"settings must be ClubFrameResidualSettings, got {cfg!r}")
    if not isinstance(held_out_twist, np.ndarray) or held_out_twist.ndim != 2:
        raise TypeError("held-out twist residuals must be a (K, 6) numpy array")
    k = int(held_out_twist.shape[0])
    if k < cfg.min_held_out_samples:
        raise ValueError(
            f"held-out residuals need >= {cfg.min_held_out_samples} rows, got {k}"
        )
    rows = _array(held_out_twist, "held_out_twist", (k, _TWIST_DIM))
    cov = np.asarray(np.cov(rows, rowvar=False), dtype=np.float64)
    _cholesky(cov, cfg)
    return cov
