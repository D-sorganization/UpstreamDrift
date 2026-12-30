"""Manifest-bound pelvis-frame sphere calibration (WP2, #17967)."""

import re
import sys
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


class MapHjcCalibrationError(ValueError):
    """Invalid calibration inputs or numerical failure."""


class NonPsdCovarianceError(MapHjcCalibrationError):
    """Prior covariance must be symmetric positive definite."""


class InvalidSegmentLengthError(MapHjcCalibrationError):
    """Lengths must be positive finite metres."""


class InsufficientFramesError(MapHjcCalibrationError):
    """Too few samples."""


class CyclicSubjectPayloadError(MapHjcCalibrationError):
    """Recursive or excessively nested input."""


def _require(condition: object, field: str) -> None:
    if not condition:
        raise MapHjcCalibrationError(field)


def _number(x: Any) -> float:
    numeric = isinstance(x, (int, float, np.integer, np.floating))
    _require(numeric and not isinstance(x, bool), "real number")
    _require(-sys.float_info.max <= x <= sys.float_info.max, "finite float64")
    return float(x)


def _array(x: Any, shape: tuple[int, ...] | None) -> np.ndarray:
    try:
        if isinstance(x, np.ndarray) and x.dtype.kind in "iuf":
            a = x.astype(float, copy=True)
        else:
            a = np.vectorize(_number, otypes=[float])(np.asarray(x, dtype=object))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise MapHjcCalibrationError("numeric array") from exc
    _require(
        (shape is None or a.shape == shape) and np.isfinite(a).all(), f"finite {shape}"
    )
    a.flags.writeable = False
    return a


@dataclass(frozen=True, slots=True)
class HjcPrior:
    mu_prior: np.ndarray
    sigma_prior: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "mu_prior", _array(self.mu_prior, (3,)))
        s = _array(self.sigma_prior, (3, 3))
        if np.linalg.norm(s - s.T, np.inf) > 1e-10:
            raise NonPsdCovarianceError("asymmetric")
        try:
            np.linalg.cholesky(s)
        except np.linalg.LinAlgError as exc:
            raise NonPsdCovarianceError("not positive definite") from exc
        object.__setattr__(self, "sigma_prior", s)


def _count(n: int, minimum: int = 1) -> None:
    _require(type(n) is int and minimum <= n <= np.iinfo(np.intp).max, "integer count")


@dataclass(frozen=True, slots=True)
class MapHjcConfig:
    min_frames: int = 30
    min_rom_deg: float = 20.0
    sigma_obs_m: float = 0.004
    huber_delta_m: float = 0.010
    max_irls_iters: int = 25
    irls_tol_m: float = 1e-7
    low_rom_cov_scale: float = 1.05
    max_payload_depth: int = 16

    def __post_init__(self) -> None:
        for n in (self.min_frames, self.max_irls_iters, self.max_payload_depth):
            _count(n)
        _require(0 < _number(self.min_rom_deg) <= 180, "ROM")
        _require(_number(self.low_rom_cov_scale) >= 1, "covariance scale")
        for x in (self.sigma_obs_m, self.huber_delta_m, self.irls_tol_m):
            _require(_number(x) > 0, "positive IRLS parameters")


@dataclass(frozen=True, slots=True)
class MapHjcResult:
    mu_post: np.ndarray
    sigma_post: np.ndarray
    observability_status: Literal["calibrated", "prior_fallback_low_rom"]
    rom_deg: float
    inlier_fraction: float
    iterations: int

    def __post_init__(self) -> None:
        checked = HjcPrior(self.mu_post, self.sigma_post)
        object.__setattr__(self, "mu_post", checked.mu_prior)
        object.__setattr__(self, "sigma_post", checked.sigma_prior)


@dataclass(frozen=True, slots=True)
class SubjectCalibrationResult:
    subject_id: str
    manifest_hash: str
    segment_lengths_m: dict[str, float]
    segment_scales: dict[str, float]
    marker_offsets_m: dict[str, np.ndarray]
    hjc_left: MapHjcResult
    hjc_right: MapHjcResult


@dataclass(frozen=True, slots=True)
class SyntheticHjcFixture:
    seed: int
    manifest_hash: str
    ground_truth_hjc_m: np.ndarray
    ground_truth_radius_m: float
    ground_truth_segment_lengths_m: dict[str, float]
    prior: HjcPrior
    femur_points_pelvis: np.ndarray
    rom_deg: float


def _rays(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.linalg.norm(v, axis=1)
    _require(np.all(d > 0), "undefined ray")
    return v / d[:, None], d


def _rom_deg(rays: np.ndarray) -> float:
    """Estimate angular span robustly as max pairwise angle over 80% closest to median ray."""
    median_ray = np.median(rays, axis=0)
    norm = float(np.linalg.norm(median_ray))
    if norm == 0.0:
        trimmed = rays
    else:
        median_ray = median_ray / norm
        angles = np.arccos(np.clip(rays @ median_ray, -1.0, 1.0))
        keep = max(2, int(0.8 * len(rays)))
        trimmed = rays[np.argsort(angles)[:keep]]
    cosine = min(
        (block @ trimmed.T).min()
        for block in np.array_split(trimmed, 1 + len(trimmed) // 256)
    )
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


@np.errstate(over="raise", invalid="raise", divide="raise")
def estimate_map_hjc(
    femur_points_pelvis: np.ndarray,
    prior: HjcPrior,
    config: MapHjcConfig = MapHjcConfig(),
) -> MapHjcResult:
    """Fit center and nuisance radius jointly, marginalizing radius for uncertainty."""
    _require(
        isinstance(prior, HjcPrior) and isinstance(config, MapHjcConfig), "prior/config"
    )
    p = _array(femur_points_pelvis, None)
    _require(p.ndim == 2 and p.shape[1] == 3, "T by 3 points")
    if len(p) < config.min_frames:
        raise InsufficientFramesError(len(p))
    mu, s = prior.mu_prior, prior.sigma_prior
    try:
        rays, d = _rays(p - mu)
        rom = _rom_deg(rays)
        if rom < config.min_rom_deg:
            return MapHjcResult(
                mu, s * config.low_rom_cov_scale, "prior_fallback_low_rom", rom, 0.0, 0
            )
        precision = np.pad(np.linalg.inv(s), ((0, 1), (0, 1)))
        start = np.r_[mu, np.median(d)]
        theta = start.copy()
        for i in range(config.max_irls_iters + 1):
            rays, d = _rays(p - theta[:3])
            e = d - theta[3]
            delta = config.huber_delta_m
            w = delta / np.maximum(delta, abs(e))
            jac = np.column_stack((-rays, -np.ones(len(p))))
            weighted = jac.T * w / config.sigma_obs_m**2
            h = precision + weighted @ jac
            step = np.linalg.solve(h, weighted @ e + precision @ (theta - start))
            if np.linalg.norm(step) < config.irls_tol_m:
                inliers = w == 1
                n_inliers = int(np.sum(inliers))
                inlier_rom = _rom_deg(rays[inliers]) if n_inliers >= 2 else 0.0
                if n_inliers < config.min_frames or inlier_rom < config.min_rom_deg:
                    return MapHjcResult(
                        mu,
                        s * config.low_rom_cov_scale,
                        "prior_fallback_low_rom",
                        inlier_rom,
                        0.0,
                        0,
                    )
                cov = np.linalg.inv(h)[:3, :3]
                _require(cov.trace() < s.trace(), "no information gain")
                fraction = float(np.mean(inliers))
                cov = (cov + cov.T) / 2
                return MapHjcResult(theta[:3], cov, "calibrated", rom, fraction, i)
            theta -= step
    except (np.linalg.LinAlgError, ArithmeticError) as exc:
        raise MapHjcCalibrationError("unstable fit") from exc
    raise MapHjcCalibrationError("IRLS did not converge")


def _check_tree(root: object, limit: int) -> None:
    stack: list[tuple[Any, frozenset[int]]] = [(root, frozenset())]
    while stack:
        node, path = stack.pop()
        if id(node) in path or len(path) > limit:
            raise CyclicSubjectPayloadError("payload depth or cycle")
        if isinstance(node, (dict, list, tuple)):
            children = node.values() if isinstance(node, dict) else node
            stack.extend((child, path | {id(node)}) for child in children)


def _manifest(value: str) -> None:
    _require(
        isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "manifest hash"
    )


def _length(x: Any) -> float:
    try:
        value = _number(x)
        _require(value > 0, "positive length")
        return value
    except MapHjcCalibrationError as exc:
        raise InvalidSegmentLengthError("segment length") from exc


def calibrate_subject(
    subject_payload: dict[str, Any],
    manifest_hash: str,
    template_lengths_m: dict[str, float],
    config: MapHjcConfig = MapHjcConfig(),
) -> SubjectCalibrationResult:
    """Bind measured lengths, local offsets and bilateral fits to the WP1 digest."""
    _manifest(manifest_hash)
    _require(isinstance(config, MapHjcConfig), "config")
    _check_tree(subject_payload, config.max_payload_depth)

    def mapping(obj: Any) -> dict[str, Any]:
        _require(
            isinstance(obj, dict) and all(isinstance(k, str) and k for k in obj),
            "mapping",
        )
        return dict(obj)

    data = mapping(subject_payload)
    name = data.get("subject_id")
    _require(isinstance(name, str) and name.strip(), "subject ID")
    _manifest(data.get("manifest_hash", ""))
    _require(data.get("manifest_hash") == manifest_hash, "manifest mismatch")
    raw = mapping(data.get("segment_lengths_m"))
    _require(raw and raw.keys() == mapping(template_lengths_m).keys(), "segment keys")
    lengths = {k: _length(v) for k, v in raw.items()}
    scales = {
        k: _length(v / _length(template_lengths_m[k])) for k, v in lengths.items()
    }
    markers = mapping(data.get("marker_offsets_m"))
    offsets = {k: _array(v, (3,)) for k, v in markers.items()}

    def fit(key: str) -> MapHjcResult:
        side = mapping(data.get(key))
        _require("points" in side and "prior" in side, "hip measurements")
        return estimate_map_hjc(side["points"], side["prior"], config)

    left, right = fit("hjc_left"), fit("hjc_right")
    return SubjectCalibrationResult(
        str(name), manifest_hash, lengths, scales, offsets, left, right
    )


def generate_synthetic_hjc_fixture(
    seed: int,
    n_frames: int = 120,
    rom_deg: float = 45.0,
    noise_std_m: float = 0.001,
    outlier_fraction: float = 0.0,
    outlier_scale_m: float = 0.1,
    manifest_hash: str = "0" * 64,
) -> SyntheticHjcFixture:
    """Sample opposing cone edges and interior rays with isotropic marker noise."""
    _count(seed, 0)
    _count(n_frames, 2)
    _manifest(manifest_hash)
    _require(
        0 <= _number(rom_deg) <= 180 and 0 <= _number(outlier_fraction) <= 1,
        "span/fraction",
    )
    _require(_number(noise_std_m) >= 0 and _number(outlier_scale_m) >= 0, "noise")
    rng = np.random.default_rng(seed)
    center = _array([0.09, -0.05, 0.02], (3,))
    radius = 0.44
    prior = HjcPrior(
        center + [0.009, -0.006, 0.002], np.diag([0.012, 0.012, 0.004]) ** 2
    )
    # Golden-angle rim samples alternate with axial holds to constrain radius.
    az = np.arange(n_frames) * np.pi * (3 - np.sqrt(5))
    angle = np.radians(rom_deg) / 2 * (np.arange(n_frames) % 3 != 2)
    az[:2] = [0, np.pi]
    x = np.sin(angle)
    points = center + radius * np.column_stack(
        (x * np.cos(az), x * np.sin(az), -np.cos(angle))
    )
    points += rng.normal(0, noise_std_m, points.shape)
    count = round(n_frames * outlier_fraction)
    points[rng.choice(n_frames, count, replace=False)] += rng.normal(
        0, outlier_scale_m, (count, 3)
    )
    lengths = {"femur_l": radius, "femur_r": radius, "pelvis_w": 0.25}
    points = _array(points, points.shape)
    return SyntheticHjcFixture(
        seed, manifest_hash, center, radius, lengths, prior, points, rom_deg
    )
