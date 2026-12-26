"""ISP WP-2: MacKenzie net-force decomposition and plane-motion metrics (#16017)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

_EPS = 1e-12
# Below this horizontal normal component the plane is level to within 0.06 deg
# and its azimuth is numerically undefined.
_POLE_SIN = 1e-3
Vec3 = tuple[float, float, float]
Arr = NDArray[np.float64]
VecIn = Sequence[float] | NDArray[Any]
PtsIn = Sequence[Sequence[float]] | Sequence[NDArray[Any]] | NDArray[Any]

__all__ = [
    "IspForceDecomposition",
    "IspPlaneMotionMetrics",
    "compute_isp_plane_motion",
    "decompose_mackenzie_force",
]


@dataclass(frozen=True)
class IspForceDecomposition:
    """Net force decomposed onto an instantaneous swing-plane triad ``(s, t, n)``."""

    f_shaft_n: float
    f_tangent_n: float
    f_normal_n: float
    force_magnitude_n: float
    force_elevation_deg: float
    valid: bool


@dataclass(frozen=True)
class IspPlaneMotionMetrics:
    """Instantaneous swing-plane orientation rates at a single sample frame."""

    omega_plane_rad_s: Vec3
    plane_rotation_speed_rad_s: float
    inclination_rate_deg_s: float
    direction_rate_deg_s: float
    gap_broken: bool
    valid: bool


def _invalid_force() -> IspForceDecomposition:
    """Return an explicitly invalid force decomposition filled with NaNs."""
    nan = math.nan
    return IspForceDecomposition(nan, nan, nan, nan, nan, False)


def _invalid_motion(*, gap_broken: bool) -> IspPlaneMotionMetrics:
    """Return an explicitly invalid plane-motion record filled with NaNs."""
    nan = math.nan
    return IspPlaneMotionMetrics((nan, nan, nan), nan, nan, nan, gap_broken, False)


def _as_vec3(value: VecIn, name: str) -> Arr:
    """Convert a 3-vector input to float64 ndarray, enforcing shape ``(3,)``."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {arr.shape}")
    return arr


def _check_orthonormal(s: Arr, t: Arr, n: Arr, tol: float) -> None:
    """Raise ValueError unless ``(s, t, n)`` is finite and orthonormal within tol."""
    for name, vec in (("shaft_s", s), ("tangent_t", t), ("normal_n", n)):
        if not bool(np.all(np.isfinite(vec))):
            raise ValueError(f"{name} must contain finite entries")
        mag = float(np.linalg.norm(vec))
        if abs(mag - 1.0) > tol:
            raise ValueError(f"{name} not unit length (||v||={mag:.6g})")
    for na, va, nb, vb in (
        ("shaft_s", s, "tangent_t", t),
        ("shaft_s", s, "normal_n", n),
        ("tangent_t", t, "normal_n", n),
    ):
        dot = float(np.dot(va, vb))
        if abs(dot) > tol:
            raise ValueError(f"{na} and {nb} not orthogonal (dot={dot:.6g})")


def decompose_mackenzie_force(
    force_world: VecIn,
    shaft_s: VecIn,
    tangent_t: VecIn,
    normal_n: VecIn,
    *,
    valid: bool = True,
    ortho_tol: float = 1e-4,
) -> IspForceDecomposition:
    """Decompose ``force_world`` onto orthonormal MacKenzie triad ``(s, t, n)``."""
    if not math.isfinite(ortho_tol) or ortho_tol <= 0.0:
        raise ValueError(f"ortho_tol must be finite and > 0, got {ortho_tol!r}")

    f = _as_vec3(force_world, "force_world")
    s = _as_vec3(shaft_s, "shaft_s")
    t = _as_vec3(tangent_t, "tangent_t")
    n = _as_vec3(normal_n, "normal_n")
    if not valid:
        return _invalid_force()

    _check_orthonormal(s, t, n, ortho_tol)
    if not bool(np.all(np.isfinite(f))):
        return _invalid_force()

    fs, ft, fn = float(np.dot(f, s)), float(np.dot(f, t)), float(np.dot(f, n))
    mag = float(np.linalg.norm(f))
    elev = float(math.degrees(math.atan2(fn, math.hypot(fs, ft))))
    return IspForceDecomposition(fs, ft, fn, mag, elev, True)


def _validate_motion_inputs(
    times_s: Sequence[float] | NDArray[Any],
    normals: PtsIn,
    valid_mask: Sequence[bool] | NDArray[Any],
    max_gap_s: float,
) -> tuple[Arr, Arr, NDArray[np.bool_]]:
    """Validate shapes, timestamps, and valid-frame normals for motion metrics."""
    if not math.isfinite(max_gap_s) or max_gap_s <= 0.0:
        raise ValueError(f"max_gap_s must be finite and > 0, got {max_gap_s!r}")

    t_arr = np.asarray(times_s, dtype=np.float64)
    mask = np.asarray(valid_mask, dtype=bool)
    if t_arr.ndim != 1 or mask.ndim != 1 or t_arr.shape != mask.shape:
        raise ValueError("times_s and valid_mask must be 1-D arrays of equal length")

    n_frames = t_arr.shape[0]
    n_arr = np.asarray(normals, dtype=np.float64)
    if n_frames == 0:
        if n_arr.shape != (0, 3):
            raise ValueError(f"Empty normals must have shape (0, 3), got {n_arr.shape}")
        return t_arr, n_arr, mask
    if n_arr.shape != (n_frames, 3):
        raise ValueError(f"normals must have shape ({n_frames}, 3), got {n_arr.shape}")
    if not bool(np.all(np.isfinite(t_arr))):
        raise ValueError("times_s must contain finite values")
    if n_frames > 1 and not bool(np.all(np.diff(t_arr) > 0.0)):
        raise ValueError("times_s must be strictly increasing")

    unit_n = n_arr.copy()
    for idx in range(n_frames):
        if not bool(mask[idx]):
            continue
        vec = unit_n[idx]
        if not bool(np.all(np.isfinite(vec))):
            raise ValueError(f"Valid normal at index {idx} must be finite")
        mag = float(np.linalg.norm(vec))
        if mag <= _EPS:
            raise ValueError(f"Valid normal at index {idx} must be non-zero")
        unit_n[idx] = vec / mag
    return t_arr, unit_n, mask


def _find_segments(
    times: Arr, mask: NDArray[np.bool_], max_gap_s: float
) -> list[tuple[int, int]]:
    """Partition frame indices into maximal contiguous valid segments."""
    segments: list[tuple[int, int]] = []
    n_frames, idx = len(times), 0
    while idx < n_frames:
        if not bool(mask[idx]):
            idx += 1
            continue
        start = idx
        while (
            idx + 1 < n_frames
            and bool(mask[idx + 1])
            and float(times[idx + 1] - times[idx]) <= max_gap_s
        ):
            idx += 1
        segments.append((start, idx))
        idx += 1
    return segments


def _finite_diff(times: Arr, values: Arr, idx: int) -> Any:
    """Compute central or one-sided finite difference strictly inside one segment."""
    last = len(times) - 1
    if idx == 0:
        return (values[1] - values[0]) / float(times[1] - times[0])
    if idx == last:
        return (values[last] - values[last - 1]) / float(times[last] - times[last - 1])

    hp, hn = float(times[idx] - times[idx - 1]), float(times[idx + 1] - times[idx])
    if math.isclose(hp, hn, rel_tol=1e-12, abs_tol=1e-15):
        return (values[idx + 1] - values[idx - 1]) / (hp + hn)

    # Three-point Lagrange derivative for non-uniform spacing within max_gap_s.
    wp = -hn / (hp * (hp + hn))
    wc = (hn - hp) / (hp * hn)
    wn = hp / (hn * (hp + hn))
    return wp * values[idx - 1] + wc * values[idx] + wn * values[idx + 1]


def _align_normal_signs(unit_n: Arr) -> Arr:
    """Return normals with one continuous sign, facing up on average.

    ``n`` and ``-n`` describe the same plane, so the result (and every rate
    derived from it) does not depend on the sign of any input normal (#17410).
    """
    flips = np.sum(unit_n[1:] * unit_n[:-1], axis=1) < 0.0
    signs = np.concatenate(([1.0], np.where(np.cumsum(flips) % 2 == 1, -1.0, 1.0)))
    if float(np.dot(signs, unit_n[:, 2])) < 0.0:
        signs = -signs
    return unit_n * signs[:, None]


def _plane_direction_deg(times: Arr, unit_n: Arr) -> Arr:
    """Return the continuous plane heading in degrees for one segment.

    The heading is that of an undirected line, so it is unwrapped with a 180 deg
    period: a normal tilting through vertical keeps its heading. Samples at the
    pole, where azimuth is undefined, are interpolated from their neighbours.
    A real turn of more than 90 deg between samples cannot be resolved.
    """
    defined = np.hypot(unit_n[:, 0], unit_n[:, 1]) > _POLE_SIN
    if not bool(np.any(defined)):
        return np.zeros(len(times), dtype=np.float64)
    azimuth = np.arctan2(unit_n[defined, 1], unit_n[defined, 0])
    heading = np.degrees(np.unwrap(azimuth, period=np.pi))
    return np.asarray(np.interp(times, times[defined], heading), dtype=np.float64)


def _populate_segment(
    times: Arr,
    unit_n: Arr,
    segment: tuple[int, int],
    results: list[IspPlaneMotionMetrics],
) -> None:
    """Compute gap-safe plane-motion metrics for one contiguous valid segment."""
    start, end = segment
    n_total = len(times)
    if start == end:
        results[start] = _invalid_motion(gap_broken=start > 0 or end < n_total - 1)
        return

    st = times[start : end + 1]
    sn = _align_normal_signs(unit_n[start : end + 1])
    incl_deg = np.degrees(np.arccos(np.clip(sn[:, 2], -1.0, 1.0)))
    dir_deg = _plane_direction_deg(st, sn)
    seg_len = len(st)
    for k in range(seg_len):
        n_dot = _finite_diff(st, sn, k)
        w = np.cross(sn[k], n_dot)
        omega: Vec3 = (float(w[0]), float(w[1]), float(w[2]))
        speed = float(np.linalg.norm(n_dot))
        inc_rate = float(_finite_diff(st, incl_deg, k))
        dir_rate = float(_finite_diff(st, dir_deg, k))
        broken = (k == 0 and start > 0) or (k == seg_len - 1 and end < n_total - 1)
        results[start + k] = IspPlaneMotionMetrics(
            omega, speed, inc_rate, dir_rate, broken, True
        )


def compute_isp_plane_motion(
    times_s: Sequence[float] | NDArray[Any],
    normals: PtsIn,
    valid_mask: Sequence[bool] | NDArray[Any],
    *,
    max_gap_s: float = 0.05,
) -> tuple[IspPlaneMotionMetrics, ...]:
    """Compute gap-aware plane angular velocity and orientation rates.

    Rates do not depend on the sign of any normal: ``n`` and ``-n`` are the
    same plane.
    """
    t_arr, unit_n, mask = _validate_motion_inputs(
        times_s, normals, valid_mask, max_gap_s
    )
    if len(t_arr) == 0:
        return ()

    results = [_invalid_motion(gap_broken=False) for _ in range(len(t_arr))]
    for seg in _find_segments(t_arr, mask, max_gap_s):
        _populate_segment(t_arr, unit_n, seg, results)
    return tuple(results)
