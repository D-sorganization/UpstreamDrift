"""Measured direction-specific active joint strength envelopes (#17923)."""

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RegularGridInterpolator


def _real_values(values: ArrayLike) -> NDArray[np.float64]:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError("strength data must be real numeric values")
    return raw.astype(float, copy=False)


class StrengthSurface:
    """Bilinear dynamometer calibration in signed model coordinates."""

    def __init__(
        self,
        *,
        source: str,
        angle_rad: ArrayLike,
        velocity_rad_s: ArrayLike,
        positive_nm: ArrayLike,
        negative_nm: ArrayLike,
    ) -> None:
        if not source.strip():
            raise ValueError("strength calibration requires provenance")
        self.source = source
        angle, speed = (_real_values(x).copy() for x in (angle_rad, velocity_rad_s))
        for axis in (angle, speed):
            if (
                axis.ndim != 1
                or axis.size < 2
                or not np.all(np.isfinite(axis))
                or not np.all(np.diff(axis) > 0)
            ):
                raise ValueError("expected finite strictly increasing calibration axes")
        if not speed[0] < 0 < speed[-1] or 0 not in speed:
            raise ValueError("need shortening, isometric and lengthening measurements")
        capacities = np.stack(
            [_real_values(negative_nm), _real_values(positive_nm)], axis=-1
        )
        if (
            capacities.shape != (angle.size, speed.size, 2)
            or not np.isfinite(capacities).all()
            or np.any(capacities < 0)
        ):
            raise ValueError("expected two nonnegative angle-by-speed capacity grids")
        if any(np.any(np.ptp(capacities, axis=i).max(axis=0) == 0) for i in (0, 1)):
            raise ValueError("each direction must vary with both posture and speed")
        self._surface = RegularGridInterpolator(
            (angle, speed), capacities, bounds_error=True
        )

    def bounds(self, q_rad: float, v_rad_s: float) -> tuple[float, float]:
        """Inclusive active torque bounds in N m. Never extrapolate."""
        point = np.stack([_real_values(q_rad), _real_values(v_rad_s)])
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError("expected finite joint position and speed")
        negative, positive = self._surface(point)[0]
        if not np.isfinite([negative, positive]).all():
            raise ValueError("nonfinite strength estimate")
        return -float(negative), float(positive)


def verify_active_torque(
    *,
    names: Sequence[str],
    profiles: Mapping[str, StrengthSurface],
    qpos: ArrayLike,
    qvel: ArrayLike,
    active_nm: ArrayLike,
    passive_nm: ArrayLike,
    grip_nm: ArrayLike,
) -> None:
    """Validate a full measured trace, with one column per calibrated joint.

    Active is actuator-only generalized torque. Passive and grip moments
    remain separate signed channels, never debits or credits to strength.
    """
    if (
        not names
        or len(set(names)) != len(names)
        or set(names) != set(profiles)
        or any(not name.strip() for name in names)
    ):
        raise ValueError("one strength profile per named joint required")
    arrays = [_real_values(x) for x in (qpos, qvel, active_nm, passive_nm, grip_nm)]
    q, v, active, _, _ = arrays
    if (
        q.ndim != 2
        or q.shape[1] != len(names)
        or not len(q)
        or any(a.shape != q.shape or not np.isfinite(a).all() for a in arrays)
    ):
        raise ValueError("expected aligned finite frame-by-joint arrays")
    for frame in range(len(q)):
        for j, name in enumerate(names):
            location = f"joint {name}, frame {frame}"
            try:
                lo, hi = profiles[name].bounds(q[frame, j], v[frame, j])
            except ValueError as exc:
                raise ValueError(f"uncalibrated state at {location}") from exc
            if not lo <= active[frame, j] <= hi:
                raise ValueError(f"active torque violation at {location}")
