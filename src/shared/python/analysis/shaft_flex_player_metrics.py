"""Per-rollout player metrics for the shaft-flex counterfactual bundle (#15824).

WP-3 of epic #15824 exports, for every matched forward rollout (ZTCF,
single-joint torque removal, gravity-off, rigidified shaft), the player
metrics named by ``counterfactual_bundle_v2`` ``playerMetrics``:

* impact clubhead speed, lead deflection and toe droop (interpolated at the
  declared impact time; deflections are ``None`` where the rollout has none,
  e.g. the rigidified shaft);
* time and value of peak elastic power, where elastic power is
  ``P_elastic = -dU_elastic/dt`` — negative while the shaft loads (stores
  energy), positive while it unloads (returns energy to the system);
* the unloading sign change: the first interpolated zero crossing of
  ``P_elastic`` from loading (``P < -deadband``) to unloading
  (``P > +deadband``);
* peak hand force and torque magnitudes and the net hand work
  ``W = integral (F . v + M . omega) dt`` (trapezoidal).

Frame and layout: ``hand_wrench_6d`` rows are ``[Fx, Fy, Fz, Mx, My, Mz]``
and ``hand_twist_6d`` rows are ``[vx, vy, vz, wx, wy, wz]``, both expressed
in the single bundle-level ``hand_wrench_frame``; the power ``W . V`` is
frame-invariant only when both share that frame, which the caller declares.

This module computes numbers only; it does not run rollouts or write
bundles. Preconditions are checked with explicit raises in the function
bodies so they still hold under ``python -O``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

#: Exact ``required`` key list of ``counterfactual_bundle_v2`` ``playerMetrics``.
PLAYER_METRIC_KEYS: tuple[str, ...] = (
    "impact_clubhead_speed_m_s",
    "impact_lead_deflection_m",
    "impact_toe_droop_m",
    "t_peak_elastic_power_s",
    "peak_elastic_power_w",
    "t_unloading_sign_change_s",
    "peak_hand_wrench_n",
    "peak_hand_torque_nm",
    "net_hand_work_j",
)

_WRENCH_WIDTH = 6
_LINEAR = slice(0, 3)
_ANGULAR = slice(3, 6)
_MIN_SAMPLES = 2


def _finite_scalar(raw: object, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(raw).__name__}")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


@dataclass(frozen=True)
class PlayerMetricsSettings:
    """Tunable thresholds for :func:`compute_player_metrics`.

    Attributes:
        sign_change_deadband_w: Elastic power magnitude (W) below which a
            sample counts as neither loading nor unloading, so solver noise
            around zero cannot register as an unloading event. Must be finite
            and non-negative.
    """

    sign_change_deadband_w: float = 0.0

    def __post_init__(self) -> None:
        value = _finite_scalar(self.sign_change_deadband_w, "sign_change_deadband_w")
        if value < 0.0:
            raise ValueError(f"sign_change_deadband_w must be >= 0, got {value!r}")


@dataclass(frozen=True)
class RolloutPlayerSeries:
    """Sampled series of one matched rollout, as the exporter holds them.

    ``elastic_power_w``, ``lead_deflection_m`` and ``toe_droop_m`` are
    ``None`` when the rollout has no flexible shaft or no such sensor.
    """

    time_s: object
    clubhead_speed_m_s: object
    impact_time_s: object
    hand_wrench_6d: object
    hand_twist_6d: object
    elastic_power_w: object = None
    lead_deflection_m: object = None
    toe_droop_m: object = None


@dataclass(frozen=True)
class PlayerMetrics:
    """Player metrics of one rollout; field names equal the schema keys."""

    impact_clubhead_speed_m_s: float
    impact_lead_deflection_m: float | None
    impact_toe_droop_m: float | None
    t_peak_elastic_power_s: float | None
    peak_elastic_power_w: float | None
    t_unloading_sign_change_s: float | None
    peak_hand_wrench_n: float
    peak_hand_torque_nm: float
    net_hand_work_j: float

    def as_schema_dict(self) -> dict[str, float | None]:
        """Return the ``playerMetrics`` object, keyed by ``PLAYER_METRIC_KEYS``."""
        return {key: getattr(self, key) for key in PLAYER_METRIC_KEYS}


def _finite_array(raw: object, name: str, shape: tuple[int, ...]) -> F64:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (np.ndarray, Sequence)):
        raise TypeError(f"{name} must be an array, got {type(raw).__name__}")
    arr = np.asarray(raw)
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be numeric, got dtype {arr.dtype}")
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    values = arr.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values")
    return values


def _optional_series(raw: object, name: str, n: int) -> F64 | None:
    return None if raw is None else _finite_array(raw, name, (n,))


def _time_axis(raw: object) -> F64:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, (np.ndarray, Sequence)):
        raise TypeError(f"time_s must be an array, got {type(raw).__name__}")
    n = int(np.asarray(raw).shape[0]) if np.ndim(raw) == 1 else -1
    if n < _MIN_SAMPLES:
        raise ValueError(f"time_s must be 1-D with >= {_MIN_SAMPLES} samples")
    t = _finite_array(raw, "time_s", (n,))
    if not np.all(np.diff(t) > 0.0):
        raise ValueError("time_s must be strictly increasing")
    return t


def _impact_time(raw: object, t: F64) -> float:
    value = _finite_scalar(raw, "impact_time_s")
    if not t[0] <= value <= t[-1]:
        raise ValueError(
            f"impact_time_s={value!r} lies outside the rollout [{t[0]}, {t[-1]}]"
        )
    return value


def _interp_or_none(t: F64, series: F64 | None, at: float) -> float | None:
    return None if series is None else float(np.interp(at, t, series))


def _peak_release(
    t: F64, power: F64 | None, deadband: float
) -> tuple[float | None, float | None]:
    """Time and value of the largest unloading (positive) elastic power."""
    if power is None or not np.any(power > deadband):
        return None, None
    k = int(np.argmax(power))
    return float(t[k]), float(power[k])


def _unloading_crossing(t: F64, power: F64 | None, deadband: float) -> float | None:
    """First interpolated loading-to-unloading zero crossing of ``power``."""
    if power is None:
        return None
    last_loading: int | None = None
    for k, p in enumerate(power):
        if p < -deadband:
            last_loading = k
        elif p > deadband and last_loading is not None:
            p0, p1 = power[last_loading], p
            frac = -p0 / (p1 - p0)
            return float(t[last_loading] + frac * (t[k] - t[last_loading]))
    return None


def _net_work(t: F64, wrench: F64, twist: F64) -> float:
    power = np.einsum("ij,ij->i", wrench, twist)
    return float(np.sum(0.5 * (power[1:] + power[:-1]) * np.diff(t)))


def compute_player_metrics(
    series: RolloutPlayerSeries, settings: PlayerMetricsSettings
) -> PlayerMetrics:
    """Compute the ``playerMetrics`` of one matched rollout.

    Args:
        series: Sampled rollout series (see :class:`RolloutPlayerSeries`).
        settings: Thresholds (see :class:`PlayerMetricsSettings`).

    Returns:
        :class:`PlayerMetrics`; ``None`` fields mean "not available" (no
        flexible shaft, no deflection sensor, or no unloading event).

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a series is non-finite, mis-shaped, the time axis is
            not strictly increasing, the clubhead speed is negative, or the
            impact time lies outside the rollout.

    Postconditions:
        ``peak_hand_wrench_n >= 0`` and ``peak_hand_torque_nm >= 0``; a
        non-``None`` ``t_unloading_sign_change_s`` lies inside the rollout.
    """
    if not isinstance(series, RolloutPlayerSeries):
        raise TypeError(f"series must be RolloutPlayerSeries, got {type(series)}")
    if not isinstance(settings, PlayerMetricsSettings):
        raise TypeError(
            f"settings must be PlayerMetricsSettings, got {type(settings).__name__}"
        )
    t = _time_axis(series.time_s)
    n = t.shape[0]
    impact = _impact_time(series.impact_time_s, t)
    speed = _finite_array(series.clubhead_speed_m_s, "clubhead_speed_m_s", (n,))
    if np.any(speed < 0.0):
        raise ValueError("clubhead_speed_m_s must be non-negative")
    wrench = _finite_array(series.hand_wrench_6d, "hand_wrench_6d", (n, _WRENCH_WIDTH))
    twist = _finite_array(series.hand_twist_6d, "hand_twist_6d", (n, _WRENCH_WIDTH))
    power = _optional_series(series.elastic_power_w, "elastic_power_w", n)
    lead = _optional_series(series.lead_deflection_m, "lead_deflection_m", n)
    droop = _optional_series(series.toe_droop_m, "toe_droop_m", n)

    deadband = float(settings.sign_change_deadband_w)
    t_peak, peak = _peak_release(t, power, deadband)
    return PlayerMetrics(
        impact_clubhead_speed_m_s=float(np.interp(impact, t, speed)),
        impact_lead_deflection_m=_interp_or_none(t, lead, impact),
        impact_toe_droop_m=_interp_or_none(t, droop, impact),
        t_peak_elastic_power_s=t_peak,
        peak_elastic_power_w=peak,
        t_unloading_sign_change_s=_unloading_crossing(t, power, deadband),
        peak_hand_wrench_n=float(np.max(np.linalg.norm(wrench[:, _LINEAR], axis=1))),
        peak_hand_torque_nm=float(np.max(np.linalg.norm(wrench[:, _ANGULAR], axis=1))),
        net_hand_work_j=_net_work(t, wrench, twist),
    )
