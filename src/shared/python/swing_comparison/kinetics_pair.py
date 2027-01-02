"""Dynamics-file access and event alignment. World is SI, z up, target along -y."""
# fmt: off

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np

HEIGHT_RANGE_M = (0.5, 2.5)  # plausible golfer body height
ALIGN_EVENTS = ("address", "top", "delivery", "impact")
REQUIRED = (  # noqa: SIM905 - one readable field list
    "t ev_names ev_frames last_trusted total_mass fsp_normal body_names body_parent "
    "body_mass body_inertia body_pos body_com body_vcom body_omega joint_names "
    "joint_pos joint_F joint_M joint_power sys_com sys_vcom hands_pos hands_vel "
    "face_pos face_vel grip_omega grip_F grip_M grip_F_ztcf grip_M_ztcf grip_F_zvcf "
    "grip_M_zvcf grf_F grf_M_com"
).split()


@dataclass(frozen=True)
class Swing:
    """One swing's arrays with a display label and body height in metres."""

    data: Mapping[str, np.ndarray]
    label: str
    height: float

    def __post_init__(self) -> None:
        missing = [key for key in REQUIRED if key not in self.data]
        if missing:
            raise ValueError(f"dynamics file lacks: {', '.join(missing)}")
        if isinstance(self.height, bool) or not isinstance(self.height, Real):
            raise TypeError("height must be a real number of metres")
        low, high = HEIGHT_RANGE_M
        if not low <= self.height <= high:  # also rejects NaN and infinity
            raise ValueError(f"height must be between {low} and {high} metres")

    @property
    def mass(self) -> float:
        """Golfer mass in kilograms."""
        return float(self.data["total_mass"])

    def over_limit(self, limit_n: float = 50.0) -> np.ndarray:
        """1.0 on frames whose stored pelvis force residual exceeds the limit."""
        residual = self.data.get("fit_residual_F")
        if residual is None:
            return np.zeros(len(self.data["t"]))
        return (np.linalg.norm(residual, axis=1) > limit_n).astype(float)

    def event(self, name: str) -> float:
        """Fractional frame of a named swing event."""
        names = [str(item) for item in self.data["ev_names"]]
        return float(self.data["ev_frames"][names.index(name)])

    def joint(self, field: str, name: str) -> np.ndarray:
        """Per-frame values of one named joint."""
        names = [str(item) for item in self.data["joint_names"]]
        return np.asarray(self.data[field][:, names.index(name)])


def align(a: Swing, b: Swing, samples: int) -> tuple[np.ndarray, ...]:
    """Matched fractional frames for both swings, on the reference's clock.

    Postcondition: runs from address to the last time both have trusted
    kinetics, linear between shared events.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")
    knots_a = [a.event(name) for name in ALIGN_EVENTS]
    knots_b = [b.event(name) for name in ALIGN_EVENTS]
    times = np.interp(knots_b, np.arange(len(b.data["t"])), b.data["t"])
    end = min(
        np.interp(float(s.data["last_trusted"]), knots, times)
        for s, knots in ((a, knots_a), (b, knots_b))
    )
    clock = np.linspace(times[0], end, samples)
    return np.interp(clock, times, knots_a), np.interp(clock, times, knots_b), clock


def sample(series: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Linearly interpolate a (T, ...) series at fractional frames."""
    low = np.clip(np.floor(frames).astype(int), 0, len(series) - 2)
    weight = (frames - low).reshape((-1,) + (1,) * (series.ndim - 1))
    return series[low] * (1 - weight) + series[low + 1] * weight
