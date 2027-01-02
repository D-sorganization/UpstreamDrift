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
    "grip_M_zvcf grf_F grf_M_com fit_residual_F"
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
        self._validate_mass()

    def _validate_mass(self) -> float:
        """Stored mass in kg; raises unless it is one finite positive real.

        Mass scales every normalised channel, so an absent, non-scalar,
        non-numeric or non-positive value must fail before any output exists.
        """
        array = np.asarray(self.data["total_mass"])
        if array.shape != () or array.dtype.kind not in "iuf":
            raise ValueError(f"{self.label}: total_mass must be one real mass in kg")
        mass = float(array)
        if not np.isfinite(mass) or mass <= 0:
            raise ValueError(f"{self.label}: total_mass must be finite and positive, got {mass}")
        return mass

    @property
    def mass(self) -> float:
        """Golfer mass in kilograms; finite and positive."""
        return self._validate_mass()

    def over_limit(self, limit_n: float = 50.0) -> np.ndarray:
        """1.0 on frames whose stored pelvis force residual exceeds the limit.

        Raises ``ValueError`` unless every frame has a finite residual vector, so
        absent evidence is never shown as unflagged.
        """
        residual = np.asarray(self.data["fit_residual_F"], dtype=float)
        if residual.shape != (len(self.data["t"]), 3) or not np.isfinite(residual).all():
            raise ValueError(f"{self.label}: pelvis force residual must be finite (T, 3)")
        return (np.linalg.norm(residual, axis=1) > limit_n).astype(float)

    def valid(self, frames: np.ndarray) -> np.ndarray:
        """True at fractional frames that are trusted and within the residual limit.

        A sample between two frames is valid only if both frames are. Raises
        ``ValueError`` when residual evidence is missing or not finite.
        """
        trusted = frames <= float(self.data["last_trusted"]) + 1e-9
        return np.asarray(trusted & (sample(self.over_limit(), frames) <= 1e-9))

    def event(self, name: str) -> float:
        """Fractional frame of a named swing event."""
        names = [str(item) for item in self.data["ev_names"]]
        return float(self.data["ev_frames"][names.index(name)])

    def joint(self, field: str, name: str) -> np.ndarray:
        """Per-frame values of one named joint."""
        names = [str(item) for item in self.data["joint_names"]]
        return np.asarray(self.data[field][:, names.index(name)])


def _knots(swing: Swing) -> list[float]:
    """Event frames of one swing, after checking its time, events and cutoff."""
    t = np.asarray(swing.data["t"], dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError(f"{swing.label}: time must be finite and increasing")
    knots = [swing.event(name) for name in ALIGN_EVENTS]
    inside = all(0 <= knot <= len(t) - 1 for knot in knots)  # rejects NaN
    if not inside or not (np.diff(knots) > 0).all():
        raise ValueError(f"{swing.label}: events must be in range and in order")
    cutoff = float(swing.data["last_trusted"])
    if not knots[0] < cutoff <= len(t) - 1:  # rejects NaN and an empty interval
        raise ValueError(f"{swing.label}: last_trusted must follow address in range")
    swing.over_limit()  # residual evidence must exist before anything is written
    return knots


def align(a: Swing, b: Swing, samples: int) -> tuple[np.ndarray, ...]:
    """Matched fractional frames for both swings, on the reference's clock.

    Postcondition: runs from address to the last time both have trusted
    kinetics, linear between shared events.
    """
    if samples < 2:
        raise ValueError("samples must be at least 2")
    knots_a, knots_b = _knots(a), _knots(b)
    times = np.interp(knots_b, np.arange(len(b.data["t"])), b.data["t"])
    end = min(
        np.interp(float(s.data["last_trusted"]), knots, times)
        for s, knots in ((a, knots_a), (b, knots_b))
    )
    clock = np.linspace(times[0], end, samples)
    return np.interp(clock, times, knots_a), np.interp(clock, times, knots_b), clock


def sample(series: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Linearly interpolate a (T, ...) series at fractional frames.

    A frame that lands exactly on a stored sample reads only that sample, so a
    non-finite neighbour is never multiplied by a zero weight and never
    contaminates an exact-frame value.
    """
    low = np.clip(np.floor(frames).astype(int), 0, len(series) - 2)
    weight = (frames - low).reshape((-1,) + (1,) * (series.ndim - 1))
    left, right = series[low], series[low + 1]
    values = left * (1 - weight) + right * weight
    values = np.where(weight == 0, left, values)
    return np.asarray(np.where(weight == 1, right, values))
