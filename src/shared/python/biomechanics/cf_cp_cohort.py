"""CF/CP WP-1 cohort design and coordinate-invariant observable contract (#16011)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
_EPS = 1e-8


class AnatomicalHubLandmark(str, Enum):
    """Supported anatomical landmarks defining the proximal grip hub point."""

    LEFT_WRIST_JOINT_CENTER = "left_wrist_joint_center"
    MID_HANDS_CENTER = "mid_hands_center"
    RIGHT_WRIST_JOINT_CENTER = "right_wrist_joint_center"

    @property
    def description(self) -> str:
        """Return anatomical definition for this grip hub landmark."""
        return _LANDMARKS[self]

    @classmethod
    def validate(cls, value: AnatomicalHubLandmark | str) -> AnatomicalHubLandmark:
        """Validate and coerce an anatomical hub landmark identifier."""
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip())
        except ValueError as exc:
            raise ValueError(f"Unknown anatomical hub landmark: {value!r}") from exc


_LANDMARKS = {
    AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER: "Lead wrist joint center.",
    AnatomicalHubLandmark.MID_HANDS_CENTER: "Midpoint between grip hand centers.",
    AnatomicalHubLandmark.RIGHT_WRIST_JOINT_CENTER: "Trail wrist joint center.",
}


def _non_empty(name: str, value: str) -> str:
    """Validate that a string field is non-empty after stripping whitespace."""
    cleaned = str(value).strip()
    if not cleaned:
        raise ValueError(f"{name} must be a non-empty string")
    return cleaned


def _in_range(name: str, value: float, low: float, high: float = math.inf) -> float:
    """Validate that a scalar float is finite and within [low, high]."""
    val = float(value)
    if not math.isfinite(val) or val < low or val > high:
        raise ValueError(f"{name} must be finite in [{low}, {high}], got {value!r}")
    return val


def _ro_arr(name: str, values: npt.ArrayLike, ndim: int) -> FloatArray:
    """Copy array inputs into a finite, read-only float64 ndarray."""
    arr = np.asarray(values, dtype=np.float64).copy()
    if arr.ndim != ndim or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite {ndim}D array")
    arr.setflags(write=False)
    return arr


def _validate_traj(
    times_s: npt.ArrayLike,
    hub_pos_m: npt.ArrayLike,
    head_pos_m: npt.ArrayLike,
    eps: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate strictly increasing time and non-degenerate 3D trajectories."""
    t = _ro_arr("times_s", times_s, 1)
    hub, head = _ro_arr("hub_pos_m", hub_pos_m, 2), _ro_arr("head_pos_m", head_pos_m, 2)
    if t.size < 3 or np.any(np.diff(t) <= 0.0):
        raise ValueError("times_s must contain >= 3 strictly increasing samples")
    if hub.shape != (t.size, 3) or head.shape != (t.size, 3):
        raise ValueError("hub_pos_m and head_pos_m must have shape (N, 3)")
    if np.any(np.linalg.norm(head - hub, axis=1) <= eps):
        raise ValueError("Degenerate shaft vector: ||head - hub|| <= epsilon")
    return t, hub, head


def _uniform_grid(duration_s: float, n_samples: int) -> FloatArray:
    """Validate fixture duration and sample count and return a uniform grid."""
    dur = _in_range("duration_s", duration_s, 1e-4)
    if n_samples < 5:
        raise ValueError("n_samples must be >= 5")
    return np.linspace(0.0, dur, n_samples, dtype=np.float64)


def _safe_radius(kappa: FloatArray, eps: float = _EPS) -> FloatArray:
    """Convert hub curvature kappa_H to radius of curvature."""
    return np.where(kappa > eps, 1.0 / np.maximum(kappa, eps), np.inf)


@dataclass(frozen=True, slots=True)
class GolferCovariates:
    """Golfer anthropometric and performance covariates for stratification."""

    handicap_index: float
    clubhead_speed_mps: float
    height_m: float
    skill_tier: str
    club_type: str | None = None

    def __post_init__(self) -> None:
        """Fail closed on non-finite or out-of-range golfer covariates."""
        s = object.__setattr__
        for k, lo, hi in (
            ("handicap_index", -15.0, 54.0),
            ("clubhead_speed_mps", 1e-6, math.inf),
            ("height_m", 0.5, 2.6),
        ):
            s(self, k, _in_range(k, getattr(self, k), lo, hi))
        s(self, "skill_tier", _non_empty("skill_tier", self.skill_tier))
        if self.club_type is not None:
            s(self, "club_type", _non_empty("club_type", self.club_type))


@dataclass(frozen=True, slots=True)
class BlindedCoachTag:
    """Sealed coach regime tag that fails closed before explicit unblinding."""

    trial_id: str
    digest_label: str
    revealed: bool = False
    _sealed_label: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        """Enforce non-empty identifiers and sealed consistency."""
        s = object.__setattr__
        s(self, "trial_id", _non_empty("trial_id", self.trial_id))
        s(self, "digest_label", _non_empty("digest_label", self.digest_label))
        if self.revealed and not (self._sealed_label or "").strip():
            raise ValueError("revealed tag requires a non-empty sealed label")

    @property
    def label(self) -> str:
        """Return the coach label only after verified unblinding."""
        if not self.revealed or self._sealed_label is None:
            raise RuntimeError("BlindedCoachTag cannot be read before unblinding")
        return self._sealed_label

    def unblind(self, *, lock_verified: bool) -> BlindedCoachTag:
        """Return an unblinded copy once cohort lock verification passes."""
        if not lock_verified:
            raise RuntimeError("Cannot unblind coach tag until lock_verified=True")
        if self._sealed_label is None:
            raise ValueError("Cannot unblind tag without a sealed label")
        return BlindedCoachTag(
            self.trial_id, self.digest_label, True, self._sealed_label
        )

    @classmethod
    def seal(
        cls, trial_id: str, coach_label: str, *, salt: str = ""
    ) -> BlindedCoachTag:
        """Create a deterministic SHA-256 blinded coach tag."""
        tid = _non_empty("trial_id", trial_id)
        lbl = _non_empty("coach_label", coach_label)
        digest = hashlib.sha256(f"{salt}:{tid}:{lbl}".encode()).hexdigest()
        return cls(tid, digest, False, lbl)


@dataclass(frozen=True, slots=True)
class SwingTrialRecord:
    """Validated swing trial record with blinded tag and trajectories."""

    trial_id: str
    golfer_id: str
    hub_landmark: AnatomicalHubLandmark
    covariates: GolferCovariates
    coach_tag: BlindedCoachTag
    times_s: FloatArray
    hub_pos_m: FloatArray
    head_pos_m: FloatArray

    def __post_init__(self) -> None:
        """Validate identifiers, landmark, strictly increasing time, and 3D shape."""
        tid = _non_empty("trial_id", self.trial_id)
        gid = _non_empty("golfer_id", self.golfer_id)
        if self.coach_tag.trial_id != tid:
            raise ValueError("coach_tag.trial_id must match trial_id")
        lm = AnatomicalHubLandmark.validate(self.hub_landmark)
        t, hub, head = _validate_traj(
            self.times_s, self.hub_pos_m, self.head_pos_m, _EPS
        )
        updates = {
            "trial_id": tid,
            "golfer_id": gid,
            "hub_landmark": lm,
            "times_s": t,
            "hub_pos_m": hub,
            "head_pos_m": head,
        }
        for k, v in updates.items():
            object.__setattr__(self, k, v)


@dataclass(frozen=True, slots=True)
class CohortSplit:
    """Discovery and held-out splits with strict zero golfer overlap."""

    discovery: tuple[SwingTrialRecord, ...]
    held_out: tuple[SwingTrialRecord, ...]
    seed: int
    held_out_fraction: float

    def __post_init__(self) -> None:
        """Fail closed if splits are empty, invalid, or share any golfer_id."""
        if not self.discovery or not self.held_out:
            raise ValueError("discovery and held_out splits must both be non-empty")
        _in_range("held_out_fraction", self.held_out_fraction, 1e-6, 1.0 - 1e-6)
        d_ids = {r.golfer_id for r in self.discovery}
        h_ids = {r.golfer_id for r in self.held_out}
        if d_ids & h_ids:
            raise ValueError(f"Golfer overlap between splits: {sorted(d_ids & h_ids)}")
        t_ids = [r.trial_id for r in (*self.discovery, *self.held_out)]
        if len(set(t_ids)) != len(t_ids):
            raise ValueError("Duplicate trial_id found across cohort split")


def split_cohort_by_golfer(
    trials: Sequence[SwingTrialRecord],
    *,
    held_out_fraction: float = 0.3,
    seed: int = 42,
) -> CohortSplit:
    """Split swing trials into discovery and held-out sets at the golfer level."""
    if not trials:
        raise ValueError("trials must be non-empty")
    _in_range("held_out_fraction", held_out_fraction, 1e-6, 1.0 - 1e-6)
    if len({r.trial_id for r in trials}) != len(trials):
        raise ValueError("trials must have unique trial_id values")
    golfers = sorted({r.golfer_id for r in trials})
    if len(golfers) < 2:
        raise ValueError("Cohort split requires at least two distinct golfers")
    perm = np.random.default_rng(seed).permutation(len(golfers))
    n_held = max(1, min(len(golfers) - 1, round(len(golfers) * held_out_fraction)))
    held_ids = {golfers[int(idx)] for idx in perm[:n_held]}
    disc = tuple(r for r in trials if r.golfer_id not in held_ids)
    held = tuple(r for r in trials if r.golfer_id in held_ids)
    return CohortSplit(disc, held, seed, held_out_fraction)


@dataclass(frozen=True, slots=True)
class ReleaseObservables:
    """Coordinate-invariant SE(3) kinematic observables along a swing."""

    times_s: FloatArray
    kappa_h_inv_m: FloatArray
    psi_hub_rad: FloatArray
    shaft_rotation_rate_rad_s: FloatArray
    hub_rotation_rate_rad_s: FloatArray
    radius_of_curvature_m: FloatArray


def compute_release_observables(
    times_s: npt.ArrayLike,
    hub_pos_m: npt.ArrayLike,
    head_pos_m: npt.ArrayLike,
    *,
    epsilon: float = _EPS,
) -> ReleaseObservables:
    """Compute SE(3)-invariant hub curvature, shaft angle, and rotation rates."""
    eps = _in_range("epsilon", epsilon, 1e-15)
    t, hub, head = _validate_traj(times_s, hub_pos_m, head_pos_m, eps)
    shaft = head - hub
    s_hat = shaft / np.linalg.norm(shaft, axis=1, keepdims=True)
    shaft_rate = np.linalg.norm(np.gradient(s_hat, t, axis=0, edge_order=2), axis=1)
    v_h = np.gradient(hub - hub[0:1], t, axis=0, edge_order=2)
    a_h = np.gradient(v_h, t, axis=0, edge_order=2)
    speed = np.linalg.norm(v_h, axis=1)
    cross_norm = np.linalg.norm(np.cross(v_h, a_h), axis=1)
    moving = speed > eps
    safe_v = np.where(moving, speed, 1.0)
    kappa = np.where(moving, cross_norm / (safe_v**3), 0.0)
    hub_rate = np.where(moving, cross_norm / (safe_v**2), 0.0)
    v_hat = np.where(moving[:, None], v_h / safe_v[:, None], 0.0)
    dot = np.clip(np.sum(v_hat * s_hat, axis=1), -1.0, 1.0)
    psi = np.where(moving, np.arccos(dot), 0.0)
    rad = _safe_radius(kappa, eps)
    return ReleaseObservables(t, kappa, psi, shaft_rate, hub_rate, rad)


@dataclass(frozen=True, slots=True)
class AnalyticTrajectoryFixture:
    """Synthetic analytic swing trajectory bundled with expected observables."""

    regime: str
    times_s: FloatArray
    hub_pos_m: FloatArray
    head_pos_m: FloatArray
    expected: ReleaseObservables


def build_analytic_circular_cf_fixture(
    radius_m: float = 0.45,
    omega_rad_s: float = 12.0,
    shaft_length_m: float = 1.10,
    duration_s: float = 0.25,
    n_samples: int = 251,
) -> AnalyticTrajectoryFixture:
    """Generate a steady circular CF trajectory with exact observables."""
    r = _in_range("radius_m", radius_m, 1e-4)
    w = _in_range("omega_rad_s", omega_rad_s, 1e-4)
    length = _in_range("shaft_length_m", shaft_length_m, 1e-4)
    t = _uniform_grid(duration_s, n_samples)
    er = np.column_stack((np.cos(w * t), np.sin(w * t), np.zeros_like(t)))
    ones = np.ones(n_samples, dtype=np.float64)
    k_arr, p_arr = (1.0 / r) * ones, (0.5 * math.pi) * ones
    exp = ReleaseObservables(t, k_arr, p_arr, w * ones, w * ones, r * ones)
    return AnalyticTrajectoryFixture("cf", t, r * er, (r + length) * er, exp)


def build_analytic_tight_cp_fixture(
    vx_mps: float = 4.0,
    vy_mps: float = 8.0,
    tau_s: float = 0.04,
    shaft_omega_rad_s: float = 18.0,
    shaft_length_m: float = 1.10,
    duration_s: float = 0.20,
    n_samples: int = 201,
) -> AnalyticTrajectoryFixture:
    """Generate a tight CP pull-turn trajectory with sharp curvature spike."""
    vx, vy = _in_range("vx_mps", vx_mps, 1e-4), _in_range("vy_mps", vy_mps, 1e-4)
    tau = _in_range("tau_s", tau_s, 1e-4)
    length = _in_range("shaft_length_m", shaft_length_m, 1e-4)
    t = _uniform_grid(duration_s, n_samples)
    t_peak = 0.5 * float(t[-1])
    u = (t - t_peak) / tau
    hub_y = vy * tau * (np.logaddexp(u, -u) - math.log(2.0))
    hub = np.column_stack((vx * (t - t_peak), hub_y, np.zeros_like(t)))
    theta_s = (math.pi / 6.0) + shaft_omega_rad_s * (t - t_peak)
    s_hat = np.column_stack((np.cos(theta_s), np.sin(theta_s), np.zeros_like(t)))
    vy_t = vy * np.tanh(u)
    speed = np.hypot(vx, vy_t)
    cross_z = np.abs(vx * (vy / tau) / (np.cosh(u) ** 2))
    kappa = cross_z / (speed**3)
    dot = np.clip((vx * s_hat[:, 0] + vy_t * s_hat[:, 1]) / speed, -1.0, 1.0)
    psi = np.arccos(dot)
    s_rate = np.full(n_samples, abs(shaft_omega_rad_s))
    h_rate = cross_z / (speed**2)
    exp = ReleaseObservables(t, kappa, psi, s_rate, h_rate, _safe_radius(kappa))
    return AnalyticTrajectoryFixture("cp", t, hub, hub + length * s_hat, exp)
