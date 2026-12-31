"""Held-out RW3 diagnostics for paired IK and site predictions (#17846)."""

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from src.shared.python.biomechanics.conventions import finite_scalar
from src.shared.python.biomechanics.golf_trajectory import angular_velocity
from src.shared.python.biomechanics.joint_conventions import orientations_to_matrix
from src.shared.python.motion_pipeline.contracts import Marker
from src.shared.python.motion_pipeline.sources.rw3_adapter import RW3Trajectory

from .rw3_sensor_ik import _SENSORS, Array, RW3SensorIK, _array, _observed

ANGLES = ("LFE", "LRUD", "RFE", "RRUD", "Clubface")
CHANNELS = (
    tuple(f"{pair}.{a}" for pair in ("AB", "AC", "BC") for a in ANGLES)
    + ("X",)
    + _SENSORS
)
_ADVISORY = np.array([5, 5, 5, 5, 2] * 3 + [3] + [5] * len(_SENSORS))
_MIN_FILTER_SAMPLES = 16


def _freeze(raw: Array) -> Array:
    arr = np.array(raw, dtype=float, copy=True)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class Capture:
    """Raw sensor-only inputs. Each array is (N,3,4) with [R | p_m]."""

    times_s: Array
    poses: dict[str, Array]

    def __post_init__(self) -> None:
        object.__setattr__(self, "times_s", _freeze(self.times_s))
        object.__setattr__(
            self, "poses", {k: _freeze(v) for k, v in self.poses.items()}
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> "Capture":
        return Capture(self.times_s, self.poses)

    def objective(
        self,
        ik: RW3SensorIK,
        static: RW3Trajectory,
        index: int,
        cov: Mapping[str, Array],
    ) -> Callable[[Array], tuple[Array, Array]]:
        """Use an independent static frame for layout. Drop masked residual AND derivative rows."""
        if (
            type(index) is not int
            or not 0 <= index < len(self.times_s)
            or not self.poses
        ):
            raise ValueError("Expected visible sensor sample")
        if not set(self.poses) <= set(_SENSORS):
            raise ValueError("Unknown sensor")
        if getattr(static, "metadata", None):
            raise ValueError("Static layout must not carry held-out metadata")
        sample = deepcopy(static)
        sample.frames = [sample.frames[0]]
        sample.rotations = [sample.rotations[0]]
        frame = sample.frames[0]
        frame.markers = {n: frame.markers[n] for n in _SENSORS if n in frame.markers}
        sample.rotations[0] = {
            n: sample.rotations[0][n] for n in _SENSORS if n in sample.rotations[0]
        }
        identity_rot = np.eye(3).tolist()
        for n in _SENSORS:
            if n in self.poses:
                series = self.poses[n]
                marker = frame.markers[n]
                marker.x, marker.y, marker.z = (
                    float(series[index, 0, 3]),
                    float(series[index, 1, 3]),
                    float(series[index, 2, 3]),
                )
                sample.rotations[0][n] = series[index, :, :3].tolist()
            else:
                frame.markers[n] = Marker(name=n, x=0.0, y=0.0, z=0.0)
                sample.rotations[0][n] = deepcopy(identity_rot)
        rows = np.repeat([n in self.poses for n in _SENSORS], 6)

        def evaluate(q: Array) -> tuple[Array, Array]:
            fit = ik.linearize(q, sample, 0, cov)
            return fit.residual[rows], fit.jacobian[rows]

        return evaluate


@dataclass(frozen=True)
class Prediction:
    """B and C in ANGLES order, sensor rotations in sorted order, minimum joint clearance per frame."""

    ik_deg: Array
    sites_deg: Array
    rotations: Array
    margin_deg: Array


Refit = Callable[[tuple[Capture, ...], Capture, tuple[int, ...], float], Prediction]


def _wrap(deg: Array) -> Array:
    return (deg + 180) % 360 - 180


@dataclass(frozen=True)
class Trunk:
    """Static sensor-to-world matrices and calibrated sensor-local transverse references."""

    pelvis: Array
    upper: Array
    lateral: object
    ub3_m: object
    ub4_m: object

    def turn(self, r: Array) -> Array:
        """Neutral-relative projected separation around world +Z, degrees."""

        def yaw(name: str, reference: Array, axis: Array) -> Array:
            neutral = orientations_to_matrix(_array(reference, (3, 3)), "matrix")
            vectors = np.vstack((neutral @ axis, r[:, _SENSORS.index(name)] @ axis))
            if not np.isfinite(vectors).all() or np.any(
                np.hypot(*vectors[:, :2].T) < 1e-8
            ):
                raise ValueError("Unresolved horizontal trunk direction")
            a = np.rad2deg(np.arctan2(vectors[:, 1], vectors[:, 0]))
            return a[1:] - a[0]

        line = _array(self.ub4_m, (3,)) - _array(self.ub3_m, (3,))
        return _wrap(
            yaw("UprBody", self.upper, line)
            - yaw("Pelvis", self.pelvis, _array(self.lateral, (3,)))
        )


@dataclass(frozen=True)
class Score:
    """One sensitivity run. Gate arrays follow CHANNELS order."""

    x_deg: Array
    p95_deg: Array
    rate_p95_deg_s: dict[str, float]
    verdict: tuple[str, ...]
    advisory: tuple[str, ...]


@dataclass(frozen=True)
class Report:
    """Per-swing baseline, relaxed, low and high weight scores, plus worst baseline."""

    swings: dict[str, tuple[Score, ...]]
    worst: dict[str, tuple[str, float]]
    flagged: dict[str, tuple[int, ...]]
    floor_deg: Array


def _capture(s: RW3Trajectory) -> Capture:
    rate = finite_scalar(s.rate_hz, "rate")
    if (
        rate <= 0
        or len(s.frames) < _MIN_FILTER_SAMPLES
        or len(s.frames) - s.declared_samples not in (0, 1)
    ):
        raise ValueError(
            f"Invalid RW3 trial length (need >= {_MIN_FILTER_SAMPLES} samples) or rate"
        )
    t = np.arange(len(s.frames)) / rate
    if any(f.timestamp != t[i] or f.frame_index != i for i, f in enumerate(s.frames)):
        raise ValueError("Expected original RW3 clock")
    r, p = map(np.stack, zip(*(_observed(s, i) for i in range(len(t))), strict=True))
    raw = np.concatenate((r, p[..., None]), axis=-1)
    return Capture(t, {n: raw[:, i].copy() for i, n in enumerate(_SENSORS)})


def _rates(t: Array, actual: Array, pred: Array, hz: float) -> dict[str, float]:
    if len(t) < _MIN_FILTER_SAMPLES:
        raise ValueError(
            f"Expected at least {_MIN_FILTER_SAMPLES} samples for Butterworth filtering"
        )
    diffs = np.diff(t)
    dt = float(np.median(diffs))
    if (
        not np.isfinite(dt)
        or dt <= 0
        or not np.allclose(diffs, dt, rtol=1e-6, atol=1e-12)
    ):
        raise ValueError("Expected uniform positive sample spacing")
    fs = 1.0 / dt
    if not 0 < hz < 0.5 * fs:
        raise ValueError("Expected cutoff strictly below Nyquist")
    errors = np.stack(
        [
            angular_velocity(t, actual[:, i]) - angular_velocity(t, pred[:, i])
            for i in range(actual.shape[1])
        ],
        axis=1,
    )
    # Identical linear filtering commutes with subtraction. Even extension
    # avoids reflecting fast endpoint rates about their instantaneous value.
    sos = butter(4, hz, fs=fs, output="sos")
    filtered = sosfiltfilt(
        sos,
        _array(errors, actual.shape[:-1]),
        axis=0,
        padtype="even",
        padlen=min(24, len(t) - 1),
    )
    norms = np.linalg.norm(filtered, axis=-1)
    rates = _array(np.rad2deg(np.percentile(norms, 95, axis=0)), (len(_SENSORS),))
    return dict(zip(_SENSORS, rates, strict=True))


Diagnostics = tuple[Array, Array, dict[str, float]]


def _diagnose(
    c: Capture, direct: Array, p: Prediction, trunk: Trunk, hz: float
) -> Diagnostics:
    n = len(c.times_s)
    actual = np.stack([c.poses[name][:, :, :3] for name in _SENSORS], axis=1)
    pred = orientations_to_matrix(_array(p.rotations, actual.shape), "matrix")
    x = trunk.turn(actual)
    delta = actual.swapaxes(-1, -2) @ pred
    phi = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude().reshape(n, -1)
    b, d = _array(p.ik_deg, (n, 5)), _array(p.sites_deg, (n, 5))
    signed = _wrap(
        np.column_stack((direct - b, direct - d, b - d, x - trunk.turn(pred)))
    )
    errors = np.column_stack((abs(signed), np.rad2deg(phi)))
    p95 = _array(np.percentile(errors, 95, axis=0), (len(CHANNELS),))

    return x, p95, _rates(c.times_s, actual, pred, hz)


def _score(data: Diagnostics, floor: Array) -> Score:
    x, p95, rates = data

    def gates(low: Array, high: Array) -> tuple[str, ...]:
        return tuple(
            np.where(
                p95 <= low, "pass", np.where(p95 > high, "fail", "review")
            ).tolist()
        )

    high = _ADVISORY * np.array([2, 2, 2, 2, 1] * 3 + [2] + [1] * len(_SENSORS))
    calibrated = gates(floor, 2 * floor)
    return Score(x, p95, rates, calibrated, gates(_ADVISORY, high))


def validate(
    *,
    swings: Sequence[RW3Trajectory],
    mask: set[str],
    direct_deg: Mapping[str, Array],
    trunk: Trunk,
    fit: Refit,
    cutoff_hz: float,
    static_errors_deg: Array,
) -> Report:
    """Refit each held-out swing. Only the scorer receives hidden observations and direct angles."""
    ids = [s.id for s in swings]
    if len(ids) < 2 or len(set(ids)) != len(ids) or set(ids) != set(direct_deg):
        raise ValueError("Expected distinct paired swings")
    if not isinstance(mask, (set, frozenset)) or not mask < set(_SENSORS):
        raise ValueError("Expected a proper subset of sensor names")
    if isinstance(cutoff_hz, (bool, np.bool_)):
        raise ValueError("Boolean cutoff_hz rejected")
    hz = finite_scalar(cutoff_hz, "cutoff")
    if np.ndim(static_errors_deg) != 2 or len(static_errors_deg) < 2:
        raise ValueError("Expected independent static differences")
    static = _array(static_errors_deg, (len(static_errors_deg), len(CHANNELS)))
    if np.any(abs(static) > 180):
        raise ValueError("Expected principal static errors in degrees")
    floor = np.percentile(abs(static), 95, axis=0)
    captures = {s.id: _capture(s) for s in swings}
    if not 0 < hz < 0.5 * min(s.rate_hz for s in swings):
        raise ValueError("Expected common cutoff below Nyquist")
    flagged: dict[str, tuple[int, ...]] = {}

    def fold(key: str, c: Capture) -> tuple[Score, ...]:
        train = tuple(v for k, v in captures.items() if k != key)
        if any(
            all(
                v.poses[n].shape == c.poses[n].shape
                and np.allclose(
                    v.poses[n], c.poses[n], rtol=0.0, atol=1e-9, equal_nan=True
                )
                for n in _SENSORS
            )
            for v in train
        ):
            raise ValueError("Duplicate swing under another ID")
        test = Capture(c.times_s, {k: v for k, v in c.poses.items() if k not in mask})
        direct = _array(direct_deg[key], (len(c.times_s), 5))

        def run(frames: tuple[int, ...], weight: float) -> tuple[Diagnostics, Array]:
            p = fit(deepcopy(train), deepcopy(test), frames, weight)
            return _diagnose(c, direct, p, trunk, hz), _array(
                p.margin_deg, (len(c.times_s),)
            )

        base, margin = run((), 1.0)
        flagged[key] = tuple(map(int, np.flatnonzero(margin <= 2 + 1e-12)))
        runs = [base, *(run(flagged[key], w)[0] for w in (1.0, 0.1, 10.0))]
        return tuple(_score(data, floor) for data in runs)

    scores = {key: fold(key, c) for key, c in captures.items()}
    worst = {}
    for i, name in enumerate(CHANNELS):
        error, key = max((float(s[0].p95_deg[i]), k) for k, s in scores.items())
        worst[name] = (key, error)
    return Report(scores, worst, flagged, floor)
