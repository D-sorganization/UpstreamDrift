"""Two-swing comparison payload. Additive to MomentumVisuals v1; see README.

Swings are aligned by shared events, sampled on one phase axis and differenced
(subject minus reference) in world SI and in body-size-normalised units.
"""

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from math import isfinite
from numbers import Integral, Real

import numpy as np

from ...core.physics_constants import GRAVITY_M_S2
from . import (
    Angular,
    Frame,
    Group,
    Interface,
    MomentumVisuals,
    synthetic_fixture,
    trend,
)

EVENTS = ("address", "top", "transition", "delivery", "impact", "finish")
AXES = ("x", "y", "z", "magnitude")
Series = tuple[float | None, ...]
# Every number the comparison computes with is zero or has a magnitude in this
# range, so no product, square or ratio of them can overflow or underflow.
SUPPORTED = (1e-30, 1e30)


def _finite(name: str, value: object) -> float:
    """value as a float; booleans, non-numbers, NaN and infinity are rejected."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float") from None
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _exact(name: str, value: object) -> int | float:
    """value as a native int or float holding exactly the supplied number."""
    number = _finite(name, value)
    if isinstance(value, Integral):
        return int(value)
    if number != value:
        raise ValueError(f"{name} has no exact float form")
    return number


def _supported(name: str, value: object) -> float:
    """A float to compute with, inside the supported numeric range."""
    number = _finite(name, value)
    low, high = SUPPORTED
    if number and not low <= abs(number) <= high:
        raise ValueError(f"{name} is outside the supported range {low} to {high}")
    return number


def _positive(name: str, value: object) -> float:
    number = _finite(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive")
    return number


def _non_negative(name: str, value: object) -> float:
    number = _finite(name, value)
    if number < 0:
        raise ValueError(f"{name} must not be negative")
    return number


def _native(name: str, value: object) -> object:
    """value rebuilt from native JSON types, keeping its values.

    NumPy scalars and arrays are converted; NaN, infinity and types with no
    JSON form are rejected, naming the offending field.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, dict):
        return {k: _native(f"{name}.{k}", v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_native(f"{name}[{i}]", v) for i, v in enumerate(value)]
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, (np.ndarray, np.bool_)):
        return _native(name, value.tolist())
    return _exact(name, value)


@dataclass(frozen=True)
class BodyScale:
    mass_kg: float
    height_m: float
    estimated: bool

    def __post_init__(self) -> None:
        # native numbers keep the wire form strict JSON and exact
        for name in ("mass_kg", "height_m"):
            value = getattr(self, name)
            _positive(name, value)
            object.__setattr__(self, name, _exact(name, value))


@dataclass(frozen=True)
class Swing:
    """One payload with event times (s, payload clock) and error inputs.

    timing_sigma_s is the event timing uncertainty. floors maps an interface
    name to its (force N, moment N m) model error.
    """

    visuals: MomentumVisuals
    events: Mapping[str, float]
    scale: BodyScale
    timing_sigma_s: float
    floors: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if set(self.events) != set(EVENTS):
            raise ValueError(f"events must be increasing times for {EVENTS}")
        times = [_finite(f"events[{k!r}]", self.events[k]) for k in EVENTS]
        if np.any(np.diff(times) <= 0):
            raise ValueError(f"events must be increasing times for {EVENTS}")
        _non_negative("timing_sigma_s", self.timing_sigma_s)
        for name, (force, moment) in self.floors.items():
            _non_negative(f"floors[{name!r}] force", force)
            _non_negative(f"floors[{name!r}] moment", moment)

    @property
    def frame_count(self) -> int:
        """Number of source frames in the payload."""
        return len(self.visuals.frames)

    @property
    def estimated(self) -> bool:
        """True when the body scale or the payload is estimated."""
        return self.scale.estimated or self.visuals.estimated

    def floor(self, interface: str, quantity: str) -> float:
        """Model error floor of a load quantity; zero when none is supplied."""
        force, moment = self.floors.get(interface, (0.0, 0.0))
        value = {"force": force, "moment": moment}.get(quantity, 0.0)
        return _supported(f"floors[{interface!r}] {quantity}", value)

    def loads(self, interface: str) -> list[Interface]:
        """The interface's load in every frame that reports it."""
        return [
            f.interfaces[interface]
            for f in self.visuals.frames
            if interface in f.interfaces
        ]


@dataclass(frozen=True)
class Trace:
    """None marks a sample that cannot be determined in either swing."""

    key: str  # <group or interface>.<quantity>.<axis>
    unit: str
    normalised_unit: str
    subject: Series
    reference: Series
    difference: Series
    subject_normalised: Series
    reference_normalised: Series
    difference_normalised: Series
    uncertainty_normalised: Series
    score: float | None  # RMS difference over RMS uncertainty in the window
    estimated: bool
    determinable: bool


@dataclass(frozen=True)
class Comparison:
    """phase k is event k, linear in time between events."""

    events: tuple[str, ...]
    phase: tuple[float, ...]
    subject_time: tuple[float, ...]
    reference_time: tuple[float, ...]
    subject_frame: tuple[int, ...]  # nearest index into subject.frames
    reference_frame: tuple[int, ...]
    traces: tuple[Trace, ...]
    ranking: tuple[str, ...]  # trace keys, largest score first
    subject: MomentumVisuals
    reference: MomentumVisuals
    subject_scale: BodyScale
    reference_scale: BodyScale
    limits: tuple[str, ...]
    upper_lower_interface: str = "thoracic"  # lower body acting on upper body
    version: int = field(default=1, init=False)


_UNITS = {
    "angular_momentum": ("kg m^2/s", "1/s"),
    "linear_momentum": ("kg m/s", "1/s"),
    "force": ("N", "body weight"),
    "moment": ("N m", "body weight x height"),
}


def _divisor(quantity: str, scale: BodyScale) -> float:
    mass = _supported("scale.mass_kg", scale.mass_kg)
    height = _supported("scale.height_m", scale.height_m)
    return {
        "angular_momentum": mass * height**2,
        "linear_momentum": mass * height,
        "force": mass * float(GRAVITY_M_S2),
        "moment": mass * float(GRAVITY_M_S2) * height,
    }[quantity]


def _checked_vector(name: str, value: object) -> tuple[float, float, float]:
    """A 3-component vector with every component checked as a finite real.

    Checks run on the supplied objects, before any numeric coercion, so
    booleans and other wrong types fail closed instead of becoming 1.0/0.0.
    """
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be a 3-component vector")
    items = tuple(value)
    if len(items) != 3:
        raise ValueError(f"{name} must have 3 components")
    axes = ("x", "y", "z")
    checked = [
        _supported(f"{name}[{axis}]", item)
        for axis, item in zip(axes, items, strict=True)
    ]
    return checked[0], checked[1], checked[2]


def _source_times(swing: Swing) -> tuple[float, ...]:
    """Frame times checked finite and strictly increasing, as supplied."""
    frames = swing.visuals.frames
    if len(frames) < 2:
        raise ValueError("frames must contain strictly increasing times")
    times = tuple(_supported(f"frames[{i}].time", f.time) for i, f in enumerate(frames))
    if any(b <= a for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("frame times must be strictly increasing")
    return times


def _vectors(
    frame: Frame, index: int = 0
) -> dict[tuple[str, str], tuple[float, float, float]]:
    out = {}
    for name, group in {**frame.groups, "whole": frame.whole}.items():
        prefix = f"frames[{index}].groups[{name!r}]"
        out[name, "angular_momentum"] = _checked_vector(
            f"{prefix}.angular[system_com].vector", group.angular["system_com"].vector
        )
        out[name, "linear_momentum"] = _checked_vector(f"{prefix}.linear", group.linear)
    for name, load in frame.interfaces.items():
        prefix = f"frames[{index}].interfaces[{name!r}]"
        out[name, "force"] = _checked_vector(f"{prefix}.force", load.force)
        out[name, "moment"] = _checked_vector(f"{prefix}.moment", load.moment)
    return out


def _validate_payload(swing: Swing) -> None:
    """Check the source clock and every vector, before interpolation.

    The payload is embedded unchanged in the result, so fields the comparison
    does not consume must have a strict JSON form too. Only present values are
    checked: a legitimately missing interface sample stays missing (null in
    the traces), it is not an error.
    """
    _source_times(swing)
    for i, frame in enumerate(swing.visuals.frames):
        _vectors(frame, i)
    _native("visuals", asdict(swing.visuals))


def _table(swing: Swing) -> dict[tuple[str, str], np.ndarray]:
    """(name, quantity) to frames x (x, y, z, magnitude), NaN when absent."""
    rows = [_vectors(f, i) for i, f in enumerate(swing.visuals.frames)]
    table = {}
    for key in {k for row in rows for k in row}:
        xyz = np.array([row.get(key, (np.nan,) * 3) for row in rows])
        table[key] = np.column_stack((xyz, np.linalg.norm(xyz, axis=1)))
    return table


def _series(x: np.ndarray) -> Series:
    return tuple(float(v) if np.isfinite(v) else None for v in x)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


class _Sampler:
    def __init__(self, swing: Swing, phase: np.ndarray) -> None:
        self.swing = swing
        # payload validation precedes every coercion and interpolation below
        self.source = np.array(_source_times(swing))
        self.table = _table(swing)
        knots = [_supported(f"events[{k!r}]", swing.events[k]) for k in EVENTS]
        if knots[0] < self.source[0] or knots[-1] > self.source[-1]:
            raise ValueError("events must lie inside the sampled time range")
        self.time = np.interp(phase, np.arange(len(EVENTS)), knots)

    def frames(self) -> tuple[int, ...]:
        """Index of the source frame nearest to each phase sample."""
        return tuple(int(np.abs(self.source - t).argmin()) for t in self.time)

    def sample(self, key: tuple[str, str], column: int) -> tuple[np.ndarray, ...]:
        """Value and uncertainty: timing sensitivity with the model floor."""
        y = self.table[key][:, column]
        # a float: negating an unsigned NumPy scalar would wrap
        sigma = _supported("timing_sigma_s", self.swing.timing_sigma_s)
        value = np.interp(self.time, self.source, y)
        shifted = [
            np.abs(np.interp(self.time + d, self.source, y) - value)
            for d in (-sigma, sigma)
        ]
        model = self.swing.floor(*key)
        return value, np.hypot(np.fmax(*shifted), model)


def _trace(
    key: tuple[str, str],
    column: int,
    subject: _Sampler,
    reference: _Sampler,
    window: np.ndarray,
) -> Trace:
    name, quantity = key
    a, ua = subject.sample(key, column)
    b, ub = reference.sample(key, column)
    da = _divisor(quantity, subject.swing.scale)
    db = _divisor(quantity, reference.swing.scale)
    delta = a / da - b / db
    sigma = np.hypot(ua / da, ub / db)
    use = window & np.isfinite(delta) & np.isfinite(sigma)
    noise = _rms(sigma[use]) if use.any() else 0.0
    loads = [x for s in (subject, reference) for x in s.swing.loads(name)]
    # a load missing from any frame is unavailable, even when every load
    # that is present is determinable; momentum quantities have no loads
    available = quantity not in ("force", "moment") or len(loads) == (
        subject.swing.frame_count + reference.swing.frame_count
    )
    return Trace(
        f"{name}.{quantity}.{AXES[column]}",
        *_UNITS[quantity],
        _series(a),
        _series(b),
        _series(a - b),
        _series(a / da),
        _series(b / db),
        _series(delta),
        _series(sigma),
        _rms(delta[use]) / noise if noise > 0 else None,
        # every momentum is model-derived from differentiated poses
        subject.swing.estimated
        or reference.swing.estimated
        or any(x.estimated for x in loads),
        available and all(x.determinable for x in loads),
    )


def _partition(frame: Frame) -> frozenset[tuple[str, frozenset[str]]]:
    """Group names with their bodies, independent of member order."""
    return frozenset((k, frozenset(g.members)) for k, g in frame.groups.items())


def compare(
    subject: Swing,
    reference: Swing,
    *,
    samples_per_phase: int = 50,
    window: tuple[str, str] = ("address", "impact"),
    limits: tuple[str, ...] = (),
) -> Comparison:
    """Difference two swings with the same group partition.

    Postcondition: every series has len(phase) samples and ranking is sorted.
    """
    if isinstance(samples_per_phase, bool) or not isinstance(
        samples_per_phase, Integral
    ):
        raise TypeError("samples_per_phase must be an integer")
    _positive("samples_per_phase", samples_per_phase)
    # a narrow NumPy integer would wrap in the grid size arithmetic
    count = int(samples_per_phase)
    _validate_payload(subject)
    _validate_payload(reference)
    frames = (*subject.visuals.frames, *reference.visuals.frames)
    if len({_partition(f) for f in frames}) != 1:
        raise ValueError("both swings need the same groups with the same members")
    phase = np.linspace(0, len(EVENTS) - 1, count * (len(EVENTS) - 1) + 1)
    lo, hi = (EVENTS.index(w) for w in window)
    inside = (phase >= lo) & (phase <= hi)
    a, b = _Sampler(subject, phase), _Sampler(reference, phase)
    traces = tuple(
        _trace(key, column, a, b, inside)
        for key in sorted(a.table.keys() & b.table.keys())
        for column in range(len(AXES))
    )
    ranked = sorted(
        (t for t in traces if t.score is not None),
        key=lambda t: t.score or 0.0,
        reverse=True,
    )
    return Comparison(
        EVENTS,
        tuple(phase.tolist()),
        tuple(a.time.tolist()),
        tuple(b.time.tolist()),
        a.frames(),
        b.frames(),
        traces,
        tuple(t.key for t in ranked),
        subject.visuals,
        reference.visuals,
        subject.scale,
        reference.scale,
        limits,
    )


def to_wire(comparison: Comparison) -> dict:
    """JSON-safe dict (strict JSON: missing samples are null)."""
    return {k: _native(k, v) for k, v in asdict(comparison).items()}


def _rescaled(visuals: MomentumVisuals, gain: float, stretch: float) -> MomentumVisuals:
    """Fixture with momenta times gain on a clock slowed by stretch.

    Postcondition: rates, trends, peaks and the hand moment (dH/dt) stay
    consistent with the scaled momenta, so groups still sum to the whole.
    """
    peaks = {mode: gain * peak for mode, peak in visuals.h_ref.items()}
    faster = gain / stretch

    def angular(a: Angular) -> Angular:
        magnitude_rate = faster * a.magnitude_rate
        return replace(
            a,
            vector=(0.0, 0.0, gain * a.vector[2]),
            rate=(0.0, 0.0, faster * a.rate[2]),
            magnitude_rate=magnitude_rate,
            trend=trend(magnitude_rate, peaks[a.reference_mode]),
        )

    def group(g: Group) -> Group:
        return replace(g, angular={m: angular(a) for m, a in g.angular.items()})

    def frame(f: Frame) -> Frame:
        hands = f.interfaces["hands"]
        moment = (0.0, 0.0, faster * hands.moment[2])
        return replace(
            f,
            time=stretch * f.time,
            groups={k: group(g) for k, g in f.groups.items()},
            whole=group(f.whole),
            interfaces={"hands": replace(hands, moment=moment)},
        )

    frames = tuple(frame(f) for f in visuals.frames)
    return replace(visuals, frames=frames, h_ref=peaks)


def synthetic_pair(gain: float = 1.25, stretch: float = 1.0) -> tuple[Swing, Swing]:
    """Analytic subject and reference: momentum scaled by gain, time by stretch."""
    gain = _positive("gain", gain)
    stretch = _positive("stretch", stretch)
    base = synthetic_fixture()

    def swing(factor: float, momentum: float) -> Swing:
        times = (0.05, 0.4, 0.45, 0.65, 0.75, 0.95)
        events = {k: factor * t for k, t in zip(EVENTS, times, strict=True)}
        return Swing(
            _rescaled(base, momentum, factor),
            events,
            BodyScale(80.0, 1.8, False),
            0.01 * factor,
        )

    return swing(1.0, gain), swing(stretch, 1.0)
