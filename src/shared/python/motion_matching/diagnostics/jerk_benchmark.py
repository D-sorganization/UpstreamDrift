"""Synthetic known-truth smoothing benchmark (#18309, epic #18307).

A known swing (speed peaks at impact, then steps down) is corrupted with
noise, correlated depth noise, slow drift, left/right swaps, dropouts,
impact-time errors and sample-rate errors, and an estimator is scored against
the truth. Ground reaction is the whole-body force ``a_COM - g`` in body
weights, from the ``body_com`` point. The current smoothing is frozen as the baseline in
``jerk_baseline.json``. Synthetic data only.

    python -m <this module> [--out report.json] [--freeze]

Gates: clubhead speed within 1 percent, impact shift at most 1 sample, and the
ground-reaction, oscillation-count and jerk limits below. They were locked
before any fix was tested (#18311). No smoother can recover the truth from a
slow drift or a wrong sample rate; ``CATCH_ONLY`` cases are there to be failed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from src.shared.python.contracts import require
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.motion_matching.pipeline.reference import smooth_reference
from src.shared.python.signal_toolkit.signal_processing import (
    compute_spectral_arc_length,
)

RATE_HZ = 240.0
MARKERS = ("left_wrist", "right_wrist", "club_head", "body_com")
DEPTH = 1  # the camera axis of the synthetic capture
BASELINE_CUTOFF_HZ = 12.0  # frozen copy of the current reference cutoff
FROZEN_BASELINE = Path(__file__).with_name("jerk_baseline.json")
MAX_SPEED_LOSS = 0.01
MAX_IMPACT_SHIFT = 1
# Provisional force limits, the values declared in #18313 (body weights, BW).
MAX_GRF_VERTICAL_BW = 3.0
MAX_FRICTION = 1.2
OSCILLATION_PROMINENCE_BW = 0.05
MAX_GRF_OSCILLATIONS = 3
# Against the known truth, so they scale with the swing.
MAX_GRF_ERROR_BW = 0.05  # RMS
MAX_JERK_RATIO = 1.5  # RMS jerk over the true RMS jerk
CATCH_ONLY = ("slow_drift", "rate-5%", "rate+5%")
# Noise of each marker; the body averages many keypoints, so it has less.
_NOISE_SCALE = np.array([1.0, 1.0, 1.0, 0.2])
_HEAD = MARKERS.index("club_head")
_COM = MARKERS.index("body_com")

#: (points with NaN where missing, rate, impact index) -> finite points
Estimator = Callable[[np.ndarray, float, int], np.ndarray]


@dataclass(frozen=True)
class Case:
    """One corrupted observation of the synthetic swing."""

    name: str
    points: np.ndarray  # (N, markers, 3), NaN where missing
    impact_index: int  # as told to the estimator, possibly wrong
    held_out: np.ndarray  # (N,) samples withheld to measure error on
    rate_hz: float = RATE_HZ  # as told to the estimator, possibly wrong

    def __post_init__(self) -> None:
        number = isinstance(self.rate_hz, (int, float))
        require(
            number
            and not isinstance(self.rate_hz, bool)
            and math.isfinite(self.rate_hz)
            and self.rate_hz > 0,
            "rate_hz must be a positive finite number",
            self.rate_hz,
        )


def synthetic_swing() -> tuple[np.ndarray, int]:
    """Truth points (N, markers, 3) and the last pre-contact sample."""
    impact = 72
    t = np.arange(2 * impact) / RATE_HZ
    t_i = impact / RATE_HZ
    omega, decay = 27.0, 0.2  # rad/s at impact, follow-through time constant
    before = omega * t_i / 4.0 * (t / t_i) ** 4
    after = omega * t_i / 4.0 + 0.75 * omega * decay * -np.expm1(-(t - t_i) / decay)
    angle = np.where(t <= t_i, before, after) - np.pi / 2 - omega * t_i / 4.0
    points = np.zeros((len(t), len(MARKERS), 3))
    for m, radius in enumerate((0.60, 0.70, 1.70)):
        points[:, m, 0] = radius * np.cos(angle)
        points[:, m, 2] = 1.8 + radius * np.sin(angle)
    # Body: a weight shift and one push off the ground that peaks at impact.
    phase = np.pi * t / t_i
    points[:, _COM, 0] = 0.01 * np.sin(phase)
    points[:, _COM, 2] = 1.0 + 0.02 * np.cos(phase)
    return points, impact


def _depth_noise(rng: np.random.Generator, n: int) -> np.ndarray:
    """First-order correlated noise (N, markers, 3) on the depth axis only."""
    sigma, keep = 0.015, math.exp(-1.0 / (0.05 * RATE_HZ))  # 15 mm, 50 ms
    steps = rng.normal(0.0, sigma * _NOISE_SCALE, (n, len(MARKERS)))
    steps[1:] *= math.sqrt(1.0 - keep**2)
    out = np.zeros((n, len(MARKERS), 3))
    out[0, :, DEPTH] = steps[0]
    for i in range(1, n):
        out[i, :, DEPTH] = keep * out[i - 1, :, DEPTH] + steps[i]
    return out


def _slow_drift(n: int) -> np.ndarray:
    """A 1.5 Hz, 40 mm wander (N, 1, 3) in depth and height, all markers alike."""
    wander = 0.04 * np.sin(2.0 * np.pi * 1.5 * np.arange(n) / RATE_HZ)
    return wander[:, None, None] * np.array([0.0, 1.0, 1.0])


def cases(seed: int = 18309) -> tuple[Case, ...]:
    """The fixed scenarios; the same seed gives the same observations."""
    truth, impact = synthetic_swing()
    n = len(truth)
    rng = np.random.default_rng(seed)
    noise = truth + rng.normal(0.0, 0.005 * _NOISE_SCALE[:, None], truth.shape)
    held = np.zeros(n, dtype=bool)
    held[rng.choice(np.arange(2, n - 2), size=n // 20, replace=False)] = True

    swapped = noise.copy()
    for start in (30, impact - 2, 110):
        swapped[start : start + 3, [0, 1]] = swapped[start : start + 3, [1, 0]]
    dropped = noise.copy()
    for start in (20, impact - 8, 100):
        dropped[start : start + 5] = np.nan

    def case(
        name: str, points: np.ndarray, shift: int = 0, rate_hz: float = RATE_HZ
    ) -> Case:
        observed = points.copy()
        observed[held] = np.nan
        return Case(name, observed, impact + shift, held, rate_hz)

    clean = Case("clean", truth.copy(), impact, np.zeros(n, dtype=bool))
    faulted = dropped.copy()
    faulted[30:33, [0, 1]] = faulted[30:33, [1, 0]]
    return (
        clean,
        case("noise", noise),
        case("swaps", swapped),
        case("dropouts", dropped),
        case("depth_noise", noise + _depth_noise(rng, n)),
        case("slow_drift", noise + _slow_drift(n)),
        case("rate-5%", noise, rate_hz=0.95 * RATE_HZ),
        case("rate+5%", noise, rate_hz=1.05 * RATE_HZ),
        *(case(f"impact{e:+d}", faulted, e) for e in (-2, -1, 1, 2)),
    )


def baseline(points: np.ndarray, rate_hz: float, impact_index: int) -> np.ndarray:
    """The current smoothing: linear gap fill, then the impact-split low-pass."""
    flat = points.reshape(len(points), -1).copy()
    index = np.arange(len(flat))
    for column in flat.T:
        known = np.isfinite(column)
        column[:] = np.interp(index, index[known], column[known])
    smooth = smooth_reference(
        flat, rate_hz, BASELINE_CUTOFF_HZ, impact_index=impact_index
    )
    return smooth.reshape(points.shape)


def _head_speed(points: np.ndarray, rate_hz: float) -> np.ndarray:
    return np.linalg.norm(np.diff(points[:, _HEAD], axis=0), axis=1) * rate_hz


def _jerk(points: np.ndarray, marker: int, rate_hz: float) -> np.ndarray:
    # Compact differences: np.gradient is blind to frame-to-frame jitter.
    return np.linalg.norm(np.diff(points[:, marker], 3, axis=0), axis=1) * rate_hz**3


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))


def _ground_reaction(points: np.ndarray, rate_hz: float) -> np.ndarray:
    """Whole-body ground reaction in body weights, (N - 2, 3), z up."""
    accel = np.diff(points[:, _COM], 2, axis=0) * rate_hz**2
    return accel / float(GRAVITY_M_S2) + np.array([0.0, 0.0, 1.0])


def _force_metrics(
    out: np.ndarray, truth: np.ndarray, rate_hz: float
) -> dict[str, float]:
    """Plausibility of the ground reaction, and its error against the truth."""
    force = _ground_reaction(out, rate_hz)
    vertical = force[:, 2]
    # Unloaded frames count too: there, any horizontal force is an excess.
    excess = np.hypot(force[:, 0], force[:, 1]) - MAX_FRICTION * vertical.clip(0.0)
    error = np.linalg.norm(force - _ground_reaction(truth, RATE_HZ), axis=1)
    reversals = sum(
        len(find_peaks(sign * vertical, prominence=OSCILLATION_PROMINENCE_BW)[0])
        for sign in (1.0, -1.0)
    )
    return {
        "grf_vertical_min_bw": float(vertical.min()),
        "grf_vertical_max_bw": float(vertical.max()),
        "grf_friction_excess_bw": float(excess.clip(0.0).max()),
        "grf_error_bw": _rms(error),
        "grf_oscillations": reversals,
    }


def score(estimator: Estimator, case: Case) -> dict[str, float]:
    """Metrics of one estimator on one case, against the known truth.

    Rates of change use the rate the case claims, as a real match would.
    ``jerk_ratio`` is the worse of the clubhead (away from impact) and the body.
    """
    truth, impact = synthetic_swing()
    rate = case.rate_hz
    out = estimator(case.points.copy(), rate, case.impact_index)
    require(out.shape == truth.shape, "estimator must keep the shape", out.shape)
    require(bool(np.isfinite(out).all()), "estimator output must be finite")
    speed, true_speed = _head_speed(out, rate), _head_speed(truth, RATE_HZ)
    peak, true_peak = int(np.argmax(speed)), int(np.argmax(true_speed))
    jerk, true_jerk = _jerk(out, _HEAD, rate), _jerk(truth, _HEAD, RATE_HZ)
    away = np.abs(np.arange(len(jerk)) + 1.5 - impact) > 0.05 * RATE_HZ
    jerk_ratio = max(
        _rms(jerk[away]) / _rms(true_jerk[away]),
        _rms(_jerk(out, _COM, rate)) / _rms(_jerk(truth, _COM, RATE_HZ)),
    )
    error = (out - truth)[case.held_out]
    return {
        "speed_loss": float(1.0 - speed[: impact + 2].max() / true_speed[true_peak]),
        "impact_shift": peak - true_peak,
        "held_out_rmse_m": float(np.sqrt(np.mean(np.sum(error**2, axis=-1))))
        if error.size
        else 0.0,
        "sal": float(compute_spectral_arc_length(speed, rate)),
        "jerk_rms_m_s3": _rms(jerk[away]),
        "jerk_ratio": jerk_ratio,
        **_force_metrics(out, truth, rate),
    }


def passes_gates(metrics: dict[str, float]) -> bool:
    """True when every locked limit holds; recomputed, and NaN never passes.

    The speed gate is two-sided, so a rate error that speeds the club up fails.
    """
    return (
        abs(metrics["speed_loss"]) < MAX_SPEED_LOSS
        and abs(metrics["impact_shift"]) <= MAX_IMPACT_SHIFT
        and metrics["grf_vertical_min_bw"] >= 0.0
        and metrics["grf_vertical_max_bw"] <= MAX_GRF_VERTICAL_BW
        and metrics["grf_friction_excess_bw"] <= 0.0
        and metrics["grf_error_bw"] <= MAX_GRF_ERROR_BW
        and metrics["grf_oscillations"] <= MAX_GRF_OSCILLATIONS
        and metrics["jerk_ratio"] <= MAX_JERK_RATIO
    )


def run_benchmark(estimator: Estimator = baseline) -> dict[str, dict[str, float]]:
    """Score ``estimator`` on every case; adds ``gates_pass`` to each."""
    report = {}
    for case in cases():
        metrics = score(estimator, case)
        report[case.name] = {**metrics, "gates_pass": passes_gates(metrics)}
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Run the benchmark CLI, print the JSON report and return 0.

    ``--out`` writes the report to a file; ``--freeze`` also rewrites the
    frozen baseline.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--freeze", action="store_true", help="rewrite the baseline")
    args = parser.parse_args(argv)
    text = json.dumps(run_benchmark(), indent=2) + "\n"
    for path in (args.out, FROZEN_BASELINE if args.freeze else None):
        if path is not None:
            path.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
