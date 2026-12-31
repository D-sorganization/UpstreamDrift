"""Compare reviewed same-player captures offline, retaining gaps (#17939)."""

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.motion_pipeline.sources import C3DAdapter, RW3Adapter
from src.shared.python.opensim_parity.gate_common import row_norm_rms

SPEED = "Club speed (m/s)"
Array = NDArray[np.float64]


class Trial(BaseModel):
    """Scalar curves sampled on the same native clock as the ten event pins."""

    model_config = ConfigDict(strict=True, extra="forbid")
    source: Path | None = None
    player: str = Field(min_length=1)
    pins: list[int] = Field(min_length=10, max_length=10)
    curves: dict[str, list[float | None]] = Field(default_factory=dict)


class Capture(Trial):
    """A local recording and its reviewed annotations."""

    capture: str
    club: str = "Club"


def read_trial(path: Path) -> Trial:
    """Use adapter-normalized metres and native timestamps for marker speed."""
    spec = Capture.model_validate_json(path.read_bytes())
    source = path.parent / spec.capture
    suffix = source.suffix.lower()
    if suffix not in {".rw3", ".c3d"} or SPEED in spec.curves:
        raise ValueError("Supply an RW3 or C3D capture and omit derived club speed")
    adapter = RW3Adapter() if suffix == ".rw3" else C3DAdapter()
    frames = adapter.load(source).frames
    if len(frames) < 10 or any(len(v) != len(frames) for v in spec.curves.values()):
        raise ValueError("Provide one value per frame and at least ten frames")
    xyz = np.full((len(frames), 3), np.nan)
    for i, frame in enumerate(frames):
        point = frame.markers.get(spec.club)
        if point is not None and not point.occluded:
            xyz[i] = point.x, point.y, point.z
    velocity = np.gradient(xyz, [frame.timestamp for frame in frames], axis=0)
    speed = np.linalg.norm(velocity, axis=1)
    speed[~np.isfinite(xyz).all(axis=1)] = np.nan
    if not np.isfinite(speed).any():
        raise ValueError("Identify a tracked club marker using 'club'")
    return Trial(
        source=source.resolve(),
        player=spec.player,
        pins=spec.pins,
        curves={**spec.curves, SPEED: speed.tolist()},
    )


def _align(trial: Trial, key: str) -> tuple[Array, Array]:
    """Ten intervals per adjacent pair of pins. Never interpolate over missing data."""
    pins = trial.pins
    raw = np.asarray(trial.curves[key], dtype=float)
    if (
        not 0 <= pins[0] < pins[-1] < len(raw)
        or any(a >= b for a, b in zip(pins, pins[1:], strict=False))
        or np.isinf(raw).any()
    ):
        raise ValueError(
            "Use increasing in-range P1–P10 indices and finite values or gaps"
        )
    samples = np.interp(np.arange(91), np.arange(10) * 10, pins)
    # A difference between opposite extremes can overflow even when the
    # interpolated value fits. Exact frames have only one contributor.
    left = np.floor(samples).astype(int)
    right = np.ceil(samples).astype(int)
    fraction = samples - left
    aligned = (1 - fraction) * raw[left] + fraction * raw[right]
    # Native five-point quadratic Savitzky–Golay residual, interior only.
    windows = sliding_window_view(raw[pins[0] : pins[-1] + 1], 5)
    complete = windows[np.isfinite(windows).all(axis=1)]
    residual = complete @ (np.array([3, -12, 18, -12, 3]) / 35)
    if not np.isfinite(residual).all() or np.isinf(aligned).any():
        raise ValueError("Swing sample is not representable")
    return aligned, residual


def _pooled_rms(samples: Array) -> float:
    """Reduce one scalar per row in a fixed order, with max-absolute scaling."""
    return row_norm_rms(np.sort(samples)[:, None])


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Swing statistic is not representable")
    return value


def compare(trials: list[Trial]) -> dict[str, Any]:
    """Return finite statistics or gaps without player or file identifiers.

    Raise ValueError if a computed result cannot be represented as a float.
    """
    try:
        with np.errstate(over="raise", invalid="raise"):
            return _compare(trials)
    except (OverflowError, FloatingPointError) as exc:
        raise ValueError("Swing statistic is not representable") from exc


def _compare(trials: list[Trial]) -> dict[str, Any]:
    if len(trials) < 2 or not trials[0].player.strip() or not trials[0].curves:
        raise ValueError("Select at least two swings from one player")
    if any(
        t.player != trials[0].player or t.curves.keys() != trials[0].curves.keys()
        for t in trials
    ):
        raise ValueError("Player and metric labels including units must match")
    sources = [t.source for t in trials if t.source is not None]
    if len(set(sources)) != len(sources):
        raise ValueError("Choose distinct captures")
    labels = trials[0].curves
    if len(labels) > 100 or any(
        not k.strip() or len(k.encode("utf-16-le")) > 200 for k in labels
    ):
        raise ValueError("Use up to 100 metric labels of 1–100 characters")
    metrics = {}
    ranked: list[dict[str, Any]] = []
    for key in sorted(trials[0].curves):
        aligned, residuals = zip(*(_align(t, key) for t in trials), strict=True)
        matrix = np.stack(aligned)
        valid = matrix[np.isfinite(matrix)]
        scale = _pooled_rms(valid)
        noise = np.concatenate(residuals)
        means: list[float | None] = []
        deviations: list[float | None] = []
        for index, column in enumerate(matrix.T):
            values = column[np.isfinite(column)]
            if values.size < 2:
                means.append(None)
                deviations.append(None)
                continue
            # Exact accumulation keeps cancellation and ties independent of
            # the order in which the player selected the recordings.
            observations = values.tolist()
            mean = statistics.mean(observations)
            sd = statistics.stdev(observations)
            means.append(mean)
            deviations.append(sd)
            if index % 10 == 0:
                ranked.append(
                    {
                        "metric": key,
                        "pin": index // 10 + 1,
                        "sd": sd,
                        "range": _finite(max(observations) - min(observations)),
                        "cv": _finite(sd / abs(mean)) if mean else None,
                        "score": _finite(sd / scale) if scale else 0,
                    }
                )
        metrics[key] = {
            "mean": means,
            "count": np.isfinite(matrix).sum(axis=0).tolist(),
            "sd": deviations,
            "noise": _pooled_rms(noise) if noise.size else None,
        }
    ranked.sort(key=lambda row: (-row["score"], row["pin"], row["metric"]))
    return {"trials": len(trials), "metrics": metrics, "hotspots": ranked}


def main() -> None:
    """Write a new local comparison without overwriting a capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.dumps(
        compare([read_trial(p) for p in args.annotations]), allow_nan=False
    )
    if len(payload) > 2_000_000:
        parser.error("Reduce the number of metrics to fit the viewer limit of 2 MB")
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
