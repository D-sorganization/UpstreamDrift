"""Score a precommitted kinematics-only run against two declared CSV exports."""

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .alignment import PlateTimeAlignment
from .contracts import finite_non_negative, finite_positive, finite_real
from .placement import PlatePlacement

Array = NDArray[np.float64]
PLATE = {"time": "s", "fx": "N", "fy": "N", "fz": "N", "x": "m", "y": "m", "mz": "N*m"}
SHOT = {
    "club": "m/s",
    "path": "deg",
    "face": "deg",
    "attack": "deg",
    "ball": "m/s",
    "launch": "deg",
    "spin": "rpm",
    "carry": "m",
}
LIMITS = {
    "force_pct_bw": 10,
    "cop_mm": 20,
    "free_nm": 5,
    "peak_ms": 20,
    "club": 2,
    "path": 2,
    "face": 2,
    "attack": 2,
    "ball": 3,
    "launch": 2,
    "spin": 400,
    "carry": 10,
}
GRID = np.arange(-50, 21) / 100


def _read(
    path: Path, units: dict[str, str], names: dict[str, str], swing: str
) -> Array:
    """Require a bijective mapping, including the pairing key, before parsing."""
    if names.keys() - {"id", *units} or not all(
        isinstance(n, str) and n.strip() and "[" not in n and "]" not in n
        for n in names.values()
    ):
        raise ValueError("Invalid column declaration")
    headers = [names.get("id", "id")] + [
        f"{names.get(k, k)} [{unit}]" for k, unit in units.items()
    ]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        actual = next(reader, [])
        if len(set(headers)) != len(headers) or sorted(actual) != sorted(headers):
            raise ValueError("Missing, duplicate or unknown columns or units")
        key, *order = [actual.index(h) for h in headers]
        rows = []
        for row in reader:
            if len(row) != len(headers) or row[key] != swing:
                raise ValueError("Wrong swing or malformed row")
            rows.append([float(row[i]) for i in order])
    data = np.asarray(rows, dtype=float)
    if not rows or not np.isfinite(data).all():
        raise ValueError("Expected finite observations")
    return data


def _sample(data: Array, impact: float) -> Array:
    """Sample continuous loaded net traces without bridging holes or extrapolating."""
    if (
        data.ndim != 2
        or data.shape[1] != 7
        or len(data) < 2
        or not np.isfinite(data).all()
    ):
        raise ValueError("Expected finite seven-column trace")
    times = data[:, 0] - impact
    gaps = np.diff(times)
    if (
        gaps.min() <= 0
        or gaps.max() > 0.010000001
        or times[0] > GRID[0] + 1e-9
        or times[-1] < GRID[-1] - 1e-9
    ):
        raise ValueError(
            "Require increasing 100 Hz or faster coverage of scoring window"
        )
    if np.any(data[:, 3] < 0) or np.any(
        data[(times >= -0.51) & (times <= 0.21), 3] < 20
    ):
        raise ValueError("Expected continuously loaded net plate during scoring")
    return np.column_stack([np.interp(GRID, times, c) for c in data[:, 1:].T])


def _rms(delta: Array) -> float:
    return float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))


def _plate_errors(
    model: Array, observed: Array, run: dict[str, Any]
) -> dict[str, float]:
    placement = PlatePlacement.from_yaw(
        finite_real(run["yaw_rad"], "yaw_rad"), origin_m=run["origin_m"]
    )
    weight = finite_positive(run["weight_n"], "weight_n")
    force = observed[:, :3] @ placement.rotation.T
    cop = placement.to_world(observed[:, 3:5])[:, :2]
    return {
        "force_pct_bw": 100 * _rms(model[:, :3] - force) / weight,
        "cop_mm": 1000 * _rms(model[:, 3:5] - cop),
        "free_nm": _rms(model[:, 5:] - observed[:, 5:]),
        "peak_ms": 10 * abs(int(model[:, 2].argmax()) - int(force[:, 2].argmax())),
    }


def score(
    capture: Path, plate: Path, shot: Path, frozen: Path, digest: str
) -> dict[str, Any]:
    """Check the external freeze receipt and capture binding before opening exports."""
    raw = frozen.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Frozen run changed")
    run = json.loads(raw)
    with capture.open("rb") as stream:
        capture_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    if capture_hash != run["capture_sha256"]:
        raise ValueError("Capture mismatch")
    swing = run["swing"]
    if (
        not isinstance(swing, str)
        or not swing.strip()
        or run["fit"] != "kinematics_only"
        or not isinstance(run["calibration"], list)
        or swing in run["calibration"]
    ):
        raise ValueError("Require held-out kinematics-only swing")
    t, st = run["capture_impact"]
    p, sp = run["plate_impact"]
    alignment = PlateTimeAlignment(
        finite_real(t, "capture") - finite_real(p, "plate"),
        math.hypot(
            finite_non_negative(st, "capture sigma"),
            finite_non_negative(sp, "plate sigma"),
        ),
        "shot_impact",
        "Independent impact markers",
    )
    model = _sample(np.asarray(run["model"], dtype=float), t)
    prediction = np.asarray(run["shot"], dtype=float)
    if prediction.shape != (len(SHOT),) or not np.isfinite(prediction).all():
        raise ValueError("Expected one finite prediction per launch channel")
    observed = _read(plate, PLATE, run["plate_columns"], swing)
    measured = _read(shot, SHOT, run["shot_columns"], swing)
    if len(measured) != 1:
        raise ValueError("Expected exactly one shot")
    errors = _plate_errors(model, _sample(observed, alignment.trial_time(t)), run)
    errors.update(zip(SHOT, map(float, abs(prediction - measured[0])), strict=True))
    if not all(map(math.isfinite, errors.values())):
        raise ValueError("Invalid residual")
    return {
        "frozen_sha256": digest,
        "offset_s": alignment.offset_s,
        "sigma_s": alignment.sigma_offset_s,
        "errors": errors,
        "limits": LIMITS,
        "passed": all(errors[k] <= limit for k, limit in LIMITS.items()),
    }


def main(argv: list[str] | None = None) -> None:
    """Print a local JSON comparison without paths or subject identifiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("capture", "plate", "shot", "frozen"):
        parser.add_argument(field, type=Path)
    parser.add_argument("digest")
    json.dump(score(**vars(parser.parse_args(argv))), sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
