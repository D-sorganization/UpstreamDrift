"""Serial, accuracy-matched M1 timing experiment. Inertia unqualified."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from hashlib import sha256
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns
from typing import Any

import numpy as np

from .matched import MatchedModel
from .pin_reference import PinModel
from .projection import Array
from .synthetic import example, extract
from .workload import (
    AMPLITUDES_NM,
    DELTA_NM,
    DURATION_S,
    INITIAL,
    M1,
    Engine,
    analytic_gradient,
    gradient,
    reference,
    rollout,
)

ANGLE_LIMIT = 1e-5
RATE_LIMIT = 1e-4
GRADIENT_LIMIT = 1e-7


def distribution(times_ms: Sequence[float]) -> dict[str, float]:
    """Return linear-interpolated median and p99 of positive wall times in ms."""
    a = np.asarray(times_ms, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("Expected positive finite timing samples in ms")
    median, p99 = np.percentile(a, (50, 99), method="linear")
    return {"median_ms": float(median), "p99_ms": float(p99)}


def _time_ms(operation: Callable[[], Array]) -> float:
    start = perf_counter_ns()
    operation()
    return (perf_counter_ns() - start) / 1e6


def _gradient(engine: Engine, steps: int) -> Array:
    if isinstance(engine, PinModel):
        return analytic_gradient(engine, steps)
    return gradient(engine, steps)


def _accuracy(
    engine: Engine, steps: int, target: Array, expected: Array
) -> dict[str, Any]:
    error = np.abs(rollout(engine, steps) - target)
    angle = float(error[:, :2].max())
    rate = float(error[:, 2:].max())
    if angle > ANGLE_LIMIT or rate > RATE_LIMIT:
        raise ValueError(f"Trajectory accuracy exceeded: {angle} rad, {rate} rad/s")
    result = _gradient(engine, steps)
    if (
        not np.isfinite(result).all()
        or np.max(np.abs(result - expected)) > GRADIENT_LIMIT
    ):
        raise ValueError(
            "Gradient accuracy exceeded relative to MuJoCo finite differences"
        )
    return {
        "max_angle_error_rad": angle,
        "max_rate_error_rad_s": rate,
        "gradient_rad_per_nm": result.tolist(),
        "gradient_method": "RNEA tangent"
        if isinstance(engine, PinModel)
        else "central differences",
        "setup_ms": [],
        "compile_ms": [],
        "warmup_ms": [],
        "swing": {"samples_ms": []},
        "gradient": {"samples_ms": []},
    }


def _sample(
    build: dict[str, Callable[[], Engine]],
    rows: dict[str, dict[str, Any]],
    steps: int,
    repeats: int,
    run: int,
) -> None:
    operations: list[tuple[str, Callable[[], Array], Callable[[], Array]]] = []
    for name, factory in build.items():
        start = perf_counter_ns()
        engine = factory()
        elapsed = perf_counter_ns() - start
        compile_ns = engine.compile_ns if isinstance(engine, MatchedModel) else 0
        row = rows[name]
        row["compile_ms"].append(compile_ns / 1e6)
        row["setup_ms"].append((elapsed - compile_ns) / 1e6)
        swing = partial(rollout, engine, steps)
        sensitivity = partial(_gradient, engine, steps)
        row["warmup_ms"].append(
            {"swing": _time_ms(swing), "gradient": _time_ms(sensitivity)}
        )
        operations.append((name, swing, sensitivity))
        for key in ("swing", "gradient"):
            row[key]["samples_ms"].append([])

    for i in range(repeats):
        # Cycle the starting engine and alternate operation order to spread
        # clock drift and scheduler effects across all participants.
        offset = (i + run) % len(operations)
        for name, forward, derivative in operations[offset:] + operations[:offset]:
            pair = [("swing", forward), ("gradient", derivative)]
            for key, fn in pair if (i + run) % 2 else reversed(pair):
                rows[name][key]["samples_ms"][-1].append(_time_ms(fn))


def _platform(include_pin: bool) -> dict[str, Any]:
    versions = {name: version(name) for name in ("numpy", "scipy", "mujoco")}
    if include_pin:
        versions["pinocchio"] = import_module("pinocchio").__version__
    cpu = platform.processor() or platform.machine()
    proc = Path("/proc/cpuinfo")
    if proc.is_file():
        cpu = next(
            (
                line.partition(":")[2].strip()
                for line in proc.read_text(encoding="utf-8").splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    return {
        "cpu": cpu,
        "os": platform.system(),
        "python": platform.python_version(),
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "versions": versions,
        "threads": {
            k: os.getenv(k)
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


def benchmark(
    *, repeats: int = 30, runs: int = 4, steps: int = 96, include_pin: bool = False
) -> dict[str, Any]:
    """Time full swings and gradients after meeting a common accuracy budget.

    Returns raw run-by-repeat milliseconds, pooled and per-run percentiles,
    model construction costs and accuracy evidence. No speed target is assumed.
    """
    if any(type(v) is not int or v < 1 for v in (repeats, runs, steps)):
        raise ValueError("Expected positive integer counts")
    start = perf_counter_ns()
    reduced = extract(*example())
    extraction_ms = (perf_counter_ns() - start) / 1e6
    p = reduced.parameters
    build: dict[str, Callable[[], Engine]] = {
        "m1": lambda: M1(p),
        "mujoco": lambda: MatchedModel(p),
    }
    if include_pin:
        build["pinocchio"] = lambda: PinModel(p)
    mj = MatchedModel(p)
    target = reference(mj, steps)
    expected = gradient(mj, steps)
    rows = {
        name: _accuracy(factory(), steps, target, expected)
        for name, factory in build.items()
    }
    for run in range(runs):
        _sample(build, rows, steps, repeats, run)
    for row in rows.values():
        for key in ("swing", "gradient"):
            stats = row[key]
            batches = stats["samples_ms"]
            stats.update(distribution([x for batch in batches for x in batch]))
            stats["by_run"] = [distribution(batch) for batch in batches]
    return {
        "schema": "upstreamdrift/m1/benchmark/1",
        "inertia_status": "inertia unqualified",
        "platform": _platform(include_pin),
        "export_sha256": sha256(reduced.to_json().encode()).hexdigest(),
        "extraction_ms": extraction_ms,
        "workload": {
            "duration_s": DURATION_S,
            "initial_rad_rad_s": INITIAL,
            "amplitudes_nm": AMPLITUDES_NM,
            "delta_nm": DELTA_NM,
            "steps": steps,
            "repeats": repeats,
            "runs": runs,
            "max_angle_rad": ANGLE_LIMIT,
            "max_rate_rad_s": RATE_LIMIT,
            "gradient_tolerance_rad_per_nm": GRADIENT_LIMIT,
        },
        "engines": rows,
    }


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-pin", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(
            benchmark(include_pin=args.include_pin),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
