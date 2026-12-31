"""Dump every stage of a match and classify each large jump (#18308, epic #18307).

A *stage* is one pipeline snapshot (points, raw q, smoothed q, export, render).
Each jump is reported once, at its first stage, with a cause or ``"unknown"``.
One command: ``python -m <this module> manifest.json --out DIR``. The manifest
is ``{"rate_hz", "stages": [{"name", "kind", "file", "key", "channels" or
"channels_key", optional "time_key"}], "context": {name: {"file", "key"}}}``
over ``.npz`` files. Context (optional): ``gap_filled`` (N, markers),
``joint_limits`` (coords, 2), ``ik_condition``, ``grip_gap_m``, ``contact`` (N,).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.contracts import require

KINDS = ("points", "coords", "render")
Context = Mapping[str, np.ndarray]


@dataclass(frozen=True)
class Thresholds:
    local_ratio: float = 8.0  # jerk over the local median jerk
    window: int = 31  # samples of the local median
    points_floor_m: float = 0.02  # third difference, input points
    coords_floor: float = 0.08  # third difference, coordinates (rad or m)
    flip_step: float = 0.5  # one-sample step of a solver branch flip
    dt_tolerance: float = 0.25  # relative deviation from the median time step
    limit_tolerance: float = 0.01
    condition_ratio: float = 100.0
    grip_step_m: float = 0.01
    match_s: float = 0.05  # same event in a later stage


@dataclass(frozen=True)
class Stage:
    name: str
    kind: str
    time_s: np.ndarray
    values: np.ndarray
    channels: tuple[str, ...]

    def __post_init__(self) -> None:
        require(self.kind in KINDS, f"kind must be one of {KINDS}", self.kind)
        n = len(self.time_s)
        require(n >= 4 and self.values.shape[0] == n, "need (N >= 4) matching samples")
        require(self.values.ndim in (2, 3), "values must be (N, C) or (N, C, 3)")
        require(self.values.shape[1] == len(self.channels), "one name per channel")
        steps = np.diff(self.time_s)
        advances = np.all(steps >= 0) and 0 < steps.sum() < np.inf
        require(bool(advances), "time must be finite, advance and not go backwards")


@dataclass(frozen=True)
class StageDump:
    stages: tuple[Stage, ...]
    context: Mapping[str, np.ndarray] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Write every stage and context array to one compressed ``.npz``."""
        arrays: dict[str, Any] = {f"context/{k}": v for k, v in self.context.items()}
        for s in self.stages:
            arrays[f"{s.name}/time_s"] = s.time_s
            arrays[f"{s.name}/values"] = s.values
            arrays[f"{s.name}/channels"] = np.array(s.channels)
        np.savez_compressed(path, **arrays)


@dataclass(frozen=True)
class Jump:
    stage: str
    channel: str
    time_s: float
    magnitude: float
    cause: str
    seen_in: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Event:
    channel: int
    first: int  # sample window of the jump, inclusive
    last: int
    sample: int
    magnitude: float


def _median_step(t: np.ndarray) -> float:
    steps = np.diff(t)
    return float(np.median(steps[steps > 0]))


def _third_difference(stage: Stage) -> np.ndarray:
    """(N - 3, C) norm of the divided third difference, scaled to one sample."""
    x = stage.values.reshape(len(stage.time_s), len(stage.channels), -1)
    t = stage.time_s
    h = _median_step(t)
    d = x.astype(float)
    for order in (1, 2, 3):
        span = (t[order:] - t[:-order]) / order
        d = np.diff(d, axis=0) / np.where(span > 0, span, h)[:, None, None]
    return np.nan_to_num(np.linalg.norm(d, axis=2) * h**3)


def _value_events(stage: Stage, limits: Thresholds) -> list[_Event]:
    jerk = _third_difference(stage)
    floor = limits.points_floor_m if stage.values.ndim == 3 else limits.coords_floor
    half = limits.window // 2
    padded = np.pad(jerk, ((half, half), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1, axis=0)
    flagged = jerk > limits.local_ratio * np.median(windows, axis=-1) + floor
    x = stage.values.reshape(len(stage.time_s), len(stage.channels), -1)
    events = []
    for c in range(len(stage.channels)):
        hits = np.flatnonzero(flagged[:, c])
        if not hits.size:
            continue
        for group in np.split(hits, np.flatnonzero(np.diff(hits) > 3) + 1):
            first, last = int(group[0]), int(group[-1]) + 3
            bend = np.linalg.norm(np.diff(x[first : last + 1, c], 2, axis=0), axis=1)
            sample = first + 1 + int(np.argmax(np.nan_to_num(bend)))
            events.append(_Event(c, first, last, sample, float(jerk[group, c].max())))
    return events


def _clock_events(stage: Stage, limits: Thresholds) -> list[_Event]:
    if stage.kind == "render":
        return []
    ratio = np.diff(stage.time_s) / _median_step(stage.time_s)
    bad = np.flatnonzero(np.abs(ratio - 1.0) > limits.dt_tolerance)
    return [_Event(-1, int(i), int(i) + 1, int(i) + 1, float(ratio[i])) for i in bad]


def _is_swap(stage: Stage, event: _Event) -> bool:
    name = stage.channels[event.channel]
    for side, mirror in (("left_", "right_"), ("right_", "left_")):
        partner = name.replace(side, mirror, 1)
        if name.startswith(side) and partner in stage.channels:
            x = stage.values
            p = stage.channels.index(partner)
            for s in range(max(event.first, 2), event.last + 1):
                own = 2 * x[s - 1, event.channel] - x[s - 2, event.channel]
                theirs = 2 * x[s - 1, p] - x[s - 2, p]
                here = x[s, event.channel]
                if np.linalg.norm(here - theirs) < 0.5 * np.linalg.norm(here - own):
                    return True
    return False


def _points_cause(stage: Stage, event: _Event, context: Context) -> str:
    filled = context.get("gap_filled")
    if filled is not None and len(filled) == len(stage.time_s):
        if filled[event.first : event.last + 1, event.channel].any():
            return "gap_fill"
    return "left_right_swap" if _is_swap(stage, event) else "keypoint_noise"


def _coords_cause(
    stage: Stage, event: _Event, context: Context, limits: Thresholds
) -> str:
    n = len(stage.time_s)
    window = slice(max(event.first - 1, 0), min(event.last + 2, n))
    x = stage.values[window, event.channel]
    step = float(np.nanmax(np.abs(np.diff(x))))
    if step > 1.75 * np.pi:
        return "branch_flip_or_wrap"
    bounds = context.get("joint_limits")
    if bounds is not None and len(bounds) == len(stage.channels):
        low, high = bounds[event.channel]
        tol = limits.limit_tolerance
        if np.any(x <= low + tol) or np.any(x >= high - tol):
            return "joint_limit"
    series = {k: v for k, v in context.items() if v.ndim == 1 and len(v) == n}
    if "contact" in series and np.ptp(series["contact"][window]) > 0:
        return "contact_switch"
    if "grip_gap_m" in series:
        gap = series["grip_gap_m"]
        if gap[window].max() - np.median(gap) > limits.grip_step_m:
            return "grip_closure"
    if "ik_condition" in series:
        cond = series["ik_condition"]
        if cond[window].max() > limits.condition_ratio * np.median(cond):
            return "ik_conditioning"
    return "branch_flip_or_wrap" if step >= limits.flip_step else "unknown"


def _cause(stage: Stage, event: _Event, context: Context, limits: Thresholds) -> str:
    if stage.kind == "render":
        return "render_interpolation"
    steps = np.diff(stage.time_s[event.first : event.last + 1])
    off = np.abs(steps / _median_step(stage.time_s) - 1.0)
    if event.channel < 0 or np.any(off > limits.dt_tolerance):
        return "time_base"
    if stage.kind == "points":
        return _points_cause(stage, event, context)
    return _coords_cause(stage, event, context, limits)


def classify_jumps(
    dump: StageDump, limits: Thresholds | None = None
) -> tuple[Jump, ...]:
    """Every large jump, once, at its first stage, with a cause or ``unknown``.

    A later-stage jump within ``match_s`` of an earlier one is the same jump
    (recorded in ``seen_in``). Between two stages with the same channel names
    the channel must match too; points to coordinates match on time alone.
    """
    limits = limits or Thresholds()
    jumps: list[Jump] = []
    names = {s.name: s.channels for s in dump.stages}
    for stage in dump.stages:
        found: list[Jump] = []
        for event in _clock_events(stage, limits) + _value_events(stage, limits):
            when = float(stage.time_s[event.sample])
            channel = "time" if event.channel < 0 else stage.channels[event.channel]
            earlier = [
                i
                for i, j in enumerate(jumps)
                if abs(j.time_s - when) <= limits.match_s
                and (names[j.stage] != stage.channels or j.channel in (channel, "time"))
            ]
            for i in earlier:
                if stage.name not in jumps[i].seen_in:
                    seen = (*jumps[i].seen_in, stage.name)
                    jumps[i] = replace(jumps[i], seen_in=seen)
            if not earlier:
                cause = _cause(stage, event, dump.context, limits)
                found.append(Jump(stage.name, channel, when, event.magnitude, cause))
        jumps.extend(found)
    return tuple(jumps)


def load_manifest(path: Path) -> StageDump:
    """Build a :class:`StageDump` from a manifest (see the module docstring)."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    root = Path(path).parent

    def array(entry: Mapping[str, Any], key: str) -> np.ndarray:
        with np.load(root / entry["file"], allow_pickle=False) as data:
            return np.asarray(data[entry[key]])

    timed = all("time_key" in e for e in manifest["stages"])
    rate = manifest.get("rate_hz")
    number = isinstance(rate, (int, float)) and not isinstance(rate, bool)
    require(timed or (number and 0 < rate < np.inf), "rate_hz must be > 0", rate)
    stages = []
    for e in manifest["stages"]:
        x = array(e, "key")
        t = array(e, "time_key") if "time_key" in e else np.arange(len(x)) / rate
        names = array(e, "channels_key") if "channels_key" in e else e["channels"]
        stages.append(Stage(e["name"], e["kind"], t, x, tuple(map(str, names))))
    context = {k: array(v, "key") for k, v in manifest.get("context", {}).items()}
    return StageDump(tuple(stages), context)


def main(argv: Sequence[str] | None = None) -> int:
    """Write ``stages.npz`` and ``jumps.json`` for one manifest; return 0."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    dump = load_manifest(args.manifest)
    jumps = classify_jumps(dump)
    args.out.mkdir(parents=True, exist_ok=True)
    dump.save(args.out / "stages.npz")
    names = [s.name for s in dump.stages]
    report = {"stages": names, "jumps": [asdict(j) for j in jumps]}
    (args.out / "jumps.json").write_text(json.dumps(report, indent=1), "utf-8")
    for (stage, cause), n in sorted(Counter((j.stage, j.cause) for j in jumps).items()):
        sys.stdout.write(f"{stage:12s} {cause:22s} {n}\n")
    sys.stdout.write(f"{len(jumps)} jumps -> {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
