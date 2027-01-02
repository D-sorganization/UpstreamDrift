"""Animation of a forward demo against its reference, with its limits stated."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.motion_matching.forward_demo import ForwardRun, club_paths
from src.shared.python.motion_matching.same_input.bundle import InputBundle
from src.shared.python.motion_matching.shooting_audit import plant

COLOURS = {"reference": "#b0b0b0", "baseline": "#257de0", "intervention": "#f47230"}
LIMITS_TEXT = (
    "Integrated from joint torques with feedback; no kinematic replay, no pelvis "
    "actuator, no ball.\nTorque limits are population values (* assumed), not this "
    "golfer's. Ground forces are unverified.\nLeast-effort torques: one of many sets "
    "the closed arm loop allows. Joint ranges are reported, not enforced."
)
FRAMES = 90
JOINTS_SHOWN = 8


def _figures(bundle: InputBundle, states: Any) -> np.ndarray:
    """Limb segments ``(state, segment, end, xyz)`` in metres, club included."""
    sim = plant(bundle)
    model, data = sim.adapter.model, sim.adapter.data
    parents = np.asarray(model.body_parentid)
    child = np.flatnonzero(parents > 0)
    frames = []
    for q in states:
        poses = sim.frame_poses(q)
        ends = np.stack([data.xpos[parents[child]], data.xpos[child]], axis=1)
        club = [[poses["Grip"][:3, 3], poses["Clubhead"][:3, 3]]]
        frames.append(np.concatenate([ends, club]))
    return np.array(frames)


def write_video(
    path: Path,
    runs: Mapping[str, ForwardRun],
    rows: Mapping[str, Mapping[str, Any]],
    bundle: InputBundle,
    note: str,
) -> Path:
    """Write a slow-motion GIF of ``runs`` over the bundle target; return ``path``.

    ``rows`` holds the metrics of each run. A run that diverged stops moving at
    its last computed state and its error curve ends there.
    """
    if not runs or runs.keys() != rows.keys() or bundle.target_q is None:
        raise ValueError("Video needs matching runs and metrics and a target")
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    steps = max(run.expected for run in runs.values())
    target = np.asarray(bundle.target_q[: steps + 1], dtype=float)
    shown = np.unique(np.linspace(0, steps, FRAMES).astype(int))
    motions = {"reference": _figures(bundle, target[shown])}
    fig = Figure(figsize=(11, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.15, 1))
    cells = (grid[:, 0], grid[0, 1], grid[1, 1])
    stage, curve, bars = (fig.add_subplot(cell) for cell in cells)
    worst = sorted(
        next(iter(runs.values())).joints,
        key=lambda j: (
            -max(r["joints"][j]["peak_use_of_population_limit"] for r in rows.values())
        ),
    )[:JOINTS_SHOWN]
    for k, (name, run) in enumerate(runs.items()):
        motions[name] = _figures(bundle, run.q[np.minimum(shown, len(run.q) - 1)])
        path_m, goal = club_paths(run, bundle)
        gap = 100 * np.linalg.norm(path_m - goal, axis=1)
        clock = np.arange(len(gap)) * bundle.dt_s
        curve.plot(clock, gap, color=COLOURS[name], lw=2, label=name)
        table = rows[name]["joints"]
        use = [table[j]["peak_use_of_population_limit"] for j in worst]
        bars.barh(np.arange(len(worst)) + 0.38 * k, use, 0.34, color=COLOURS[name])
    table = next(iter(rows.values()))["joints"]
    labels = [j + " *" * bool(table[j]["torque_limit_assumed"]) for j in worst]
    bars.set_yticks(np.arange(len(worst)) + 0.19, labels)
    bars.invert_yaxis()
    bars.axvline(1, color="#666666", lw=1)
    bars.set_title("Peak Torque / Population Limit", loc="left")
    curve.set_title("Clubhead Distance from Reference (cm)", loc="left")
    curve.set_xlabel("seconds from the start")
    for axis in (curve, bars):
        axis.spines[["top", "right"]].set_visible(False)
    cursor = curve.axvline(0, color="#666666", lw=1)
    stage.set_title(note, loc="left", fontsize=9)
    stage.set_xlabel(LIMITS_TEXT, loc="left", fontsize=7)
    lines = {
        name: LineCollection([], colors=COLOURS[name], label=name, lw=6 - 3 * bool(k))
        for k, name in enumerate(motions)
    }
    for line in lines.values():
        stage.add_collection(line)
    stage.legend(loc="upper left", frameon=False)
    club = motions["reference"][:, -1, 1, :2]
    axes = [int(np.argmax(np.ptp(club, axis=0))), 2]  # the widest club sweep
    points = np.concatenate([m.reshape(-1, 3) for m in motions.values()])[:, axes]
    low, high = points.min(axis=0) - 0.1, points.max(axis=0) + 0.1
    stage.set(xlim=(low[0], high[0]), ylim=(low[1], high[1] + 0.3))
    stage.set_aspect("equal")
    stage.set_xticks([])
    stage.set_yticks([])

    def draw(k: int) -> list[Any]:
        for name, line in lines.items():
            line.set_segments(list(motions[name][k][:, :, axes]))
        cursor.set_xdata([shown[k] * bundle.dt_s] * 2)
        return [*lines.values(), cursor]

    FuncAnimation(fig, draw, frames=len(shown)).save(path, PillowWriter(fps=15))
    return path
