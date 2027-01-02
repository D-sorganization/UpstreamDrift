"""Headless shoulder-plane review from a dynamics NPZ, using shared overlays.

Run as ``python3 -m scripts.render_shoulder_review --help``. Inputs and outputs
may contain private capture data; keep both outside version control.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.shared.python.momentum.overlays import (
    CONNECTOR_PAIRS,
    joint_connectors,
    shoulder_board,
    shoulder_series,
)

JOINT_BODIES = {
    f"{side}_{pair}": f"{prefix}_{body}"
    for side, prefix in (("left", "l"), ("right", "r"))
    for pair, body in (
        ("hips", "thigh"),
        ("knees", "shank"),
        ("shoulders", "upper_arm"),
        ("elbows", "elbow_forearm"),
        ("wrists", "forearm"),
    )
}
# The model's wrist is the hand body origin, downstream of forearm rotation.
JOINT_BODIES.update(left_wrists="hands_grip", right_wrists="r_wrist_link")
STAMP = "PROVISIONAL INERTIA"
COLORS = dict(
    zip(
        CONNECTOR_PAIRS,
        ("#b9a0ff", "#6fd3ee", "#ffd166", "#ff998c", "#91dfb0"),
        strict=True,
    )
)
FloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class ShoulderTrack:
    """Validated world-Z-up joint centres (metres) and time (seconds)."""

    time_s: FloatArray
    joints: Mapping[str, FloatArray]
    events: Mapping[str, int]
    turn_deg: FloatArray
    tilt_deg: FloatArray


def load_track(path: Path) -> ShoulderTrack:
    """Load named anatomical origins; reject invalid arrays before drawing.

    The archive contract is the shared dynamics exporter: ``joint_child``
    identifies the joint's distal body, ``joint_pos`` its world origin. No
    forces, inertias, wrist angles or clubface angles are interpreted here.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            time = np.asarray(data["t"], dtype=float)
            names = [str(name) for name in data["joint_child"]]
            positions = np.asarray(data["joint_pos"], dtype=float)
            event_names = [str(name) for name in data["ev_names"]]
            frames = np.asarray(data["ev_frames"], dtype=float)
    except KeyError as exc:
        raise ValueError(f"missing archive key: {exc.args[0]!r}") from exc
    if (
        time.ndim != 1
        or len(time) < 2
        or not np.isfinite(time).all()
        or not (np.diff(time) > 0).all()
    ):
        raise ValueError(
            "time must be finite, increasing and contain at least two rows"
        )
    if (
        positions.shape != (len(time), len(names), 3)
        or not np.isfinite(positions).all()
        or len(set(names)) != len(names)
    ):
        raise ValueError("joint positions must be finite (rows, unique children, 3)")
    missing = set(JOINT_BODIES.values()) - set(names)
    if missing:
        raise ValueError(f"missing joint bodies: {sorted(missing)}")
    if (
        frames.shape != (len(event_names),)
        or not np.isfinite(frames).all()
        or (frames < 0).any()
        or (frames > len(time) - 1).any()
        or len(set(event_names)) != len(event_names)
    ):
        raise ValueError(
            "event names must be unique with finite frames inside the track"
        )
    joints = {
        key: positions[:, names.index(body)] for key, body in JOINT_BODIES.items()
    }
    series = shoulder_series(joints["left_shoulders"], joints["right_shoulders"])
    # Every board must be defined, including rows between the event stills.
    for row in range(len(time)):
        shoulder_board(
            joints["left_shoulders"][row],
            joints["right_shoulders"][row],
            (joints["left_hips"][row] + joints["right_hips"][row]) / 2,
        )
    return ShoulderTrack(
        time,
        joints,
        dict(zip(event_names, np.rint(frames).astype(int), strict=True)),
        series.turn_deg,
        series.tilt_deg,
    )


@dataclass(frozen=True)
class _Plotting:
    """Matplotlib modules, imported lazily so archive loading stays headless."""

    module: Any
    plt: Any
    style: Any
    poly3d: Any


@dataclass(frozen=True)
class _SheetLayout:
    """Fixed world bounds shared by every event still on both sheets."""

    low: FloatArray
    high: FloatArray
    span: FloatArray
    rows: Mapping[str, int]
    azimuth: float


@dataclass(frozen=True)
class _SheetSpec:
    """One camera sheet to write: destination, view and provenance text."""

    out: Path
    camera: str
    azim: float
    connectors: Sequence[str]
    provenance: str
    label: str


def _select_rows(track: ShoulderTrack) -> dict[str, int]:
    rows = {
        name: track.events[name]
        for name in ("address", "top", "delivery", "impact")
        if name in track.events
    }
    if not rows:
        raise ValueError("need at least one named address/top/delivery/impact event")
    return rows


def _midpoint(track: ShoulderTrack, pair: str, row: int) -> FloatArray:
    return (track.joints[f"left_{pair}"][row] + track.joints[f"right_{pair}"][row]) / 2


def _sheet_layout(track: ShoulderTrack, rows: Mapping[str, int]) -> _SheetLayout:
    cloud = np.concatenate(
        [value[list(rows.values())] for value in track.joints.values()]
    )
    low, high = cloud.min(axis=0) - 0.16, cloud.max(axis=0) + 0.16
    # Derive face-on from address hips toward hands, matching the pose frame.
    address = track.events.get("address", 0)
    forward = _midpoint(track, "wrists", address) - _midpoint(track, "hips", address)
    azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    return _SheetLayout(low, high, high - low, rows, azimuth)


def _draw_body_chain(ax: Any, joints: Mapping[str, FloatArray]) -> None:
    for side in ("left", "right"):
        chain = np.array(
            [
                joints[f"{side}_{p}"]
                for p in ("knees", "hips", "shoulders", "elbows", "wrists")
            ]
        )
        ax.plot(*chain.T, color="#a0b2c2", lw=3, alpha=0.55)


def _draw_shoulder_oval(
    ax: Any, joints: Mapping[str, FloatArray], plotting: _Plotting
) -> None:
    board = shoulder_board(
        joints["left_shoulders"],
        joints["right_shoulders"],
        (joints["left_hips"] + joints["right_hips"]) / 2,
    )
    ax.add_collection3d(
        plotting.poly3d(
            [board.outline],
            facecolor=COLORS["shoulders"],
            edgecolor=COLORS["shoulders"],
            alpha=0.35,
        )
    )
    shoulders = np.array([joints[f"{s}_shoulders"] for s in ("left", "right")])
    ax.scatter(*shoulders.T, s=55, c=COLORS["shoulders"], depthshade=False)
    for side, point in zip(("L", "R"), shoulders, strict=True):
        ax.text(*point, side, fontsize=12, color="#ffffff")


def _draw_event_panel(
    ax: Any,
    track: ShoulderTrack,
    event: str,
    row: int,
    layout: _SheetLayout,
    spec: _SheetSpec,
    plotting: _Plotting,
) -> None:
    joints = {key: value[row] for key, value in track.joints.items()}
    _draw_body_chain(ax, joints)
    for link in joint_connectors(joints, spec.connectors):
        ax.plot(*np.array([link.start, link.end]).T, color=COLORS[link.name], lw=2.4)
    _draw_shoulder_oval(ax, joints, plotting)
    ax.set(
        xlim=(layout.low[0], layout.high[0]),
        ylim=(layout.low[1], layout.high[1]),
        zlim=(layout.low[2], layout.high[2]),
        title=event.title(),
    )
    ax.set_box_aspect(layout.span, zoom=1.3)
    ax.set_proj_type("ortho")
    ax.view_init(elev=12, azim=spec.azim)
    ax.set_axis_off()
    ax.set_facecolor("#111923")


def _draw_trace_panel(
    fig: Any, grid: Any, track: ShoulderTrack, layout: _SheetLayout
) -> None:
    ax = fig.add_subplot(grid[1, :])
    ax.plot(
        track.time_s,
        track.turn_deg,
        color="#ffd166",
        label="Turn from First Frame (deg)",
    )
    ax.plot(
        track.time_s,
        track.tilt_deg,
        color="#6fd3ee",
        label="Left Shoulder Elevation (deg)",
    )
    for row in layout.rows.values():
        ax.axvline(track.time_s[row], color="#ffffff", alpha=0.2, lw=0.7)
    ax.set_facecolor("#111923")
    ax.set_xlabel("Time (s)", fontsize=12)
    ax.set_ylabel("Angle (deg)", fontsize=12)
    ax.legend(loc="upper left", fontsize=12, ncols=2)
    ax.tick_params(labelsize=12)


def _add_sheet_labels(fig: Any, spec: _SheetSpec) -> None:
    camera_title = "Face On" if spec.camera == "face_on" else "Down the Line"
    fig.suptitle(
        f"{spec.label} | Surfing the Shoulders | {camera_title}", fontsize=16, y=0.965
    )
    fig.text(
        0.5, 0.905, STAMP, ha="center", color="#ffd166", fontsize=15, weight="bold"
    )
    fig.text(
        0.5,
        0.855,
        "  /  ".join(name.title() for name in spec.connectors) or "Connectors Off",
        ha="center",
        fontsize=12,
    )
    fig.text(
        0.035,
        0.065,
        spec.provenance + "; Shoulder Plane Inferred from Shoulder Line and Mid-Hips.",
        fontsize=12,
    )
    fig.text(
        0.035,
        0.035,
        "Joint-Centre Study; Nearest-Sample Events; Wrist/Face Angles Unavailable; Dynamics Unqualified.",
        fontsize=12,
    )


def _render_sheet(
    track: ShoulderTrack, layout: _SheetLayout, spec: _SheetSpec, plotting: _Plotting
) -> Path:
    fig = plotting.plt.figure(figsize=(12, 7), dpi=200, facecolor="#111923")
    try:
        grid = fig.add_gridspec(
            2,
            len(layout.rows),
            height_ratios=(3.6, 1),
            left=0.09,
            right=0.98,
            bottom=0.15,
            top=0.82,
            wspace=0.08,
            hspace=0.24,
        )
        for column, (event, row) in enumerate(layout.rows.items()):
            ax = fig.add_subplot(grid[0, column], projection="3d")
            _draw_event_panel(ax, track, event, row, layout, spec, plotting)
        _draw_trace_panel(fig, grid, track, layout)
        _add_sheet_labels(fig, spec)
        path = spec.out / f"shoulders_{spec.camera}.png"
        fig.savefig(path, metadata={"Description": STAMP + "; " + spec.provenance})
        return path
    finally:
        plotting.plt.close(fig)


def _load_plotting() -> _Plotting:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import style as plot_style
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    return _Plotting(matplotlib, plt, plot_style, Poly3DCollection)


def _sheet_specs(
    layout: _SheetLayout,
    out: Path,
    connectors: Sequence[str],
    provenance: str,
    label: str,
) -> tuple[_SheetSpec, _SheetSpec]:
    """Camera specs: face-on at the facing azimuth; down-the-line behind.

    Matplotlib ``azim`` is the camera-position azimuth, while
    ``layout.azimuth`` is the direction the golfer faces. Down-the-line is
    from behind on the trail side (``golf_view_presets.down_the_line``), so
    its camera azimuth is ``layout.azimuth - 90``, not ``+ 90``.
    """
    return (
        _SheetSpec(out, "face_on", layout.azimuth, connectors, provenance, label),
        _SheetSpec(
            out,
            "down_the_line",
            layout.azimuth - 90,
            connectors,
            provenance,
            label,
        ),
    )


def render_review(
    track: ShoulderTrack,
    out: Path,
    label: str,
    *,
    connectors: Sequence[str] = CONNECTOR_PAIRS,
    provenance: str = "Adjusted: Model-Fitted Joint Centres",
) -> list[Path]:
    """Write two stamped 2400x1400 PNGs with fixed bounds across event stills.

    One sheet per camera includes the oval, highlighted shoulders, selected
    bilateral links and turn/tilt traces. Returns the written paths.
    """
    joint_connectors({key: value[0] for key, value in track.joints.items()}, connectors)
    layout = _sheet_layout(track, _select_rows(track))
    out.mkdir(parents=True, exist_ok=True)
    plotting = _load_plotting()
    results = []
    with plotting.module.rc_context():
        plotting.style.use("dark_background")
        for spec in _sheet_specs(layout, out, connectors, provenance, label):
            results.append(_render_sheet(track, layout, spec, plotting))
    return results


def main() -> None:
    """CLI: local input paths are never embedded in the output figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="Golfer")
    parser.add_argument(
        "--connectors", nargs="*", choices=CONNECTOR_PAIRS, default=CONNECTOR_PAIRS
    )
    args = parser.parse_args()
    render_review(
        load_track(args.pose), args.out, args.label, connectors=args.connectors
    )


if __name__ == "__main__":
    main()
