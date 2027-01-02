"""Headless shoulder-plane review from a dynamics NPZ, using shared overlays.

Run as ``python3 -m scripts.render_shoulder_review --help``. Inputs and outputs
may contain private capture data; keep both outside version control.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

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
    with np.load(path, allow_pickle=False) as data:
        time = np.asarray(data["t"], dtype=float)
        names = [str(name) for name in data["joint_child"]]
        positions = np.asarray(data["joint_pos"], dtype=float)
        event_names = [str(name) for name in data["ev_names"]]
        frames = np.asarray(data["ev_frames"], dtype=float)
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
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import style as plot_style
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    joint_connectors({key: value[0] for key, value in track.joints.items()}, connectors)
    rows = {
        name: track.events[name]
        for name in ("address", "top", "delivery", "impact")
        if name in track.events
    }
    if not rows:
        raise ValueError("need at least one named address/top/delivery/impact event")
    cloud = np.concatenate(
        [value[list(rows.values())] for value in track.joints.values()]
    )
    low, high = cloud.min(axis=0) - 0.16, cloud.max(axis=0) + 0.16
    span = high - low
    out.mkdir(parents=True, exist_ok=True)
    results = []
    # Derive face-on from address hips toward hands, matching the pose frame.
    address = track.events.get("address", 0)

    def mid(pair: str) -> FloatArray:
        return (
            track.joints[f"left_{pair}"][address]
            + track.joints[f"right_{pair}"][address]
        ) / 2

    forward = mid("wrists") - mid("hips")
    azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    with matplotlib.rc_context():
        plot_style.use("dark_background")
        for camera, azim in (("face_on", azimuth), ("down_the_line", azimuth + 90)):
            fig = plt.figure(figsize=(12, 7), dpi=200, facecolor="#111923")
            try:
                grid = fig.add_gridspec(
                    2,
                    len(rows),
                    height_ratios=(3.6, 1),
                    left=0.09,
                    right=0.98,
                    bottom=0.15,
                    top=0.82,
                    wspace=0.08,
                    hspace=0.24,
                )
                for column, (event, row) in enumerate(rows.items()):
                    ax = fig.add_subplot(grid[0, column], projection="3d")
                    joints = {key: value[row] for key, value in track.joints.items()}
                    # Body chains keep the shoulder emphasis unobscured.
                    for side in ("left", "right"):
                        chain = np.array(
                            [
                                joints[f"{side}_{p}"]
                                for p in (
                                    "knees",
                                    "hips",
                                    "shoulders",
                                    "elbows",
                                    "wrists",
                                )
                            ]
                        )
                        ax.plot(*chain.T, color="#a0b2c2", lw=3, alpha=0.55)
                    for link in joint_connectors(joints, connectors):
                        ax.plot(
                            *np.array([link.start, link.end]).T,
                            color=COLORS[link.name],
                            lw=2.4,
                        )
                    board = shoulder_board(
                        joints["left_shoulders"],
                        joints["right_shoulders"],
                        (joints["left_hips"] + joints["right_hips"]) / 2,
                    )
                    ax.add_collection3d(
                        Poly3DCollection(
                            [board.outline],
                            facecolor=COLORS["shoulders"],
                            edgecolor=COLORS["shoulders"],
                            alpha=0.35,
                        )
                    )
                    shoulders = np.array(
                        [joints[f"{s}_shoulders"] for s in ("left", "right")]
                    )
                    ax.scatter(
                        *shoulders.T, s=55, c=COLORS["shoulders"], depthshade=False
                    )
                    for side, point in zip(("L", "R"), shoulders, strict=True):
                        ax.text(*point, side, fontsize=12, color="#ffffff")
                    ax.set(
                        xlim=(low[0], high[0]),
                        ylim=(low[1], high[1]),
                        zlim=(low[2], high[2]),
                        title=event.title(),
                    )
                    ax.set_box_aspect(span, zoom=1.3)
                    ax.set_proj_type("ortho")
                    ax.view_init(elev=12, azim=azim)
                    ax.set_axis_off()
                    ax.set_facecolor("#111923")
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
                for row in rows.values():
                    ax.axvline(track.time_s[row], color="#ffffff", alpha=0.2, lw=0.7)
                ax.set_facecolor("#111923")
                ax.set_xlabel("Time (s)", fontsize=12)
                ax.set_ylabel("Angle (deg)", fontsize=12)
                ax.legend(loc="upper left", fontsize=12, ncols=2)
                ax.tick_params(labelsize=12)
                fig.suptitle(
                    f"{label} | Surfing the Shoulders | "
                    + ("Face On" if camera == "face_on" else "Down the Line"),
                    fontsize=16,
                    y=0.965,
                )
                fig.text(
                    0.5,
                    0.905,
                    STAMP,
                    ha="center",
                    color="#ffd166",
                    fontsize=15,
                    weight="bold",
                )
                fig.text(
                    0.5,
                    0.855,
                    "  /  ".join(name.title() for name in connectors)
                    or "Connectors Off",
                    ha="center",
                    fontsize=12,
                )
                fig.text(
                    0.035,
                    0.065,
                    provenance
                    + "; Shoulder Plane Inferred from Shoulder Line and Mid-Hips.",
                    fontsize=12,
                )
                fig.text(
                    0.035,
                    0.035,
                    "Joint-Centre Study; Nearest-Sample Events; Wrist/Face Angles Unavailable; Dynamics Unqualified.",
                    fontsize=12,
                )
                path = out / f"shoulders_{camera}.png"
                fig.savefig(path, metadata={"Description": STAMP + "; " + provenance})
                results.append(path)
            finally:
                plt.close(fig)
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
