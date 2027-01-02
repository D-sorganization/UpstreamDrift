"""Headless shoulder-plane review from a dynamics NPZ, using shared overlays.

Run as ``python3 -m scripts.render_shoulder_review --help``. Inputs and outputs
may contain private capture data; keep both outside version control. The CLI
also prints a local shoulder-openness check at impact (#18572); its numbers
belong in the terminal, never in issues or pull requests.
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
from src.tools.swing_report_package.metric_flags import (
    Finding,
    MetricValue,
    check_metrics,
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
#: Cited tour reference for the impact shoulder-to-hip separation (Meister et al.
#: 2011, Table 3 hard swings, ten male professionals, own 5-iron): 33 +/- 6 deg.
TOUR_REFERENCE_METRIC = "x_factor_impact"
TOUR_REFERENCE_CLUB = "5-iron"
#: Fixed world-framing pad around the event joint cloud, in metres. It also
#: clears the translucent oval, which reaches 0.247 shoulder widths past the
#: shoulder centres for shoulders up to about half a metre apart.
_FRAME_PAD_M = 0.13
#: 3D box zoom: larger event stills that stay inside the panel cell, so no
#: joint or oval vertex is clipped in either camera.
_PANEL_ZOOM = 1.27
_FIGSIZE_IN = (12.0, 7.0)
_DPI = 200
_TITLE_Y = 0.988
_STAMP_Y = 0.921
_CONNECTORS_Y = 0.882
_PROVENANCE_Y = 0.080
_CAVEAT_Y = 0.034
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
    low = cloud.min(axis=0) - _FRAME_PAD_M
    high = cloud.max(axis=0) + _FRAME_PAD_M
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
    ax.set_box_aspect(layout.span, zoom=_PANEL_ZOOM)
    ax.set_proj_type("ortho")
    ax.view_init(elev=12, azim=spec.azim)
    ax.set_axis_off()
    ax.set_facecolor("#111923")


def _event_line_labels(rows: Mapping[str, int]) -> list[tuple[int, str]]:
    """``(frame row, label)`` per trace event line; coincident events share one."""
    grouped: dict[int, list[str]] = {}
    for name, row in rows.items():
        grouped.setdefault(row, []).append(name.title())
    return [(row, " / ".join(names)) for row, names in grouped.items()]


def _draw_trace_panel(ax: Any, track: ShoulderTrack, layout: _SheetLayout) -> None:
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
    for row, label in _event_line_labels(layout.rows):
        ax.axvline(track.time_s[row], color="#ffffff", alpha=0.2, lw=0.7)
        ax.annotate(
            label,
            xy=(track.time_s[row], 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            va="center",
            rotation=90,
            rotation_mode="anchor",
            fontsize=10,
            color="#d6e0ea",
        )
    ax.set_facecolor("#111923")
    ax.set_xlabel("Time (s)", fontsize=12, labelpad=6)
    ax.set_ylabel("Angle (deg)", fontsize=12)
    ax.legend(loc="upper left", fontsize=12, ncols=2)
    ax.tick_params(labelsize=12)


def _add_sheet_labels(fig: Any, spec: _SheetSpec) -> None:
    camera_title = "Face On" if spec.camera == "face_on" else "Down the Line"
    title = fig.suptitle(
        f"{spec.label} | Surfing the Shoulders | {camera_title}",
        fontsize=16,
        y=_TITLE_Y,
    )
    title.set_gid("title")
    stamp = fig.text(
        0.5, _STAMP_Y, STAMP, ha="center", color="#ffd166", fontsize=15, weight="bold"
    )
    stamp.set_gid("stamp")
    connectors = fig.text(
        0.5,
        _CONNECTORS_Y,
        "  /  ".join(name.title() for name in spec.connectors) or "Connectors Off",
        ha="center",
        fontsize=12,
    )
    connectors.set_gid("connectors")
    provenance = fig.text(
        0.035,
        _PROVENANCE_Y,
        spec.provenance + "; Shoulder Plane Inferred from Shoulder Line and Mid-Hips.",
        fontsize=12,
    )
    provenance.set_gid("provenance-footer")
    caveat = fig.text(
        0.035,
        _CAVEAT_Y,
        "Joint-Centre Study; Nearest-Sample Events; Wrist/Face Angles Unavailable; Dynamics Unqualified.",
        fontsize=12,
    )
    caveat.set_gid("caveat-footer")


def _build_sheet(
    track: ShoulderTrack, layout: _SheetLayout, spec: _SheetSpec, plotting: _Plotting
) -> Any:
    """Build the event and trace sheet figure; the caller saves and closes it."""
    fig = plotting.plt.figure(figsize=_FIGSIZE_IN, dpi=_DPI, facecolor="#111923")
    events = fig.add_gridspec(
        1,
        len(layout.rows),
        left=0.004,
        right=0.996,
        bottom=0.39,
        top=0.84,
        wspace=0.0,
    )
    trace = fig.add_gridspec(1, 1, left=0.072, right=0.992, bottom=0.185, top=0.305)
    for column, (event, row) in enumerate(layout.rows.items()):
        ax = fig.add_subplot(events[0, column], projection="3d")
        _draw_event_panel(ax, track, event, row, layout, spec, plotting)
    _draw_trace_panel(fig.add_subplot(trace[0, 0]), track, layout)
    _add_sheet_labels(fig, spec)
    return fig


def _render_sheet(
    track: ShoulderTrack, layout: _SheetLayout, spec: _SheetSpec, plotting: _Plotting
) -> Path:
    fig = _build_sheet(track, layout, spec, plotting)
    try:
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


@dataclass(frozen=True)
class ShoulderOpenness:
    """Horizontal shoulder and hip line openness at impact, in degrees.

    Turns are relative to the first frame in the spec frame (world Z up, golfer
    faces -X, target line -Y, anatomical left toward -Y), so positive is open
    toward the target for a right-handed golfer. ``separation_deg`` is the
    absolute shoulder-to-hip angle: the line convention behind the cited
    X-factor at impact.
    """

    shoulder_deg: float
    hip_deg: float
    separation_deg: float


@dataclass(frozen=True)
class ShoulderOpennessCheck:
    """Openness at impact beside its comparison with the cited tour range."""

    openness: ShoulderOpenness
    finding: Finding


def shoulder_openness_at_impact(track: ShoulderTrack) -> ShoulderOpenness:
    """Shoulder and hip openness at the impact event, relative to frame 0.

    Raises ValueError when the track has no ``impact`` event or its hip line
    is degenerate. This reads fitted joint centres; a near-square shoulder line
    is a data question, never a renderer defect.
    """
    if "impact" not in track.events:
        raise ValueError("shoulder openness check needs an impact event")
    row = track.events["impact"]
    shoulder = float(track.turn_deg[row])
    try:
        hips = shoulder_series(track.joints["left_hips"], track.joints["right_hips"])
    except ValueError as exc:
        raise ValueError(f"hip line unavailable for the openness check: {exc}") from exc
    hip = float(hips.turn_deg[row])
    return ShoulderOpenness(shoulder, hip, abs(shoulder - hip))


def check_shoulder_openness(
    track: ShoulderTrack, club: str = TOUR_REFERENCE_CLUB
) -> ShoulderOpennessCheck:
    """Compare the impact shoulder-to-hip separation with the cited tour range.

    The ``x_factor_impact`` row (Meister et al. 2011, 5-iron, ten male
    professionals, hard swings) lives in the swing report package's reference
    table. A club without its own row reports ``no_reference`` rather than
    borrowing the 5-iron range. This checks the fit's data against published
    tour ranges; it does not change what the sheets draw.
    """
    openness = shoulder_openness_at_impact(track)
    finding = check_metrics(
        [MetricValue(TOUR_REFERENCE_METRIC, openness.separation_deg, "deg")], club
    )[0]
    return ShoulderOpennessCheck(openness, finding)


def _print_openness_check(check: ShoulderOpennessCheck) -> None:
    """Print the local check; keep its private measurements out of Git."""
    values, finding = check.openness, check.finding
    print(
        "Shoulder openness at impact (first frame = 0 deg, positive = open): "
        f"shoulders {values.shoulder_deg:+.1f} deg, hips {values.hip_deg:+.1f} deg, "
        f"separation {values.separation_deg:.1f} deg"
    )
    print(
        f"Cited tour range, {finding.metric}: {finding.status.value} - {finding.detail}"
    )


def main() -> None:
    """CLI: local input paths are never embedded in the output figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="Golfer")
    parser.add_argument(
        "--connectors", nargs="*", choices=CONNECTOR_PAIRS, default=CONNECTOR_PAIRS
    )
    parser.add_argument(
        "--club",
        default=TOUR_REFERENCE_CLUB,
        help=(
            "Club for the cited impact range; only clubs in reference_ranges.csv "
            f"have one (currently {TOUR_REFERENCE_CLUB})."
        ),
    )
    args = parser.parse_args()
    track = load_track(args.pose)
    check = (
        check_shoulder_openness(track, args.club) if "impact" in track.events else None
    )
    render_review(track, args.out, args.label, connectors=args.connectors)
    if check is None:
        print("Shoulder openness at impact: unavailable (no impact event).")
    else:
        _print_openness_check(check)


if __name__ == "__main__":
    main()
