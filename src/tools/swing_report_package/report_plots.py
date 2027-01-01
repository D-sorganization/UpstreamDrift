"""Advanced swing report plots as SVG, PNG and chart-ready JSON (#18230).

Channels use the names of the report data dictionary. Every plot is first built as
plain data (:func:`build_plots`) and then drawn, so the picture and the JSON hold the
same numbers. A plot whose channels are missing is reported as unavailable.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
from scipy.integrate import cumulative_trapezoid

Array = np.ndarray

#: Colour-blind-checked line colours, used in this fixed order.
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
_INK, _MUTED, _GRID = "#191919", "#666666", "#e4e4e4"
_PARTS = ("Total", "Drift", "Control")
_STYLE = {
    "svg.hashsalt": "swing-report",
    "font.size": 9,
    "text.color": _INK,
    "axes.labelcolor": _MUTED,
    "axes.edgecolor": _GRID,
    "xtick.color": _MUTED,
    "ytick.color": _MUTED,
}


@dataclass(frozen=True)
class PlotData:
    """Channels on one clock; ``labels`` names the second axis of a channel.

    Preconditions: at least two increasing times, one row per time in every channel,
    and a column count that is a multiple of the channel's labels.
    """

    time_s: Array
    channels: dict[str, Array]
    labels: dict[str, tuple[str, ...]] = field(default_factory=dict)
    events: Mapping[str, float] = field(default_factory=dict)
    source_class: Mapping[str, str] = field(default_factory=dict)
    synthetic: bool = False

    def __post_init__(self) -> None:
        if len(self.time_s) < 2 or not np.all(np.diff(self.time_s) > 0):
            raise ValueError("time_s must increase and hold at least two samples")
        for name, values in self.channels.items():
            if len(values) != len(self.time_s):
                raise ValueError(f"{name} must have one row per time")
            if values[0].size % len(self.labels.get(name, ("",))):
                raise ValueError(f"{name} columns do not match its labels")

    def columns(self, name: str) -> Array:
        """``name`` as time by label by axis."""
        shape = (len(self.time_s), len(self.labels.get(name, ("",))), -1)
        return np.asarray(self.channels[name], dtype=float).reshape(shape)

    def single(self, name: str) -> Array:
        """An unlabelled channel as time by axis."""
        return self.columns(name)[:, 0]

    def from_impact(self) -> Array:
        """Time with zero at impact, or the plain clock without that event."""
        return self.time_s - self.events.get("impact", 0.0)


@dataclass(frozen=True)
class Line:
    """One curve; ``colour`` is its place in :data:`COLOURS`."""

    label: str
    x: Array
    y: Array
    colour: int = 0


@dataclass(frozen=True)
class Panel:
    """One set of axes; ``band`` is (x, low, high), ``x_label`` is empty for time."""

    title: str
    units: str
    lines: list[Line]
    band: tuple[Array, Array, Array] | None = None
    x_label: str = ""
    equal: bool = False


@dataclass(frozen=True)
class Plot:
    """A figure of panels, or the reason why there is none."""

    plot_id: str
    title: str
    panels: list[Panel] = field(default_factory=list)
    note: str = ""
    unavailable: str = ""


Built = tuple[list[Panel], str]


def _labelled(data: PlotData, name: str, title: str, units: str) -> tuple[Panel, str]:
    """One line per label; only as many as there are colours, largest peaks first."""
    values = data.columns(name)[..., 0]
    labels = data.labels.get(name, (title,))
    peaks = np.nan_to_num(np.abs(values)).max(axis=0)
    kept = sorted(np.argsort(-peaks, kind="stable")[: len(COLOURS)].tolist())
    x = data.from_impact()
    lines = [Line(labels[k], x, values[:, k], i) for i, k in enumerate(kept)]
    rest = [label for k, label in enumerate(labels) if k not in kept]
    note = f"{title}: smaller and not drawn: {', '.join(rest)}." if rest else ""
    return Panel(title, units, lines), note


def _split(data: PlotData, title: str, units: str, curves: list[Array]) -> Panel:
    """Total, drift and control as three lines."""
    x = data.from_impact()
    lines = [
        Line(part, x, y, i)
        for i, (part, y) in enumerate(zip(_PARTS, curves, strict=True))
    ]
    return Panel(title, units, lines)


def _one(data: PlotData, title: str, units: str, y: Array, label: str = "") -> Panel:
    return Panel(title, units, [Line(label or title, data.from_impact(), y)])


def _sequence(data: PlotData) -> Built:
    name = "segment_speed_deg_s"
    panel, note = _labelled(data, name, "Segment Rotation Speed", "deg/s")
    if not {"top", "impact"} <= set(data.events):
        return [panel], f"{note} Peak order needs the top and impact events.".strip()
    x = data.from_impact()
    window = (x >= data.events["top"] - data.events["impact"]) & (x <= 0.0)
    if not window.any():
        raise ValueError("no samples between top and impact")
    speeds = np.nan_to_num(data.columns(name)[window, :, 0], nan=-np.inf)
    before_ms = 0.0 - 1000.0 * x[window][speeds.argmax(axis=0)].round(6)
    order = np.argsort(-before_ms, kind="stable")
    labels = data.labels.get(name, ("segment",))
    names = ", ".join(labels[k] for k in order)
    times = ", ".join(f"{before_ms[k]:.0f}" for k in order)
    peaks = f"Downswing peak order: {names}, at {times} ms before impact."
    return [panel], f"{peaks} {note}".strip()


def _energy(data: PlotData) -> Built:
    built = [
        _labelled(data, "joint_power_W", "Joint Power", "W"),
        _labelled(data, "energy_flow_W", "Energy Transfer, Proximal to Distal", "W"),
        _labelled(data, "kinetic_energy_J", "Segment Kinetic Energy", "J"),
    ]
    return [panel for panel, _ in built], " ".join(n for _, n in built if n)


def _running(data: PlotData, values: Array) -> Array:
    return np.asarray(cumulative_trapezoid(values, data.time_s, axis=0, initial=0))


def _work(data: PlotData) -> Built:
    velocity = data.single("hands_vel")
    speed = np.linalg.norm(velocity, axis=1)
    names = ("grip_F", "grip_F_ztcf", "grip_F_zvcf")
    power = [np.einsum("ij,ij->i", data.single(n), velocity) for n in names]
    along = [np.divide(p, speed, np.zeros_like(p), where=speed > 0) for p in power]
    panels = [
        _split(data, "Power of the Grip Force", "W", power),
        _split(
            data, "Work from the First Sample", "J", [_running(data, p) for p in power]
        ),
        _split(
            data,
            "Impulse Along the Hand Path",
            "N s",
            [_running(data, a) for a in along],
        ),
    ]
    return (
        panels,
        "Force at the midhands only; the work of the grip couple is not included.",
    )


def _path_forces(data: PlotData) -> Built:
    names = ("path_force_N", "path_force_ztcf_N", "path_force_zvcf_N")
    curves = [data.single(name)[:, 0] for name in names]
    panel = _split(data, "Force Along the Hand Path", "N", curves)
    return [
        panel
    ], "Positive speeds up the hands. Gaps are where the hands barely move."


def _ground(data: PlotData) -> Built:
    force = data.columns("external_F")
    x = data.from_impact()
    labels = data.labels.get("external_F", ("ground",))
    feet = [Line(k, x, force[:, i, 2], i + 1) for i, k in enumerate(labels)]
    vertical = [Line("Total", x, force[..., 2].sum(axis=1)), *feet]
    impulse = _running(data, force.sum(axis=1))
    sums = [Line(k, x, impulse[:, i], i) for i, k in enumerate(("x", "y", "z"))]
    paths = [
        Line(label, data.single(name)[:, 0], data.single(name)[:, 1], i)
        for i, (label, name) in enumerate(
            (("Centre of pressure", "cop_xy_m"), ("Centre of mass", "com_xy_m"))
        )
    ]
    panels = [
        Panel("Vertical Ground Force", "N", vertical),
        Panel("Ground Impulse from the First Sample", "N s", sums),
        Panel(
            "Path over the Ground, Seen from Above",
            "World y (m)",
            paths,
            None,
            "World x (m)",
            True,
        ),
    ]
    return panels, "The vertical impulse includes the support of body weight."


def _drift(data: PlotData) -> Built:
    x = data.from_impact()
    sizes = [
        Line(part, x, np.linalg.norm(data.single(name), axis=1), i)
        for i, (part, name) in enumerate(
            (("Drift", "grip_F_ztcf"), ("Control", "grip_F_zvcf")), start=1
        )
    ]
    ratio = data.single("drift_control_ratio")[:, 0]
    panels = [
        Panel("Grip Force Size", "N", sizes),
        _one(data, "Drift to Control Ratio", "1", ratio),
    ]
    return (
        panels,
        "Drift is the force with applied torques set to zero; control is the rest.",
    )


def _screw(data: PlotData) -> Built:
    up = np.clip(data.single("axis_direction")[:, 2], -1.0, 1.0)
    panels = [
        _one(data, "Closure Rate", "deg/s", data.single("closure_deg_s")[:, 0]),
        _one(data, "Screw Pitch", "m/rad", data.single("screw_pitch_m")[:, 0]),
        _one(
            data,
            "Screw Axis Above Horizontal",
            "deg",
            np.degrees(np.arcsin(up)),
            "Axis tilt",
        ),
    ]
    return panels, "Positive closure rate closes the face."


def _phase(data: PlotData) -> Built:
    panels = []
    for name, title, units in (
        ("x_factor_deg", "X-Factor", "deg"),
        ("sway_m", "Pelvis Sway", "m"),
    ):
        value = data.single(name)[:, 0]
        line = Line(title, value, np.gradient(value, data.time_s))
        label = f"{title} ({units})"
        panels.append(
            Panel(f"{title} Rate Against {title}", f"{units}/s", [line], None, label)
        )
    return panels, "Circles mark the first sample."


class _Unavailable(ValueError):
    """The channels are present but this plot cannot be drawn from them."""


def _reference(data: PlotData) -> Built:
    """Compare scalar angles only when resolved axes and label order agree."""
    spread = {"tour_low_deg", "tour_high_deg"} <= set(data.channels)
    others: tuple[str, ...] = ("tour_mean_deg",)
    if spread:
        others += ("tour_low_deg", "tour_high_deg")
    shape = np.shape(data.channels["swing_deg"])
    swing = data.columns("swing_deg")
    labels = data.labels.get("swing_deg", ("",))
    if swing.shape[2] != 1:
        raise _Unavailable("swing_deg must have one scalar component per angle")
    reference: dict[str, Array] = {}
    for name in others:
        if np.shape(data.channels[name]) != shape:
            raise _Unavailable(f"{name} does not match the shape of swing_deg")
        values = data.columns(name)
        if values.shape != swing.shape:
            raise _Unavailable(f"{name} does not match the resolved axes of swing_deg")
        if data.labels.get(name, ("",)) != labels:
            raise _Unavailable(
                f"{name} does not match the labels and order of swing_deg"
            )
        reference[name] = values
    mean = reference["tour_mean_deg"]
    x = data.from_impact()
    panels = []
    for i, label in enumerate(data.labels.get("swing_deg", ("angle",))):
        lines = [
            Line("This swing", x, swing[:, i, 0]),
            Line("Reference", x, mean[:, i, 0], 1),
        ]
        edges = [reference[f"tour_{k}_deg"][:, i, 0] for k in ("low", "high") if spread]
        band = (x, edges[0], edges[1]) if spread else None
        panels.append(Panel(label.title(), "deg", lines, band))
    missing = "The reference has no spread data, so no band is drawn."
    return panels, "Shaded: reference band." if spread else missing


_CATALOG: tuple[tuple[str, str, Callable[[PlotData], Built], str], ...] = (
    ("kinematic_sequence", "Kinematic Sequence", _sequence, "segment_speed_deg_s"),
    (
        "energy_power",
        "Energy and Power Flow",
        _energy,
        "joint_power_W energy_flow_W kinetic_energy_J",
    ),
    (
        "work_impulse",
        "Work and Impulse Breakdown",
        _work,
        "hands_vel grip_F grip_F_ztcf grip_F_zvcf",
    ),
    (
        "hand_path_forces",
        "Forces Along the Hand Path",
        _path_forces,
        "path_force_N path_force_ztcf_N path_force_zvcf_N",
    ),
    ("ground_reaction", "Ground Reaction", _ground, "external_F cop_xy_m com_xy_m"),
    (
        "drift_control",
        "Drift and Control",
        _drift,
        "grip_F_ztcf grip_F_zvcf drift_control_ratio",
    ),
    (
        "screw_axis",
        "Screw Axis and Closure Rate",
        _screw,
        "closure_deg_s screw_pitch_m axis_direction",
    ),
    ("phase_plots", "Phase Plots", _phase, "x_factor_deg sway_m"),
    (
        "reference_overlay",
        "Comparison with the Reference",
        _reference,
        "swing_deg tour_mean_deg",
    ),
)


def build_plots(data: PlotData) -> list[Plot]:
    """Every catalogue plot in order, drawable or with the reason it is not."""
    plots = []
    for plot_id, title, build, needs in _CATALOG:
        missing = [name for name in needs.split() if name not in data.channels]
        if missing:
            reason = f"Missing channels: {', '.join(missing)}"
            plots.append(Plot(plot_id, title, unavailable=reason))
            continue
        try:
            panels, note = build(data)
        except _Unavailable as reason:
            plots.append(Plot(plot_id, title, unavailable=str(reason)))
            continue
        classes = {data.source_class.get(name, "unstated") for name in needs.split()}
        note = f"{note} Source class: {', '.join(sorted(classes))}.".strip()
        if data.synthetic:
            note = f"Made-up data, not a golfer. {note}"
        plots.append(Plot(plot_id, title, panels, note))
    return plots


def _numbers(values: Array) -> list[float | None]:
    return [float(v) if math.isfinite(v) else None for v in values]


def _document(plot: Plot, events: dict[str, float]) -> dict:
    """The numbers behind ``plot`` for an interactive chart."""
    panels = []
    for panel in plot.panels:
        lines = [
            {
                "label": k.label,
                "colour": COLOURS[k.colour % len(COLOURS)],
                "x": _numbers(k.x),
                "y": _numbers(k.y),
            }
            for k in panel.lines
        ]
        band = panel.band and dict(
            zip(("x", "low", "high"), map(_numbers, panel.band), strict=True)
        )
        panels.append(vars(panel) | {"lines": lines, "band": band})
    return {
        "schema_version": 1,
        "id": plot.plot_id,
        "title": plot.title,
        "note": plot.note,
        "events": events,
        "panels": panels,
    }


def _draw_panel(ax, panel: Panel, events: dict[str, float], x_label: str) -> None:
    if panel.band is not None:
        ax.fill_between(*panel.band, color=COLOURS[1], alpha=0.15, linewidth=0)
    for line in panel.lines:
        colour = COLOURS[line.colour % len(COLOURS)]
        ax.plot(line.x, line.y, color=colour, linewidth=2, label=line.label)
        if panel.x_label:
            ax.plot(line.x[0], line.y[0], "o", color=colour, markersize=7)
    if not panel.x_label:
        ax.set_xlim(panel.lines[0].x[0], panel.lines[0].x[-1])
        for name, at in events.items():
            ax.axvline(at, color=_MUTED, linewidth=0.8, zorder=1.5)
            ax.annotate(
                name.title(),
                (at, 1),
                (0, 3),
                xycoords=("data", "axes fraction"),
                textcoords="offset points",
                ha="center",
                color=_MUTED,
                fontsize=8,
            )
    ax.set_title(panel.title, loc="left", fontsize=10, pad=16)
    ax.set_xlabel(panel.x_label or x_label)
    ax.set_ylabel("" if panel.units == "1" else panel.units)
    if panel.equal:
        ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    if len(panel.lines) > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)


def _draw(plot: Plot, events: dict[str, float], x_label: str) -> Figure:
    rows = len(plot.panels)
    fig = Figure(figsize=(8.0, 2.5 * rows + 1.0), dpi=150, layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(plot.title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    for ax, panel in zip(
        fig.subplots(rows, 1, squeeze=False)[:, 0], plot.panels, strict=True
    ):
        _draw_panel(ax, panel, events, x_label)
    fig.supxlabel(plot.note, x=0.01, ha="left", fontsize=8, color=_MUTED, wrap=True)
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    return fig


def write_plots(data: PlotData, folder: Path) -> Path:
    """Write SVG, PNG and JSON per plot plus ``index.json``; equal data, equal bytes."""
    folder.mkdir(parents=True, exist_ok=True)
    zero = data.events.get("impact", 0.0)
    events = {name: float(at - zero) for name, at in data.events.items()}
    x_label = "Time from impact (s)" if "impact" in data.events else "Time (s)"
    entries = []
    for plot in build_plots(data):
        entry = {"id": plot.plot_id, "title": plot.title, "files": []}
        entries.append(entry)
        if plot.unavailable:
            entry |= {"status": "unavailable", "reason": plot.unavailable}
            continue
        files = [f"{plot.plot_id}.{kind}" for kind in ("svg", "png", "json")]
        with mpl.rc_context(_STYLE):
            fig = _draw(plot, events, x_label)
            fig.savefig(folder / files[0], metadata={"Date": None})
            fig.savefig(folder / files[1], metadata={"Software": None})
        document = _document(plot, events) | {"x_label": x_label}
        (folder / files[2]).write_text(json.dumps(document), encoding="utf-8")
        entry |= {"status": "done", "note": plot.note, "files": files}
    index = folder / "index.json"
    listing = {"schema_version": 1, "plots": entries}
    index.write_text(json.dumps(listing, indent=2), encoding="utf-8")
    return index
