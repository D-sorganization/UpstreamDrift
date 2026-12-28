"""Print only reviewed swing time series, without embedding the source report."""

from __future__ import annotations

from collections.abc import Collection
from io import BytesIO
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .contract import PlotDescriptor, Quantity, SwingReport
from .plot_render import values_plots
from .policy import STATUS_ADVERTISED
from .validator import validate_swing_report

_INK = "midnightblue"
_TEAL = "teal"
_ALERT = "saddlebrown"
_STYLES = (
    (_TEAL, "o", "-"),
    ("chocolate", "s", "--"),
    ("indigo", "^", "-."),
    ("steelblue", "D", ":"),
    ("crimson", "v", "-"),
    ("darkslategray", "P", "--"),
)


def _heading(quantity: Quantity) -> tuple[str, str]:
    """Use fixed captions only. Never print arbitrary labels from a capture."""
    if quantity.status != STATUS_ADVERTISED or not quantity.series:
        raise ValueError("Select an advertised time series")
    first = quantity.series[0]
    if len(quantity.series) > len(_STYLES):
        raise ValueError("The handout supports up to six engine traces per plot")
    if len({s.engine for s in quantity.series}) != len(quantity.series):
        raise ValueError("The handout requires distinct engines per plot")
    for series in quantity.series:
        if series.time_s != first.time_s or series.frame != "world_Zup":
            raise ValueError(
                "Handout traces need matching clocks and a Z-up world frame"
            )
        if series.channel != first.channel or series.units != first.units:
            raise ValueError("Handout traces need the same channel and units")
        if not any(value is not None for value in series.values):
            raise ValueError("An engine has no samples to plot")
    if (
        quantity.quantity_id == "clubhead_speed"
        and first.units == "m/s"
        and first.channel is None
    ):
        return "Clubhead Speed", "Speed (m/s)"
    if (
        quantity.quantity_id == "clubhead_position"
        and first.units == "m"
        and first.channel in ("x", "y", "z")
    ):
        axis = first.channel.upper()
        return f"Clubhead Position  /  {axis}", f"{axis} position (m)"
    raise ValueError("Choose clubhead speed in m/s or a single X, Y or Z position in m")


def _axes(figure: Figure, bottom: float, height: float, label: str) -> Axes:
    axes = figure.add_axes((0.15, bottom, 0.76, height), facecolor="white")
    axes.set_ylabel(label, color=_INK, fontsize=10, labelpad=8)
    axes.set_axisbelow(True)
    axes.grid(axis="y", color="gainsboro", linewidth=0.65)
    axes.spines[:].set_visible(False)
    axes.tick_params(length=0, pad=6, colors="darkslategray", labelsize=9)
    axes.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
    axes.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=2))
    axes.margins(x=0.025, y=0.12)
    return axes


def _plot_traces(axes: Axes, quantity: Quantity, scatter: bool) -> np.ndarray:
    """Retain native samples and isolated points, including on long traces."""
    traces = np.array([s.values for s in quantity.series], dtype=float)
    for i, series in enumerate(quantity.series):
        color, marker, line = _STYLES[i]
        valid = np.flatnonzero(np.isfinite(traces[i]))
        edges = np.flatnonzero(np.diff(valid) > 1)
        markers = np.unique(
            np.r_[
                valid[:: max(1, len(valid) // 18)],
                valid[edges],
                valid[edges + 1],
                valid[-1],
            ]
        )
        axes.plot(
            series.time_s,
            traces[i],
            marker=marker,
            markevery=None if scatter else markers.tolist(),
            linestyle="None" if scatter else line,
            color=color,
            linewidth=1.9,
            markersize=4.5,
            markerfacecolor="white",
            label=series.engine.replace("_", " "),
        )
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        ncol=3,
        frameon=False,
        fontsize=9,
        borderaxespad=0,
        labelcolor=_INK,
    )
    return traces


def _plot_bounds(axes: Axes, quantity: Quantity, traces: np.ndarray) -> bool:
    """Return whether any value falls outside the supplied bounds."""
    uncertainty = quantity.uncertainty
    if uncertainty is None:
        raise ValueError("A lesson plot requires uncertainty bounds")
    blank = ~np.isfinite(traces).any(axis=0)
    low = np.where(blank, np.nan, uncertainty.lower)
    high = np.where(blank, np.nan, uncertainty.upper)
    time = quantity.series[0].time_s
    axes.fill_between(time, low, high, color="aliceblue")
    for data, style, name in ((low, "--", "Lower"), (high, "-", "Upper")):
        axes.plot(
            time,
            data,
            linewidth=1.25,
            color="slategray" if name == "Lower" else _INK,
            linestyle=style,
            marker="." if len(time) <= 40 else None,
            label=name,
        )
    axes.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        fontsize=8,
        labelcolor=_INK,
    )
    return bool(((traces < low) | (traces > high)).any())


def lesson_figure(
    quantity: Quantity, page: int, total: int, *, scatter: bool = False
) -> Figure:
    """One US Letter page for a validated, selected quantity, with no smoothing."""
    title, units = _heading(quantity)
    figure = Figure(figsize=(8.5, 11), facecolor="white")
    figure.text(
        0.08,
        0.936,
        "UPSTREAMDRIFT    /    SWING LESSON",
        color=_TEAL,
        size=10,
        weight="bold",
    )
    figure.text(
        0.92, 0.936, f"{page:02d}    /    {total:02d}", ha="right", size=10, color=_INK
    )
    figure.text(0.08, 0.87, title, size=24, color=_INK, weight="bold")
    figure.text(
        0.08,
        0.834,
        "Simulation time in seconds     /     Z-up world frame     /     Missing samples leave gaps",
        size=9,
        color="darkslategray",
    )
    values = _axes(figure, 0.555, 0.20, units)
    traces = _plot_traces(values, quantity, scatter)
    bounds = _axes(figure, 0.305, 0.115, units)
    outside = _plot_bounds(bounds, quantity, traces)
    bounds.set_xlim(values.get_xlim())
    bounds.set_xlabel("Simulation time (s)", fontsize=10, color=_INK)
    figure.text(
        0.08, 0.473, "Provisional engine spread", color=_INK, size=14, weight="bold"
    )
    figure.text(
        0.08,
        0.451,
        "Reported bounds on a separate scale",
        color="darkslategray",
        size=9,
    )
    note = (
        "Some samples fall outside the supplied bounds. Review the source before coaching."
        if outside
        else "These bounds describe simulation spread. They do not define a target for a golfer."
    )
    figure.text(
        0.08, 0.216, note, size=9, color=_ALERT if outside else _INK, weight="bold"
    )
    figure.text(0.08, 0.158, "Practice cue", size=14, weight="bold", color=_TEAL)
    for y in (0.125, 0.09):
        figure.add_artist(
            Line2D(
                [0.08, 0.92],
                [y, y],
                transform=figure.transFigure,
                color="lightgray",
                linewidth=0.8,
            )
        )
    figure.text(
        0.08,
        0.045,
        "Selected plot only    /    Review the plotted measurements before sharing.",
        size=8,
        color="darkslategray",
    )
    return figure


def _quantity(report: SwingReport, plot: PlotDescriptor) -> Quantity:
    quantity = next(q for q in report.quantities if q.quantity_id == plot.quantity_id)
    if plot.kind not in ("time_series", "scatter") or set(plot.engines) != {
        s.engine for s in quantity.series
    }:
        raise ValueError("Select time series covering the reported engines")
    return quantity


def export_lesson_pdf(report: SwingReport, ids: Collection[str], path: Path) -> int:
    """Create a new file after validating and rendering every requested page."""
    if path.suffix.lower() != ".pdf":
        raise ValueError("Choose a new filename ending in .pdf")
    checked = validate_swing_report(report.to_dict())
    desired = set(ids)
    plots = [
        plot
        for plot in values_plots(checked)
        if plot.is_selectable and plot.plot_id in desired
    ]
    if not desired or len(plots) != len(desired):
        raise ValueError("Only enabled plots may be selected for the handout")
    buffer = BytesIO()
    with PdfPages(
        buffer, metadata={"Title": "Swing Lesson", "CreationDate": None}
    ) as pdf:
        for page, plot in enumerate(plots, start=1):
            pdf.savefig(
                lesson_figure(
                    _quantity(checked, plot),
                    page,
                    len(plots),
                    scatter=plot.kind == "scatter",
                )
            )
    with path.open("xb") as output:
        output.write(buffer.getbuffer())
    return len(plots)
