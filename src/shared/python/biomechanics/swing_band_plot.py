"""Portable Bokeh report for a pointwise swing distribution and reference."""

from __future__ import annotations

from html import escape
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .golf_trajectory import Array
from .swing_band import SwingBand

_PLAYER = "#087463"
_SHADE = "#9ce0ce"
_REFERENCE = "#a24710"
_INK = "#192e42"


def _breaks(time: Array) -> NDArray[np.int64]:
    """Locate skipped reference intervals larger than 1.5 typical sample periods."""
    steps = np.diff(time)
    return np.flatnonzero(steps > 1.5 * np.median(steps)) + 1


def _regions(time: Array) -> tuple[Array, Array]:
    """Use midpoints for hit testing and leave skipped intervals uncovered."""
    half = float(np.median(np.diff(time))) / 2
    mid = time[:-1] + np.diff(time) / 2
    left = np.r_[time[0] - half, mid]
    right = np.r_[mid, time[-1] + half]
    gaps = _breaks(time)
    left[gaps] = time[gaps] - half
    right[gaps - 1] = time[gaps - 1] + half
    return left, right


def band_patches(band: SwingBand) -> tuple[list[list[float]], list[list[float]]]:
    """Build separate polygons for contiguous runs of supported quartiles."""
    xs: list[list[float]] = []
    ys: list[list[float]] = []
    valid = np.flatnonzero(np.isfinite(band.median))
    cuts = (np.diff(valid) > 1) | np.isin(valid[1:], _breaks(band.time_ms))
    for group in np.split(valid, np.flatnonzero(cuts) + 1):
        if not group.size:
            continue
        t = band.time_ms[group].tolist()
        xs.append(t + t[::-1])
        ys.append(band.lower[group].tolist() + band.upper[group].tolist()[::-1])
    return xs, ys


def _decorate(plot: Any) -> None:
    """Use the same event origin and readable axis contrast on both panels."""
    from bokeh.models.annotations.geometry import Span

    plot.add_layout(
        Span(location=0, dimension="height", line_color=_INK, line_dash="dotted")
    )
    plot.min_border_left = 62
    plot.min_border_right = 14
    plot.grid.grid_line_color = "#e2e9ef"
    plot.axis.axis_label_text_font_style = "normal"
    plot.axis.axis_label_text_color = _INK
    plot.axis.major_label_text_color = _INK
    plot.outline_line_color = None
    plot.toolbar.logo = None


def _draw_series(plot: Any, band: SwingBand) -> None:
    """Draw quartiles and both traces without bridging unsupported samples."""
    t = band.time_ms
    xs, ys = band_patches(band)
    gaps = _breaks(t)
    plot.patches(
        xs,
        ys,
        fill_color=_SHADE,
        fill_alpha=0.64,
        line_alpha=0,
        legend_label="Middle 50%",
    )
    for values, color, label, dash in (
        (band.median, _PLAYER, "Median", "solid"),
        (band.reference, _REFERENCE, "Reference", "dashed"),
    ):
        # NaN breaks lines. Markers also make a single supported sample visible.
        plot.line(
            np.insert(t, gaps, np.nan),
            np.insert(values, gaps, np.nan),
            line_width=2.5,
            line_color=color,
            line_dash=dash,
            legend_label=label,
        )
        plot.scatter(t, values, color=color, size=3, legend_label=label)
    plot.legend.orientation = "horizontal"
    plot.legend.click_policy = "hide"
    plot.legend.label_text_font_size = "11px"
    plot.legend.spacing = 5
    plot.legend.glyph_width = 14
    plot.legend[0].update(padding=3)
    plot.add_layout(plot.legend[0], "above")


def _link_coverage(plot: Any, counts: Any, band: SwingBand) -> None:
    """Share inspection regions and tooltips with the contributing-swing bars."""
    from bokeh.models import ColumnDataSource, HoverTool, SingleIntervalTicker
    from bokeh.models.annotations.geometry import Span

    t = band.time_ms
    counts.yaxis.ticker = SingleIntervalTicker(interval=max(1, np.ceil(band.size / 6)))
    left, right = _regions(t)
    source = ColumnDataSource(
        {
            "time": t,
            "left": left,
            "right": right,
            "anchor": np.where(
                np.isfinite(band.reference), band.reference, band.median
            ),
            "reference": band.reference,
            "median": band.median,
            "lower": band.lower,
            "upper": band.upper,
            "count": band.count,
            "skew": band.max_skew_ms,
            "color": np.where(
                band.count >= band.min_count, _PLAYER, "#728397"
            ).tolist(),
        }
    )
    bars = counts.quad(
        left="left",
        right="right",
        bottom=0,
        top="count",
        color="color",
        source=source,
    )
    counts.add_layout(
        Span(
            location=band.min_count,
            dimension="width",
            line_dash="dashed",
            line_color=_INK,
        )
    )
    points = plot.quad(
        left="left",
        right="right",
        top="anchor",
        bottom="anchor",
        alpha=0,
        source=source,
    )
    tips = [
        ("Offset", "@time{0.00} ms"),
        ("Reference", "@reference{0.0000}"),
        ("Median", "@median{0.0000}"),
        ("Middle 50%", "@lower{0.0000} to @upper{0.0000}"),
        ("Swings", "@count"),
        ("Max Time Difference", "@skew{0.00} ms"),
    ]
    for chart, glyph in ((plot, points), (counts, bars)):
        chart.add_tools(HoverTool(renderers=[glyph], tooltips=tips, mode="vline"))


def _charts(band: SwingBand) -> tuple[Any, Any]:
    """Link the source-unit plot to a contribution strip without a live server."""
    from bokeh.models import Range1d
    from bokeh.plotting import figure

    t = band.time_ms
    x_range = Range1d(float(t[0]), float(t[-1]))
    x_range.update(bounds=(float(t[0]), float(t[-1])))

    def panel(**settings: Any) -> figure:
        """Apply shared sizing and horizontal navigation to Bokeh's dynamic options."""
        chart = figure(sizing_mode="stretch_width", x_range=x_range, **settings)
        _decorate(chart)
        return chart

    unit = "Unitless" if band.unit == "1" else band.unit
    plot = panel(
        height=345,
        active_scroll=None,
        toolbar_location="above",
        tools="xpan,xwheel_zoom,xbox_zoom,reset,save",
        y_axis_label=unit,
    )
    counts = panel(
        height=145,
        y_range=(0, band.size + 0.5),
        toolbar_location=None,
        tools="",
        x_axis_label="Milliseconds From Event",
        y_axis_label="Swings",
    )
    _draw_series(plot, band)
    _link_coverage(plot, counts, band)
    return plot, counts


def band_html(
    band: SwingBand,
    *,
    reference_label: str = "Reference",
    note: str = "",
) -> str:
    """Create a standalone, interactive HTML report with no external data fetches."""
    from bokeh.embed import file_html
    from bokeh.layouts import column
    from bokeh.models.widgets.markups import Div
    from bokeh.resources import INLINE

    plot, counts = _charts(band)
    status = (
        ""
        if np.isfinite(band.median).any()
        else "No sample meets the coverage requirement."
    )

    def block(text: str) -> Div:
        return Div(
            text=f'<div style="font:15px/1.5 system-ui;color:{_INK};overflow-wrap:anywhere">{text}</div>',
            sizing_mode="stretch_width",
        )

    title = block(
        f'<strong style="color:{_PLAYER}">Swing Repeatability · {band.size} Attempts</strong>'
        f'<h1 style="font:600 26px/1.2 system-ui;margin:6px 0">{escape(band.label)}</h1>'
        f"Event · {escape(band.event.replace('_', ' ').title())} &nbsp; | &nbsp; Reference · {escape(reference_label)}"
        f"<br>{escape(note)} <strong>{status}</strong>"
    )
    coverage = block(
        f"<strong>Contributing Swings</strong> · At least {band.min_count} of {band.size} required"
    )
    frames = " · ".join(dict.fromkeys((band.frame, band.world_frame)))
    foot = block(
        f"{escape(band.definition)}<br>Frame · {escape(frames)}"
        "<p>Click a legend item to show or hide it. Hover for values. Use the toolbar to zoom or reset.</p>"
        "<p>The shaded band contains the middle half of the player values at each time. "
        "Only the nearest observation within half a typical sample interval contributes. "
        "Coverage can change across the swing. A reference is excluded from these statistics.</p>"
    )
    layout = column(
        title,
        plot,
        coverage,
        counts,
        foot,
        sizing_mode="stretch_width",
        max_width=1100,
        margin=14,
    )
    return file_html(layout, INLINE, title="Swing Repeatability")
