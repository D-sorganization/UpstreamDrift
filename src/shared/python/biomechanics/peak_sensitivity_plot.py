"""Print-ready peak sensitivity timelines and speed profiles in source units."""

from __future__ import annotations

from textwrap import shorten, wrap

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .peak_sensitivity import Peak, PeakChannel, PeakStudy

_INK = "#152e45"
_SUB = "#476077"
_GRID = "#d8e4eb"
_STYLES = (
    ("#415976", "o", "-"),
    ("#007967", "s", "--"),
    ("#b44b10", "^", "-."),
    ("#7956a8", "D", ":"),
)


def _title(width: float) -> str:
    """Label a centered average by its full duration."""
    return f"{width:g} ms" if width else "Raw"


def _readout(peak: Peak) -> str:
    """Do not report a single time for a plateau or a missing signal."""
    if peak.first_ms is None:
        return "—"
    if peak.ties > 1:
        return "Tie"
    value = f"{peak.first_ms:+.1f}" if peak.first_ms else "0.0"
    return value + (" Edge" if peak.boundary else "")


def _name(channel: PeakChannel) -> str:
    """Fit a channel label into a two-line margin, keeping the source unchanged."""
    label = (
        shorten(channel.label, width=35, placeholder="…")
        if len(channel.label) > 35 and " " in channel.label
        else channel.label
    )
    lines = wrap(label, width=19)
    return "\n".join(lines[:2]) + ("…" if len(lines) > 2 else "")


def _panel(fig: Figure, study: PeakStudy, bottom: float, height: float) -> Axes:
    """Share the same physical time scale, grid and zero across all panels."""
    sheet = fig.get_figheight()
    ax = fig.add_axes((0.204, bottom / sheet, 0.503, height / sheet))
    ax.set_xlim(float(study.time_ms[0]), float(study.time_ms[-1]))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=_GRID, linewidth=0.65)
    ax.axvline(0.0, color=_INK, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
    ax.tick_params(axis="both", length=0, labelsize=9, colors=_SUB, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def _timeline(fig: Figure, study: PeakStudy, top: float) -> None:
    """Align each channel's processing choices on adjacent, unshifted clock rows."""
    n = len(study.channels)
    height = n * 0.52
    ax = _panel(fig, study, top - height, height)
    ax.set_yticks([])
    ax.set_ylim(n - 0.5, -0.5)
    count = len(study.widths_ms)
    offsets = (np.arange(count) - (count - 1) / 2) * 0.64 / count
    cols = 1.02 + (np.arange(count) + 0.5) * 0.55 / count
    for j, width in enumerate(study.widths_ms):
        color, marker, _ = _STYLES[j]
        x = cols[j]
        ax.text(
            x,
            -0.76,
            _title(width),
            color=color,
            ha="center",
            va="center",
            size=9,
            weight="bold",
            transform=ax.get_yaxis_transform(),
        )
        ax.plot(
            x,
            -0.535,
            marker=marker,
            ms=4,
            color=color,
            clip_on=False,
            transform=ax.get_yaxis_transform(),
        )
    ax.text(
        0,
        -0.76,
        "Time of maximum  ·  ms",
        color=_SUB,
        size=10,
        weight="bold",
        transform=ax.get_yaxis_transform(),
    )
    for i, channel in enumerate(study.channels):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f1f6fa", zorder=0)
        ax.text(
            -0.035,
            i,
            _name(channel),
            ha="right",
            va="center",
            size=10,
            color=_INK,
            weight="bold",
            parse_math=False,
            transform=ax.get_yaxis_transform(),
        )
        for j, trace in enumerate(channel.traces):
            color, marker, _ = _STYLES[j]
            peak = trace.peak
            ax.text(
                cols[j],
                i,
                _readout(peak),
                color=color,
                size=8 if count == 4 else 9,
                va="center",
                ha="center",
                transform=ax.get_yaxis_transform(),
            )
            if peak.first_ms is not None and peak.ties == 1:
                ax.plot(
                    peak.first_ms,
                    i + offsets[j],
                    linestyle="none",
                    marker=marker,
                    markersize=6,
                    markeredgecolor=color,
                    markerfacecolor="white" if peak.boundary else color,
                    clip_on=False,
                )


def _detail(
    fig: Figure, study: PeakStudy, channel: PeakChannel, bottom: float, last: bool
) -> None:
    """Plot measured sample times and exact maxima without crossing data gaps."""
    ax = _panel(fig, study, bottom, 0.89)
    ax.text(
        -0.1,
        0.64,
        _name(channel),
        ha="right",
        va="center",
        size=9,
        color=_INK,
        weight="bold",
        parse_math=False,
        transform=ax.transAxes,
    )
    ax.text(
        -0.1,
        0.17,
        study.unit,
        ha="right",
        va="center",
        size=9,
        color=_SUB,
        transform=ax.transAxes,
    )
    peak = max((trace.peak.value or 0.0 for trace in channel.traces), default=0.0)
    ax.set_ylim(0, 1.1 * (peak or 1.0))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.grid(axis="y", linewidth=0.5, color=_GRID)
    ax.tick_params(labelbottom=last)
    if last:
        ax.set_xlabel("Time from event (ms)", size=10, color=_SUB)
    gaps = np.asarray(study.breaks, dtype=int)
    x = np.insert(study.time_ms, gaps, np.nan)
    for j, trace in enumerate(channel.traces):
        color, marker, style = _STYLES[j]
        line_label = _title(trace.width_ms)
        ax.plot(
            x,
            np.insert(trace.values, gaps, np.nan),
            color=color,
            linestyle=style,
            lw=1.35,
            label=line_label,
            marker=".",
            markersize=1.4,
        )
        pick = trace.peak
        if pick.value is not None:
            mask = np.isclose(trace.values, pick.value, atol=0.0, rtol=1e-10)
            ax.plot(
                study.time_ms[mask],
                trace.values[mask],
                linestyle="none",
                marker=marker,
                ms=5,
                mec=color,
                mfc="white" if pick.boundary else color,
                clip_on=False,
            )
        y = 0.5 + (len(channel.traces) - 1 - 2 * j) * 0.116
        ax.plot(
            [1.055, 1.16],
            [y, y],
            color=color,
            ls=style,
            lw=1.7,
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.text(
            1.19,
            y,
            line_label,
            va="center",
            color=color,
            fontsize=9,
            transform=ax.transAxes,
        )
        value = "—" if pick.value is None else f"{pick.value:.3g}"
        ax.text(
            1.535,
            y,
            value,
            ha="right",
            va="center",
            color=color,
            fontsize=10,
            weight="bold",
            transform=ax.transAxes,
        )


def plot_peak_sensitivity(
    study: PeakStudy, *, title: str = "Peak Timing", note: str = ""
) -> Figure:
    """Create a Matplotlib figure with up to three smoothing choices plus raw.

    Use separate panels for channels at different speed scales. No pyplot,
    window, network, filesystem or global style changes are required.
    """
    if not study.channels or not 1 <= len(study.widths_ms) <= len(_STYLES):
        raise ValueError("Plot at least one channel and up to three centered averages")
    n = len(study.channels)
    titles = wrap(title, width=34) or ["Peak Timing"]
    anchor = study.event.replace("_", " ").title()
    captions = wrap(
        f"Zero marks {anchor}. Each average stays on the same event clock.", width=84
    )
    footer = wrap(
        note
        or "Averages use centered windows. Differences show sensitivity to processing. Each speed panel has its own scale.",
        width=96,
    )
    header_extra = 0.36 * (len(titles) - 1) + 0.20 * (len(captions) - 1)
    footer_extra = 0.18 * (len(footer) - 1)
    height = 3.12 + 1.66 * n + header_extra + footer_extra
    fig = Figure(figsize=(10.8, height), facecolor="white", dpi=120)
    fig.text(
        0.042,
        1 - 0.25 / height,
        "SWING ANALYSIS     /     SPEED MAGNITUDE",
        size=9,
        weight="bold",
        color=_STYLES[1][0],
    )
    fig.text(
        0.04,
        1 - (0.59 + 0.36 * (len(titles) - 1)) / height,
        "\n".join(titles),
        size=19,
        weight="bold",
        color=_INK,
        parse_math=False,
    )
    fig.text(
        0.042,
        1 - (0.84 + header_extra) / height,
        "\n".join(captions),
        size=10,
        color=_SUB,
        parse_math=False,
    )
    top = height - 1.32 - header_extra
    _timeline(fig, study, top)
    top -= n * 0.52 + 0.61
    fig.text(
        0.042,
        (top + 0.14) / height,
        "Speed profiles",
        size=11,
        weight="bold",
        color=_INK,
    )
    fig.text(
        0.738,
        (top + 0.14) / height,
        f"Maximum  ·  {study.unit}",
        size=10,
        weight="bold",
        color=_SUB,
    )
    for i, channel in enumerate(study.channels):
        _detail(fig, study, channel, top - 0.89 - 1.14 * i, i == n - 1)
    fig.text(
        0.042,
        (0.40 + footer_extra) / height,
        "Edge marks a limit of available data. Tie marks equal maxima. A dash means no supported positive peak.",
        size=9,
        color=_SUB,
    )
    fig.text(
        0.042,
        0.2 / height,
        "\n".join(footer),
        size=9,
        color=_SUB,
        parse_math=False,
    )
    return fig
