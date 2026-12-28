"""Print paired marker-line separations with their reference differences."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from .separation_report import SeparationReport, SeparationRow

_INK = "#16334a"
_MUTED = "#465f76"
_TRUNK = "#00766d"
_SHOULDER = "#aa4910"
_ROW = 0.39
_WIDTH = 12.2


def _degrees(value: float | None, *, signed: bool = False) -> str:
    """Present angles at one decimal, avoiding negative zero."""
    if value is None:
        return "—"
    value = round(value, 1) or 0.0
    return (f"{value:+.1f}°" if signed and value else f"{value:.1f}°").replace("-", "−")


def _write(
    fig: Figure,
    x: float,
    y: float,
    message: str,
    *,
    size: float = 10,
    colour: str = _INK,
    bold: bool = False,
    right: bool = False,
) -> None:
    """Place plain text by normalized width and vertical inches from the top."""
    fig.text(
        x,
        1 - y / fig.get_figheight(),
        message,
        ha="right" if right else "left",
        va="center",
        fontsize=size,
        color=colour,
        fontweight="bold" if bold else "normal",
        fontfamily="DejaVu Sans",
        parse_math=False,
    )


def _heading(fig: Figure, report: SeparationReport, page: int, total: int) -> None:
    """Keep the event and paired support visible on every page."""
    _write(
        fig,
        0.035,
        0.32,
        "SWING REVIEW    /    PROJECTED TURN",
        colour=_TRUNK,
        bold=True,
        size=9,
    )
    _write(
        fig,
        0.965,
        0.32,
        f"{page:02d}   /   {total:02d}",
        right=True,
        colour=_MUTED,
        size=9,
    )
    event = "Impact estimate" if report.event == "impact" else report.event.title()
    _write(
        fig,
        0.035,
        0.78,
        f"Separation from the pelvis   /   {event}",
        size=20,
        bold=True,
    )
    _write(
        fig,
        0.035,
        1.17,
        "Each row uses the same swing and event. Changing the upper marker line changes the angle.",
        colour=_MUTED,
    )
    _write(fig, 0.035, 1.61, "●  Upper trunk", colour=_TRUNK, bold=True)
    _write(fig, 0.203, 1.61, "▲  Shoulder girdle", colour=_SHOULDER, bold=True)
    _write(
        fig,
        0.965,
        1.61,
        "Right columns show differences from the reference in degrees.",
        right=True,
        colour=_MUTED,
        size=9,
    )
    for x, label in (
        (0.68, "Trunk"),
        (0.77, "Shoulders"),
        (0.868, "Δ trunk"),
        (0.965, "Δ shoulders"),
    ):
        _write(fig, x, 2.06, label, right=True, size=9, bold=True)
    _write(fig, 0.035, 2.06, "Recording", bold=True, size=9)
    _write(fig, 0.239, 2.06, "Horizontal separation (°)", bold=True, size=9)


def _limits(report: SeparationReport) -> tuple[float, float]:
    """Use a consistent axis across all pages, including a wholly unavailable report."""
    values = [
        v
        for r in (report.reference, *report.players)
        for v in (r.trunk_deg, r.shoulder_deg)
        if v is not None
    ]
    if not values:
        return (-5.0, 5.0)
    margin = max(3.0, 0.08 * (max(values) - min(values)))
    return min(values) - margin, max(values) + margin


def _plot_area(fig: Figure, count: int, xlimits: tuple[float, float]) -> Axes:
    """Allocate the paired-dot chart between recording names and the numeric table."""
    h = fig.get_figheight()
    base = 1 - (2.24 + count * _ROW) / h
    ax = fig.add_axes((0.239, base, 0.355, count * _ROW / h))
    ax.set_facecolor("none")
    ax.set_xlim(*xlimits)
    ax.set_ylim(count - 0.5, -0.5)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, min_n_ticks=3))
    ax.tick_params(axis="x", colors=_MUTED, labelsize=9, length=0, pad=8)
    ax.grid(axis="x", color="#cbd8e1", linewidth=0.65)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def _draw_row(
    fig: Figure, ax: Axes, row: SeparationRow, idx: int, ordinal: int
) -> None:
    """Keep unavailable and incompatible values separate from measured zero."""
    h = fig.get_figheight()
    top = 2.24 + idx * _ROW
    centre = top + _ROW / 2
    if not idx or idx % 2 == 0:
        fig.add_artist(
            Rectangle(
                (0.026, 1 - (top + _ROW) / h),
                0.948,
                _ROW / h,
                transform=fig.transFigure,
                color="#e1f3ef" if not idx else "#f2f6fa",
                zorder=-1,
            )
        )
    prefix = "R" if not idx else f"{ordinal:02d}"
    name = row.name if len(row.name) <= 14 else row.name[:13] + "…"
    suffix = " *" if row.filled_marker_frames else ""
    _write(fig, 0.035, centre, prefix, size=8, bold=True, colour=_MUTED)
    _write(fig, 0.071, centre, name + suffix, size=9, bold=not idx)
    x, y = row.trunk_deg, row.shoulder_deg
    offset = 0.0
    if x is not None and y is not None:
        # Separate overlapping glyphs vertically. Never jitter displayed angles.
        low, high = ax.get_xlim()
        if abs(x - y) * ax.get_position().width * _WIDTH * 72 < 9 * (high - low):
            offset = 0.18
        ax.plot([x, y], [idx - offset, idx + offset], lw=1.7, color="#7c94a4")
    for value, position, marker, colour in (
        (x, idx - offset, "o", _TRUNK),
        (y, idx + offset, "^", _SHOULDER),
    ):
        if value is not None:
            ax.plot(
                value,
                position,
                marker=marker,
                color=colour,
                markersize=8,
                markeredgecolor="white",
                markeredgewidth=0.75,
            )
    _write(fig, 0.68, centre, _degrees(x), colour=_TRUNK, right=True, bold=True)
    _write(fig, 0.77, centre, _degrees(y), colour=_SHOULDER, right=True, bold=True)
    if idx:
        for pos, value, note in (
            (0.868, row.trunk_delta_deg, row.trunk_note),
            (0.965, row.shoulder_delta_deg, row.shoulder_note),
        ):
            text = (
                "Mismatch"
                if note == "Landmark mismatch"
                else _degrees(value, signed=True)
            )
            _write(
                fig, pos, centre, text, right=True, size=9, bold=row.reversed_direction
            )


def _summary(fig: Figure, report: SeparationReport) -> None:
    """Report matched medians and the paired method difference without assigning a score."""
    y = fig.get_figheight() - 1.48
    count = report.paired_count
    _write(
        fig,
        0.035,
        y,
        f"Paired swings   {count} of {len(report.players)}",
        bold=True,
        size=12,
    )
    _write(
        fig,
        0.965,
        y,
        f"Opposite signs at displayed precision   {report.reversals} of {count}",
        bold=True,
        right=True,
        size=10,
    )
    medians = (
        f"Median trunk  {_degrees(report.median_trunk_deg)}       "
        f"Median shoulders  {_degrees(report.median_shoulder_deg)}       "
        f"Median within-swing difference (shoulders − trunk)  {_degrees(report.median_method_difference_deg, signed=True)}"
    )
    _write(fig, 0.035, y + 0.34, medians)
    _write(
        fig,
        0.035,
        y + 0.74,
        "R = reference. Only complete, matching pairs enter the medians. Bold differences point in opposite directions.",
        size=9,
        colour=_MUTED,
    )
    _write(
        fig,
        0.035,
        y + 1.02,
        "—  Unavailable or no reference difference. Mismatch = Landmark mismatch. *  The source trial includes filled marker frames.",
        size=9,
        colour=_MUTED,
    )
    _write(
        fig,
        0.035,
        y + 1.30,
        "Angles show horizontal turn relative to address. The shoulder line includes shoulder movement. No target range is implied.",
        size=9,
        colour=_MUTED,
    )


def _page(
    report: SeparationReport,
    rows: Sequence[SeparationRow],
    offset: int,
    page: int,
    total: int,
) -> Figure:
    """Build one figure without changing pyplot state or backend."""
    count = len(rows) + 1
    fig = Figure(figsize=(_WIDTH, 4.28 + count * _ROW), facecolor="white")
    _heading(fig, report, page, total)
    ax = _plot_area(fig, count, _limits(report))
    for idx, row in enumerate((report.reference, *rows)):
        _draw_row(fig, ax, row, idx, offset + idx)
    _summary(fig, report)
    return fig


def separation_pages(
    report: SeparationReport, *, page_size: int = 14
) -> Iterator[Figure]:
    """Yield independent figures for saving to PNG, SVG or a multi-page PDF.

    Ordering is the supplied recording order. The reference, axis range and
    session totals stay fixed across pages. Full names are in the JSON export.
    """
    if not isinstance(report, SeparationReport) or not report.players:
        raise ValueError("Expected a nonempty separation report")
    if type(page_size) is not int or not 1 <= page_size <= 18:
        raise ValueError("Choose a page size from 1 to 18")
    total = math.ceil(len(report.players) / page_size)
    for page in range(total):
        start = page * page_size
        yield _page(
            report, report.players[start : start + page_size], start, page + 1, total
        )
