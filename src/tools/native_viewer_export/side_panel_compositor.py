"""User-configurable side-panel charts beside the native 3D render (#16082 PR-D2).

The compositor draws; it never solves. Every value comes from a frame-keyed
Law-of-Demeter DTO of the kind Lane B publishes from ``biomechanics/frames.py``
(one record per frame, already resolved into named scalar components), so this
module stays disjoint from the frame math, the impact solver and the 3D render.

* **Select what to compare.** :class:`SidePanelConfig` carries the list of
  :data:`SERIES_CATALOG` ids the user wants; the catalog is the product of the
  quantities (force, torque, clubhead velocity) with the MacKenzie-Nesbit triad
  (``in``, ``out``, ``about``) and the club-based triad (``shaft``,
  ``toe_heel``, ``face``). Selected series sharing a unit are overlaid on one
  axes, so one axis compared across the two frames reads as a single picture.
* **``isp_valid`` becomes a gap, never a zero.** MacKenzie-Nesbit components are
  undefined at address and at zero curvature, so a frame whose mask is false
  yields ``NaN`` on those curves. Club-based components stay drawn: the club
  basis exists everywhere. A component the DTO never reports is dropped and
  named in the availability reason.
* **Synced playhead and vector legend.** The panel is rendered once per frame
  size and each displayed frame only moves a cursor, so the charts stay in step
  with the video; :func:`legend_lines` gives the legend of what every drawn
  vector is, for the panel itself and for the manifest.

The layout is a column *beside* the video (a wider output canvas) rather than an
overlay on top of it, unlike :mod:`src.tools.native_viewer_export.inset_strip`,
whose data model, sample cap and raster checks are reused here. Some of those
helpers are private there, which is this package's existing convention for
in-package primitives (``inset_strip`` itself imports ``compositor._check_image``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any

import numpy as np

from src.tools.native_viewer_export.compositor import Image8, _check_image
from src.tools.native_viewer_export.inset_strip import (
    Curve,
    MAX_SAMPLES,
    Panel,
    PanelMap,
    RenderedStrip,
    StripSeries,
    _check_size,
    _DPI,
    _source_indices,
)

__all__ = [
    "CLUB_FRAME",
    "DEFAULT_SERIES",
    "DIVIDER_PX",
    "ISP_FRAME",
    "MAX_SAMPLES",
    "SERIES_CATALOG",
    "RenderedPanel",
    "SidePanelCompositor",
    "SidePanelConfig",
    "compose_side_panel",
    "describe_series",
    "legend_lines",
    "panel_size_for",
    "render_panel",
    "selectable_series",
    "side_panel_series",
]

ISP_FRAME = "mackenzie_nesbit"
CLUB_FRAME = "club"
PANEL_KIND = "side_panel"
NO_DTO = "side panel unavailable: no frame-keyed DTO frames were provided"
MIN_PANEL_PX = (160, 80)
DIVIDER_PX = 1
#: MacKenzie-Nesbit warm, club-based cool: one hue per frame-and-axis, so a
#: curve stays recognisable in every panel and the legend can stay short.
_AXIS_COLORS = MappingProxyType(
    {
        "isp_in": "#ff6b6b",
        "isp_out": "#ffa94d",
        "isp_about": "#ffeb5a",
        "club_shaft": "#4aa3ff",
        "club_toe_heel": "#6fe08a",
        "club_face": "#b388ff",
    }
)
_AXES = MappingProxyType(
    {ISP_FRAME: ("in", "out", "about"), CLUB_FRAME: ("shaft", "toe_heel", "face")}
)
_FRAME_KEYS = MappingProxyType({ISP_FRAME: "isp", CLUB_FRAME: "club"})
_FRAME_SHORT = MappingProxyType({ISP_FRAME: "M-N", CLUB_FRAME: "club"})
#: quantity, legend symbol, SI unit, axes label
_QUANTITIES = (
    ("force", "F", "N", "Force (N)"),
    ("torque", "M", "N m", "Torque (N m)"),
    ("velocity", "v", "m/s", "Speed (m/s)"),
)
_SIDES = ("left", "right")
_CONFIG_KEYS = ("series", "side", "width_frac", "title")
_PANEL_FACE = (0.07, 0.07, 0.10)
_PLAYHEAD_RGB = (255, 235, 90)
_DIVIDER_RGB = (74, 78, 90)


@dataclass(frozen=True)
class SeriesSpec:
    """One selectable curve: a DTO component with its frame, axis and unit."""

    series_id: str
    quantity: str
    frame: str
    axis: str
    unit: str
    legend: str
    color: str
    ylabel: str


def _build_catalog() -> tuple[SeriesSpec, ...]:
    specs = []
    for quantity, symbol, unit, ylabel in _QUANTITIES:
        for frame, axes in _AXES.items():
            for axis in axes:
                specs.append(
                    SeriesSpec(
                        series_id=f"{quantity}_{_FRAME_KEYS[frame]}_{axis}",
                        quantity=quantity,
                        frame=frame,
                        axis=axis,
                        unit=unit,
                        legend=f"{symbol} {axis} ({_FRAME_SHORT[frame]})",
                        color=_AXIS_COLORS[f"{_FRAME_KEYS[frame]}_{axis}"],
                        ylabel=ylabel,
                    )
                )
    return tuple(specs)


SERIES_CATALOG: Mapping[str, SeriesSpec] = MappingProxyType(
    {spec.series_id: spec for spec in _build_catalog()}
)
#: the comparison the expert panel asked for first: one force, both frames
DEFAULT_SERIES = (
    "force_isp_in",
    "force_isp_out",
    "force_club_shaft",
    "force_club_face",
)

RenderedPanel = RenderedStrip  # a panel column is a vertically stacked strip


def selectable_series() -> tuple[str, ...]:
    """Every series id a user may select."""
    return tuple(SERIES_CATALOG)


def describe_series() -> tuple[dict[str, str], ...]:
    """JSON-safe rows of the catalog, for the export dialog and CLI help."""
    return tuple(
        {
            "series_id": spec.series_id,
            "quantity": spec.quantity,
            "frame": spec.frame,
            "axis": spec.axis,
            "unit": spec.unit,
            "legend": spec.legend,
        }
        for spec in SERIES_CATALOG.values()
    )


@dataclass(frozen=True)
class SidePanelConfig:
    """What the user wants in the panel: which series, on which side, how wide."""

    series: tuple[str, ...] = DEFAULT_SERIES
    side: str = "right"
    width_frac: float = 0.34
    title: str = "Frame-resolved series"

    def __post_init__(self) -> None:
        object.__setattr__(self, "series", _checked_series(self.series))
        if self.side not in _SIDES:
            raise ValueError(f"side must be one of {_SIDES}, got {self.side!r}")
        if isinstance(self.width_frac, bool) or not isinstance(
            self.width_frac, (int, float)
        ):
            raise ValueError(f"width_frac must be a number, got {self.width_frac!r}")
        if not 0.1 <= float(self.width_frac) <= 0.6:
            raise ValueError("width_frac must be between 0.1 and 0.6")
        object.__setattr__(self, "width_frac", float(self.width_frac))
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("title must be a non-empty string")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> SidePanelConfig:
        """Build from a plain request document (JSON body, CLI key=value).

        Raises:
            TypeError: ``raw`` is not a mapping.
            ValueError: it carries a key this panel does not understand.
        """
        if not isinstance(raw, Mapping):
            raise TypeError("side panel config must be a mapping")
        unknown = sorted(set(raw) - set(_CONFIG_KEYS))
        if unknown:
            raise ValueError(f"unknown key {unknown[0]!r} for the side panel config")
        return cls(**raw)  # type: ignore[arg-type]

    def to_mapping(self) -> dict[str, Any]:
        """The selection as plain JSON-friendly data (for a manifest or request)."""
        return {
            "series": list(self.series),
            "side": self.side,
            "width_frac": self.width_frac,
            "title": self.title,
        }


def _checked_series(series: Sequence[str]) -> tuple[str, ...]:
    """``series`` as a validated tuple of distinct catalog ids."""
    if isinstance(series, (str, bytes)) or not isinstance(series, Sequence):
        raise ValueError("series must be a sequence of catalog ids")
    ids = tuple(str(value) for value in series)
    if not ids:
        raise ValueError("the side panel needs at least one selected series")
    repeated = next((name for name in ids if ids.count(name) > 1), None)
    if repeated is not None:
        raise ValueError(f"series {repeated!r} is duplicated in the selection")
    unknown = [name for name in ids if name not in SERIES_CATALOG]
    if unknown:
        raise ValueError(
            f"unknown series {unknown[0]!r}; select from {', '.join(selectable_series())}"
        )
    return ids


# --- DTO reads: the only place a frame record is touched ------------------------------


def _read(record: Any, name: str) -> Any:
    """One hop into a frame record, whether it is an object or decoded JSON."""
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _records_of(dto: Any) -> list[Any]:
    """The DTO's frame records, however its producer keys them."""
    if isinstance(dto, Mapping):
        return list(dto.values())
    frames = getattr(dto, "frames", None)
    if isinstance(frames, (str, bytes)):
        frames = None
    if isinstance(frames, (Sequence, set, frozenset)):
        return list(frames)
    if isinstance(dto, Sequence):
        return list(dto)
    raise TypeError(
        "dto must be a frame-keyed mapping, a sequence of frame records "
        "or an object exposing .frames"
    )


def _time_of(record: Any) -> float:
    """Swing time of a frame record (``time_s``, or ``t_s`` in isp_scene.v1)."""
    for name in ("time_s", "t_s"):
        value = _read(record, name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    raise ValueError("frame records must expose a time_s or t_s stamp")


def _isp_valid_of(record: Any) -> bool:
    """The ``isp_valid`` mask of a frame; a DTO without one is all-usable."""
    for name in ("isp_valid", "valid"):
        value = _read(record, name)
        if value is not None:
            return bool(value)
    return True


def _components_of(record: Any) -> Mapping[str, Any]:
    """Frame-resolved scalar components, flat and keyed by catalog id."""
    components = _read(record, "components")
    if isinstance(components, Mapping):
        return components
    return record if isinstance(record, Mapping) else {}


def _scalar(value: Any) -> float:
    """``value`` as a float, or NaN when it was not reported (never zero)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    number = float(value)
    return number if math.isfinite(number) else math.nan


def _value_of(record: Any, spec: SeriesSpec) -> float:
    """The one component ``spec`` reads from ``record``, masked when ISP invalid."""
    if spec.frame == ISP_FRAME and not _isp_valid_of(record):
        return math.nan
    return _scalar(_components_of(record).get(spec.series_id))


def side_panel_series(
    dto: Any, config: SidePanelConfig, impact_time_s: float | None = None
) -> StripSeries | str:
    """Build the selected curves from ``dto``, or a string saying why not.

    ``config.series`` selects :data:`SERIES_CATALOG` ids. Values pass through
    unrescaled; MacKenzie-Nesbit curves are NaN wherever the DTO's ``isp_valid``
    mask is false and club-based curves are not; a component that is absent,
    ``None`` or non-finite at every frame is dropped and named in the reason.
    """
    if not isinstance(config, SidePanelConfig):
        raise TypeError("config must be a SidePanelConfig")
    if impact_time_s is not None and not math.isfinite(impact_time_s):
        raise ValueError("impact_time_s must be finite")
    if dto is None:
        return NO_DTO
    records = _records_of(dto)
    if not records:
        return NO_DTO
    if len(records) < 2:
        return "side panel unavailable: at least two frames are required"
    rows = [records[int(i)] for i in _source_indices(len(records))]
    times = np.array([_time_of(row) for row in rows], dtype=float)
    groups: dict[str, tuple[str, list[Curve]]] = {}
    dropped: list[str] = []
    for series_id in config.series:
        spec = SERIES_CATALOG[series_id]
        values = np.array([_value_of(row, spec) for row in rows], dtype=float)
        if not np.isfinite(values).any():
            dropped.append(series_id)
            continue
        groups.setdefault(spec.unit, (spec.ylabel, []))[1].append(
            Curve(spec.legend, values, spec.color)
        )
    if not groups:
        return (
            "side panel unavailable: no DTO component reported "
            f"{', '.join(dropped or config.series)}"
        )
    panels = tuple(Panel(ylabel, tuple(curves)) for ylabel, curves in groups.values())
    return StripSeries(PANEL_KIND, times, panels, impact_time_s)


# --- rendering and compositing -------------------------------------------------------


def _style_column(ax: Any, panel: Panel, font_pt: float, labelled: bool) -> None:
    ax.set_facecolor((0.0, 0.0, 0.0, 0.0))
    for spine in ax.spines.values():
        spine.set_color((1.0, 1.0, 1.0, 0.45))
    ax.tick_params(colors="white", labelsize=font_pt, length=2, pad=1)
    ax.set_ylabel(panel.ylabel, color="white", fontsize=font_pt, labelpad=2)
    ax.grid(True, color=(1.0, 1.0, 1.0, 0.15), linewidth=0.5)
    if labelled:
        ax.set_xlabel("swing time (s)", color="white", fontsize=font_pt, labelpad=1)
    legend = ax.legend(
        loc="upper left",
        fontsize=font_pt,
        ncol=1,
        framealpha=0.25,
        borderpad=0.15,
        labelspacing=0.15,
        handlelength=0.9,
        handletextpad=0.35,
    )
    for text in legend.get_texts():
        text.set_color("white")


def _column_map(ax: Any, t0: float, t1: float, height_px: int) -> PanelMap:
    """Time-to-pixel mapping of one stacked axes (row 0 is the top panel)."""
    box = ax.get_window_extent()
    top = int(round(height_px - box.y1))
    return PanelMap(
        t0, t1, int(round(box.x0)), int(round(box.x1)), top,
        int(round(height_px - box.y0)),
    )  # fmt: skip


def _reserve_title_band(
    fig: Any, canvas: Any, title: str, font_pt: float, height_px: int
) -> None:
    """Draw ``title`` at the panel's text scale and lower the charts below it.

    The title is sized from the same font as the axes labels (not from the
    frame height, which made it larger than the column at 720p), measured
    after layout, and the top chart starts a fixed gap under its descenders so
    neither the chart frame nor its legend can overlap it.
    """
    pad_px = max(2.0, 0.006 * height_px)
    text = fig.suptitle(
        title, color="white", fontsize=font_pt * 1.2, y=1.0 - pad_px / height_px,
        va="top",
    )  # fmt: skip
    box = text.get_window_extent(renderer=canvas.get_renderer())
    fig.subplots_adjust(top=(box.y0 - 2.0 * pad_px) / height_px)


def render_panel(
    series: StripSeries, width_px: int, height_px: int, title: str = ""
) -> RenderedPanel:
    """Render ``series`` once into an opaque ``(height_px, width_px, 4)`` column.

    Panels stack vertically on one shared swing-time axis (so a single playhead
    serves them all), each with its unit-bearing label, a legend naming every
    drawn vector, and a dashed line at the impact time. Raises ``TypeError`` for
    anything that is not a ``StripSeries`` and ``ValueError`` for a bad size.
    """
    if not isinstance(series, StripSeries):
        raise TypeError("series must be a StripSeries")
    _check_size(width_px, height_px)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    count = len(series.panels)
    fig = Figure(
        figsize=((width_px + 0.5) / _DPI, (height_px + 0.5) / _DPI),
        dpi=_DPI,
        facecolor=(*_PANEL_FACE, 1.0),
    )
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(count, 1, squeeze=False, sharex=True)[:, 0]
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.12, hspace=0.62)
    t0, t1 = float(series.times_s[0]), float(series.times_s[-1])
    font_pt = max(6.0, min(11.0, width_px * 0.035)) * 72.0 / _DPI
    if title:
        _reserve_title_band(fig, canvas, title, font_pt, height_px)
    for index, (ax, panel) in enumerate(zip(axes, series.panels, strict=True)):
        for curve in panel.curves:
            ax.plot(
                series.times_s,
                curve.values,
                color=curve.color,
                lw=1.4,
                label=curve.label,
            )
        ax.set_xlim(t0, t1)
        impact = series.impact_time_s
        if impact is not None and t0 <= impact <= t1:
            ax.axvline(impact, color="white", ls="--", lw=1.0, alpha=0.9)
        _style_column(ax, panel, font_pt, index == count - 1)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba()).copy()
    if rgba.shape[:2] != (height_px, width_px):
        raise RuntimeError(
            f"side panel rendered as {rgba.shape[:2]}, expected {(height_px, width_px)}"
        )
    return RenderedPanel(rgba, tuple(_column_map(ax, t0, t1, height_px) for ax in axes))


def panel_size_for(
    frame_shape: tuple[int, ...], config: SidePanelConfig
) -> tuple[int, int]:
    """Panel ``(width, height)`` in pixels beside a frame of ``frame_shape``."""
    if not isinstance(config, SidePanelConfig):
        raise TypeError("config must be a SidePanelConfig")
    height, width = int(frame_shape[0]), int(frame_shape[1])
    if height < 1 or width < 1:
        raise ValueError("frame_shape must describe a real frame")
    return (
        max(MIN_PANEL_PX[0], int(round(width * config.width_frac))),
        max(MIN_PANEL_PX[1], height),
    )


def compose_side_panel(
    frame: Image8, panel: RenderedPanel, t_s: float, *, side: str = "right"
) -> Image8:
    """Return a new, wider frame: the 3D render and the chart column side by side.

    The video block is copied verbatim (no rescale, no blend) and a divider
    separates the two; the panel's playhead sits at swing time ``t_s``, clamped,
    so the cursor rests at the edge outside the recorded swing. Raises
    ``ValueError`` for a bad frame, a non-finite ``t_s`` or a panel that is
    taller than the frame.
    """
    _check_image(frame)
    if not isinstance(panel, RenderedStrip):
        raise TypeError("panel must be a RenderedPanel")
    if not math.isfinite(t_s):
        raise ValueError("t_s must be finite")
    if side not in _SIDES:
        raise ValueError(f"side must be one of {_SIDES}, got {side!r}")
    if panel.height > frame.shape[0]:
        raise ValueError("panel is taller than the frame")
    block = panel.rgba[:, :, :3].copy()
    for panel_map, cursor_x in zip(panel.maps, panel.cursor_xs(t_s), strict=True):
        lo = max(panel_map.x0, cursor_x - 1)
        hi = min(panel_map.x1, cursor_x + 1)
        block[panel_map.y0 : panel_map.y1, lo:hi] = _PLAYHEAD_RGB
    height, width = int(frame.shape[0]), int(frame.shape[1])
    canvas = np.zeros((height, width + DIVIDER_PX + panel.width, 3), dtype=np.uint8)
    if side == "right":
        canvas[:, :width] = frame
        canvas[:, width] = _DIVIDER_RGB
        canvas[:, width + DIVIDER_PX :] = block
    else:
        canvas[:, : panel.width] = block
        canvas[:, panel.width] = _DIVIDER_RGB
        canvas[:, panel.width + DIVIDER_PX :] = frame
    return canvas


def legend_lines(series: StripSeries) -> tuple[str, ...]:
    """One line per drawn vector, then a note counting the ``NaN`` gap samples."""
    if not isinstance(series, StripSeries):
        raise TypeError("series must be a StripSeries")
    lines = [
        f"{curve.label} - {panel.ylabel} {curve.color}"
        for panel in series.panels
        for curve in panel.curves
    ]
    lines.append(
        f"gaps: {_gap_count(series)} NaN samples (isp_valid false or not reported)"
    )
    return tuple(lines)


def _gap_count(series: StripSeries) -> int:
    return sum(
        int(np.isnan(curve.values).sum())
        for panel in series.panels
        for curve in panel.curves
    )


class SidePanelCompositor:
    """Drives one panel for a whole clip: series once, raster once per size."""

    def __init__(
        self,
        dto: Any,
        config: SidePanelConfig | None = None,
        *,
        impact_time_s: float | None = None,
    ) -> None:
        if config is not None and not isinstance(config, SidePanelConfig):
            raise TypeError("config must be a SidePanelConfig")
        self.config = config if config is not None else SidePanelConfig()
        self._series = side_panel_series(dto, self.config, impact_time_s=impact_time_s)
        self._rendered: dict[tuple[int, int], RenderedPanel] = {}

    @property
    def series(self) -> StripSeries | str:
        """The built curves, or the reason the panel cannot be drawn."""
        return self._series

    @property
    def reason(self) -> str | None:
        """Why the panel is unavailable, or ``None`` when it can be drawn."""
        return None if isinstance(self._series, StripSeries) else str(self._series)

    @property
    def legend(self) -> tuple[str, ...]:
        """The vector legend as text, empty when there is nothing to draw."""
        series = self._series
        return legend_lines(series) if isinstance(series, StripSeries) else ()

    def record(self) -> dict[str, Any] | str:
        """Manifest entry: the selection plus per-curve data availability."""
        series = self._series
        if not isinstance(series, StripSeries):
            return str(series)
        record = dict(series.record())
        record["side"] = self.config.side
        record["title"] = self.config.title
        record["selected"] = list(self.config.series)
        return record

    def compose(self, frame: Image8, t_s: float) -> Image8:
        """Return ``frame`` widened by the panel column at swing time ``t_s``.

        With no drawable series the frame is returned as an unchanged copy, so a
        missing overlay can never cost the export a video frame.
        """
        _check_image(frame)
        series = self._series
        if not isinstance(series, StripSeries):
            return frame.copy()
        key = (int(frame.shape[0]), int(frame.shape[1]))
        panel = self._rendered.get(key)
        if panel is None:
            width, height = panel_size_for(frame.shape, self.config)
            panel = render_panel(series, width, height, title=self.config.title)
            self._rendered[key] = panel
        return compose_side_panel(frame, panel, t_s, side=self.config.side)
