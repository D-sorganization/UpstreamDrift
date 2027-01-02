"""Plot the three-row swing wrist and forearm read-out from a motion bundle (#15275)."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.layout_engine import ConstrainedLayoutEngine  # noqa: E402

from src.shared.python.anatomical_angles import (  # noqa: E402
    swing_wrist_event_markers as event_markers,
)
from src.shared.python.anatomical_angles.event_table import (  # noqa: E402
    AnatomicalEventTable,
)
from src.shared.python.anatomical_angles.swing_wrist_readout import (  # noqa: E402
    DEFAULT_LEAD_SIDE,
    SwingWristReadout,
    SwingWristReadoutSettings,
    WristAngleConvention,
    WristConventionPreset,
    WristZeroReference,
    convert_swing_wrist_readout,
    resolve_wrist_convention,
    resolve_zero_reference,
    swing_wrist_readout,
)

_TITLE = "Swing Wrist and Forearm Read-Out (Inferred)"
_COMPARISON_TITLE = "Multi-Player Swing Wrist Comparison (Inferred)"
_COMPARISON_COLORS: tuple[str, ...] = (
    "#0d9488",
    "#7c3aed",
    "#2563eb",
    "#ea580c",
    "#16a34a",
    "#dc2626",
)
#: Group id stamped on every event marker line so tests and callers can find them.
EVENT_MARKER_GID = "swing-event-marker"
#: Group id stamped on every shaded ill-conditioned span (#18545).
ILL_CONDITIONED_GID = "wrist-ill-conditioned-frame"
#: Legend label for shaded ill-conditioned spans (#18545).
ILL_CONDITIONED_LABEL = "Ill-conditioned frame"
#: Half-width of a shaded span when the x-axis has fewer than two samples (frames).
_SINGLE_FRAME_PAD = 0.5
#: Re-exported so the read-out's default event set has one definition (#15275).
DEFAULT_MARKER_EVENTS = event_markers.DEFAULT_MARKER_EVENTS


@dataclass(frozen=True)
class PlotSettings:
    """Visual and side-mapping settings for :func:`plot_swing_wrist_readout`."""

    lead_side: str = DEFAULT_LEAD_SIDE
    figsize: tuple[float, float] = (11.0, 8.5)
    dpi: int = 150
    line_width: float = 2.0
    zero_line_width: float = 0.9
    grid_alpha: float = 0.3
    y_margin: float = 0.18
    legend_cols: int = 2
    legend_alpha: float = 0.92
    title_size: int = 13
    row_title_size: int = 11
    lead_color: str | None = None
    trail_color: str | None = None
    lead_linestyle: str | None = None
    trail_linestyle: str | None = None
    convention: WristAngleConvention | str = WristAngleConvention.ISB
    zero_reference: WristZeroReference | str | None = None
    zero_color: str = "#666666"
    mid_divisor: int = 2
    marker_events: tuple[str, ...] = DEFAULT_MARKER_EVENTS
    marker_color: str = "#2ca02c"
    marker_width: float = 1.1
    marker_alpha: float = 0.85
    marker_label_size: int = 8
    ill_conditioned_color: str = "#d62728"
    ill_conditioned_alpha: float = 0.12


def load_bundle_readout(
    bundle_path: Path | str, *, lead_side: str = DEFAULT_LEAD_SIDE
) -> SwingWristReadout:
    """Load a ``.npz`` motion bundle and compute :class:`SwingWristReadout`."""
    path = Path(bundle_path)
    if not path.is_file():
        raise FileNotFoundError(f"Bundle file not found: {path}")
    with np.load(path, allow_pickle=False) as bundle:
        spec = json.loads(bytes(bundle["spec"]).decode("utf-8"))
        q_traj = np.asarray(bundle["reference_q"], dtype=float)
        manifest = json.loads(str(bundle["manifest"])) if "manifest" in bundle else {}
        raw = manifest.get("dt_s")
        dt_s = float(raw) if isinstance(raw, (int, float)) and raw > 0 else None
    cfg = SwingWristReadoutSettings(lead_side=lead_side, dt_s=dt_s)
    return swing_wrist_readout(spec, q_traj, settings=cfg)


def event_marker_positions(
    readout: SwingWristReadout,
    events: AnatomicalEventTable,
    *,
    plot_settings: PlotSettings | None = None,
) -> dict[str, float]:
    """Return the x-axis position of each requested swing event, in request order.

    Delegates to :mod:`anatomical_angles.swing_wrist_event_markers`, which owns
    the mapping; ``plot_settings.marker_events`` selects and orders the events.
    Undetected events are skipped, never guessed, and a frame outside the
    read-out raises ``ValueError``.
    """
    cfg = PlotSettings() if plot_settings is None else plot_settings
    return event_markers.event_marker_positions(
        readout, events, marker_events=cfg.marker_events
    )


def _draw_event_markers(
    axes: Any, markers: dict[str, float], cfg: PlotSettings
) -> None:
    """Draw a vertical line per event on every row and label it on the top row."""
    for ax in axes:
        for x_val in markers.values():
            line = ax.axvline(
                x_val,
                color=cfg.marker_color,
                ls=":",
                lw=cfg.marker_width,
                alpha=cfg.marker_alpha,
            )
            line.set_gid(EVENT_MARKER_GID)
    for name, x_val in markers.items():
        axes[0].annotate(
            name.capitalize(),
            xy=(x_val, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(2, -2),
            textcoords="offset points",
            va="top",
            fontsize=cfg.marker_label_size,
            color=cfg.marker_color,
        )


def _conditioned_spans(x: np.ndarray, flagged: np.ndarray) -> list[tuple[float, float]]:
    """Closed x-intervals covering each contiguous run of flagged frames (#18545).

    Precondition: ``flagged`` is a 1-D bool array shaped like ``x``.
    Postcondition: one ``(lo, hi)`` per run, padded by half the smallest frame
    spacing (or half a frame index for a single sample); runs are disjoint.
    """
    xs = np.asarray(x, dtype=float)
    flag = np.asarray(flagged)
    if flag.dtype != np.bool_ or flag.shape != xs.shape or xs.ndim != 1:
        raise ValueError("flagged must be a 1-D bool array matching x")
    if not flag.any():
        return []
    diffs = np.diff(xs)
    positive = diffs[diffs > 0]
    pad = 0.5 * float(positive.min()) if positive.size else _SINGLE_FRAME_PAD
    edges = np.diff(np.concatenate(([0], flag.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1) - 1
    return [
        (float(xs[a] - pad), float(xs[b] + pad))
        for a, b in zip(starts, stops, strict=True)
    ]


def _draw_conditioned_spans(
    axes: Any,
    x: np.ndarray,
    flagged: np.ndarray | None,
    cfg: PlotSettings,
    *,
    label: bool,
) -> bool:
    """Shade every ill-conditioned frame run on every row; return whether any was drawn."""
    if flagged is None:
        return False
    spans = _conditioned_spans(x, flagged)
    for ax in axes:
        for k, (lo, hi) in enumerate(spans):
            patch = ax.axvspan(
                lo,
                hi,
                color=cfg.ill_conditioned_color,
                alpha=cfg.ill_conditioned_alpha,
                lw=0.0,
                zorder=0,
                label=ILL_CONDITIONED_LABEL if label and k == 0 else "_nolegend_",
            )
            patch.set_gid(ILL_CONDITIONED_GID)
    return bool(spans)


def _prepare_readout(
    ro: SwingWristReadout, cfg: PlotSettings
) -> tuple[SwingWristReadout, WristConventionPreset]:
    preset = resolve_wrist_convention(cfg.convention)
    zref = (
        preset.default_zero_reference
        if cfg.zero_reference is None
        else resolve_zero_reference(cfg.zero_reference)
    )
    if ro.convention != preset.convention or ro.zero_reference != zref:
        ro = convert_swing_wrist_readout(ro, preset.convention, zero_reference=zref)
    return ro, preset


def _init_wrist_axes(
    preset: WristConventionPreset, cfg: PlotSettings, title: str
) -> tuple[Any, Any]:
    fig, axes = plt.subplots(
        len(preset.axes),
        1,
        figsize=cfg.figsize,
        sharex=True,
        layout=ConstrainedLayoutEngine(),
    )
    fig.suptitle(title, fontsize=cfg.title_size, fontweight="bold")
    for ax, spec in zip(axes, preset.axes, strict=True):
        ax.axhline(0.0, color=cfg.zero_color, ls="--", lw=cfg.zero_line_width)
        ax.set_title(spec.title, fontsize=cfg.row_title_size, fontweight="bold")
        ax.set_ylabel(spec.ylabel)
        ax.margins(y=cfg.y_margin)
        ax.grid(True, alpha=cfg.grid_alpha)
    return fig, axes


def _plot_pair(
    axes: Any,
    preset: WristConventionPreset,
    x: np.ndarray,
    ro: SwingWristReadout,
    styles: tuple[str, str, str, str],
    labels: tuple[str, str],
    lw: float,
) -> None:
    lc, tc, lls, tls = styles
    for ax, spec in zip(axes, preset.axes, strict=True):
        ax.plot(
            x, getattr(ro.lead, spec.attr), color=lc, ls=lls, lw=lw, label=labels[0]
        )
        ax.plot(
            x, getattr(ro.trail, spec.attr), color=tc, ls=tls, lw=lw, label=labels[1]
        )


def build_readout_figure(
    readout: SwingWristReadout,
    *,
    events: AnatomicalEventTable | None = None,
    plot_settings: PlotSettings | None = None,
) -> Any:
    """Build the three-row figure, marking address, top and impact when ``events`` is given.

    Frames flagged ill-conditioned by the read-out are shaded on every row
    (#18545); the plotted angles are never altered.
    """
    cfg = PlotSettings() if plot_settings is None else plot_settings
    ro, p = _prepare_readout(readout, cfg)
    markers = event_marker_positions(ro, events, plot_settings=cfg) if events else {}
    x = ro.time_s if ro.time_s is not None else ro.frame_index
    title = (
        _TITLE
        if p.convention == WristAngleConvention.ISB
        else f"{_TITLE} - {p.display_name}"
    )
    fig, axes = _init_wrist_axes(p, cfg, title)
    styles = (
        p.lead_color if cfg.lead_color is None else cfg.lead_color,
        p.trail_color if cfg.trail_color is None else cfg.trail_color,
        p.lead_linestyle if cfg.lead_linestyle is None else cfg.lead_linestyle,
        p.trail_linestyle if cfg.trail_linestyle is None else cfg.trail_linestyle,
    )
    lbls = (f"Lead Wrist ({ro.lead_side})", f"Trail Wrist ({ro.trail_side})")
    _plot_pair(axes, p, x, ro, styles, lbls, cfg.line_width)
    _draw_conditioned_spans(axes, x, ro.ill_conditioned, cfg, label=True)
    for ax in axes:
        ax.legend(loc="upper left", ncol=cfg.legend_cols, framealpha=cfg.legend_alpha)
    axes[-1].set_xlabel("Time (s)" if ro.time_s is not None else "Frame Index")
    _draw_event_markers(axes, markers, cfg)
    return fig


def build_comparison_figure(
    readouts: Mapping[str, SwingWristReadout],
    *,
    plot_settings: PlotSettings | None = None,
) -> Any:
    """Build the multi-player overlay figure with ill-conditioned frames shaded."""
    if not isinstance(readouts, Mapping) or not readouts:
        raise ValueError("readouts must be a non-empty mapping of player labels")
    cfg = PlotSettings() if plot_settings is None else plot_settings
    p = resolve_wrist_convention(cfg.convention)
    prepared: list[tuple[str, SwingWristReadout]] = []
    for label, raw in readouts.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("player comparison labels must be non-empty strings")
        ro, _ = _prepare_readout(raw, cfg)
        prepared.append((label, ro))
    use_time = all(ro.time_s is not None for _, ro in prepared)
    fig, axes = _init_wrist_axes(p, cfg, f"{_COMPARISON_TITLE} ({p.display_name})")
    labelled = False
    for idx, (label, ro) in enumerate(prepared):
        x = ro.time_s if (use_time and ro.time_s is not None) else ro.frame_index
        c = _COMPARISON_COLORS[idx % len(_COMPARISON_COLORS)]
        _plot_pair(
            axes,
            p,
            x,
            ro,
            (c, c, "-", "--"),
            (f"{label} Lead", f"{label} Trail"),
            cfg.line_width,
        )
        if _draw_conditioned_spans(
            axes, x, ro.ill_conditioned, cfg, label=not labelled
        ):
            labelled = True
    for ax in axes:
        ax.legend(loc="upper left", ncol=cfg.legend_cols, framealpha=cfg.legend_alpha)
    axes[-1].set_xlabel("Time (s)" if use_time else "Frame Index")
    return fig


def plot_wrist_comparison(
    readouts: Mapping[str, SwingWristReadout],
    output_path: Path | str,
    *,
    plot_settings: PlotSettings | None = None,
) -> Path:
    """Render a multi-player overlay plot in a shared wrist-angle convention."""
    cfg = PlotSettings() if plot_settings is None else plot_settings
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = build_comparison_figure(readouts, plot_settings=cfg)
    try:
        fig.savefig(out, dpi=cfg.dpi)
    finally:
        plt.close(fig)
    return out


def export_synchronized_wrist_video(
    readout: SwingWristReadout,
    frames: Sequence[np.ndarray],
    output_path: Path | str,
    *,
    plot_settings: PlotSettings | None = None,
    events: AnatomicalEventTable | None = None,
    fps: float = 30.0,
) -> Path:
    """Export a side-by-side 3D frame and live wrist-angle cursor animation."""
    if isinstance(fps, (bool, np.bool_)) or not isinstance(
        fps, (int, float, np.number)
    ):
        raise TypeError(f"fps must be numeric, not {type(fps).__name__}")
    fps_val = float(fps)
    if not (math.isfinite(fps_val) and fps_val > 0.0):
        raise ValueError(f"fps must be finite and positive, got {fps!r}")
    if len(frames) != len(readout.frame_index) or not frames:
        raise ValueError(f"frames count {len(frames)} does not match readout length")
    cfg = PlotSettings() if plot_settings is None else plot_settings
    ro, _ = _prepare_readout(readout, cfg)
    x = ro.time_s if ro.time_s is not None else ro.frame_index
    fig = build_readout_figure(ro, events=events, plot_settings=cfg)
    cursors = [ax.axvline(x[0], color="#f59e0b", lw=1.6) for ax in fig.axes]
    composed: list[Image.Image] = []
    try:
        for i, raw in enumerate(frames):
            arr = np.asarray(raw, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"frame {i} must be RGB (H, W, 3), got {arr.shape}")
            for cur in cursors:
                cur.set_xdata([float(x[i]), float(x[i])])
            fig.canvas.draw()
            p_img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
            f_img = Image.fromarray(arr)
            tw = max(1, int(round(p_img.width * (f_img.height / p_img.height))))
            canvas = Image.new("RGB", (f_img.width + tw, f_img.height))
            canvas.paste(f_img, (0, 0))
            canvas.paste(p_img.resize((tw, f_img.height)), (f_img.width, 0))
            composed.append(canvas)
    finally:
        plt.close(fig)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    composed[0].save(
        out,
        save_all=True,
        append_images=composed[1:],
        duration=max(1, int(round(1000.0 / fps_val))),
        loop=0,
    )
    return out


def plot_swing_wrist_readout(
    readout: SwingWristReadout,
    output_path: Path | str,
    *,
    plot_settings: PlotSettings | None = None,
    events: AnatomicalEventTable | None = None,
) -> Path:
    """Render the three-row wrist and forearm read-out figure to ``output_path``."""
    cfg = PlotSettings() if plot_settings is None else plot_settings
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = build_readout_figure(readout, events=events, plot_settings=cfg)
    try:
        fig.savefig(out, dpi=cfg.dpi)
    finally:
        plt.close(fig)
    return out


def summarize_readout(
    readout: SwingWristReadout,
) -> dict[str, dict[str, dict[str, float]]]:
    """Return address, mid-frame, minimum and maximum degrees per side and series."""
    mid = int(len(readout.frame_index) // PlotSettings.mid_divisor)
    addr = readout.address_frame
    preset = resolve_wrist_convention(readout.convention)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for role, arm in (("lead", readout.lead), ("trail", readout.trail)):
        side_map: dict[str, dict[str, float]] = {}
        for axis_spec in preset.axes:
            a = getattr(arm, axis_spec.attr)
            side_map[axis_spec.attr] = {
                "address_deg": float(a[addr]),
                "mid_deg": float(a[mid]),
                "min_deg": float(np.nanmin(a)),
                "max_deg": float(np.nanmax(a)),
            }
        out[f"{role}_{arm.side}"] = side_map
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """CLI entry point: compute readout, write PNG, and return summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="Path to the input .npz motion bundle")
    parser.add_argument("output", help="Path to the output .png plot")
    parser.add_argument("--lead-side", default=DEFAULT_LEAD_SIDE, choices=("L", "R"))
    parser.add_argument(
        "--convention",
        default=WristAngleConvention.ISB.value,
        choices=tuple(c.value for c in WristAngleConvention),
    )
    parser.add_argument(
        "--zero-reference",
        default=None,
        choices=tuple(z.value for z in WristZeroReference),
    )
    args = parser.parse_args(argv)
    readout = load_bundle_readout(args.bundle, lead_side=args.lead_side)
    cfg = PlotSettings(
        lead_side=args.lead_side,
        convention=args.convention,
        zero_reference=args.zero_reference,
    )
    converted, _ = _prepare_readout(readout, cfg)
    plot_swing_wrist_readout(converted, args.output, plot_settings=cfg)
    return summarize_readout(converted)


if __name__ == "__main__":
    main()
