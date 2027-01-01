# fmt: off
# ruff: noqa: E301, E302, E305, E701, E702
"""Headless CoP pressure-trace segments/export & Golfer CoG ground symbol (#15776)."""
from __future__ import annotations
import csv, io, json, math  # noqa: E401
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import numpy as np
from numpy.typing import NDArray
if TYPE_CHECKING:
    from matplotlib.figure import Figure
from src.shared.python.biomechanics.grf_cop_physics import GrfCopContractError, _as_f64, _check

__all__ = [
    "CogGroundSymbol", "CogQuadrant", "CopTraceSegment", "build_cop_pressure_trace_segments",
    "build_golfer_cog_ground_symbol", "cop_trace_segments_to_csv", "cop_trace_segments_to_json",
    "render_cop_pressure_trace_figure", "render_golfer_cog_symbol_figure",
]
Array = NDArray[np.float64]
PRESSURE_RADIUS_MIN_M, PRESSURE_RADIUS_MAX_M = 0.004, 0.016
COG_RADIUS_MIN_M, COG_RADIUS_MAX_M, COG_RADIUS_DEFAULT_M = 0.005, 0.10, 0.020

@dataclass(frozen=True)
class CopTraceSegment:
    """One contiguous CoP polyline segment with pressure radii per sample."""
    segment_id: int; points_xy: Array; fz_n: Array; pressure_radius_m: Array

@dataclass(frozen=True)
class CogQuadrant:
    """One alternating face of the quadrant CoG circle-crosshair symbol."""
    index: int; start_angle_deg: float; end_angle_deg: float; face_color: str; edge_color: str = "black"

@dataclass(frozen=True)
class CogGroundSymbol:
    """Canonical 4-quadrant black/white circle-crosshair CoG ground symbol."""
    center_xy: tuple[float, float]; radius_m: float; quadrants: tuple[CogQuadrant, ...]
    halo_color: str = "white"; crosshair_half_length_m: float | None = None

def _segment_ids(raw: Any, n: int) -> NDArray[np.int64]:
    """Validate integer cop_segment_id array (bool and float rejected)."""
    _check(raw, "cop_segment_id"); arr = np.asarray(raw)
    if arr.dtype == np.bool_ or arr.dtype.kind not in "iu" or arr.shape != (n,):
        raise GrfCopContractError(f"cop_segment_id must be int shape ({n},), got {arr.dtype} {arr.shape}")
    return arr.astype(np.int64, copy=True)

def build_cop_pressure_trace_segments(cop_xyz: Any, fz_n: Any, cop_segment_id: Any) -> tuple[CopTraceSegment, ...]:
    """Split CoP samples into disjoint polylines keyed by cop_segment_id (breaks on -1/NaN)."""
    cop = _as_f64(cop_xyz, "cop_xyz", allow_nan=True)
    if cop.ndim != 2 or cop.shape[1] not in (2, 3): raise GrfCopContractError(f"cop_xyz must have shape (T, 2|3), got {cop.shape}")
    fz = _as_f64(fz_n, "fz_n")
    if fz.shape != (cop.shape[0],) or np.any(fz < 0.0): raise GrfCopContractError(f"fz_n must be finite non-negative shape ({cop.shape[0]},)")
    seg_ids, xy = _segment_ids(cop_segment_id, cop.shape[0]), cop[:, :2]
    groups: list[tuple[int, list[int]]] = []
    for idx in range(cop.shape[0]):
        sid = int(seg_ids[idx])
        if sid < 0 or not np.all(np.isfinite(xy[idx])): groups.append((-1, [])); continue
        if groups and groups[-1][0] == sid: groups[-1][1].append(idx)
        else: groups.append((sid, [idx]))
    active_fz = fz[(seg_ids >= 0) & np.all(np.isfinite(xy), axis=1)]
    fz_max = float(np.max(active_fz)) if active_fz.size and float(np.max(active_fz)) > 0.0 else 1.0
    out: list[CopTraceSegment] = []
    for sid, idxs in groups:
        if sid < 0 or not idxs: continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        seg_fz = fz[idx_arr].copy()
        norm = np.sqrt(np.clip(seg_fz / fz_max, 0.0, 1.0))
        radii = PRESSURE_RADIUS_MIN_M + (PRESSURE_RADIUS_MAX_M - PRESSURE_RADIUS_MIN_M) * norm
        out.append(CopTraceSegment(sid, xy[idx_arr].astype(np.float64, copy=True), seg_fz, np.asarray(radii, dtype=np.float64)))
    return tuple(out)

def cop_trace_segments_to_json(segments: Any, *, indent: int = 2) -> str:
    """Serialize pressure-trace segments to deterministic JSON."""
    payload = [{"segment_id": int(s.segment_id), "points_xy": s.points_xy.tolist(), "fz_n": s.fz_n.tolist(), "pressure_radius_m": s.pressure_radius_m.tolist()} for s in segments]
    return json.dumps(payload, indent=indent, sort_keys=True, allow_nan=False)

def cop_trace_segments_to_csv(segments: Any) -> str:
    """Serialize pressure-trace segments to CSV (segment_id,x_m,y_m,fz_n,pressure_radius_m)."""
    buf = io.StringIO(); writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["segment_id", "x_m", "y_m", "fz_n", "pressure_radius_m"])
    for s in segments:
        for (x, y), fz, rad in zip(s.points_xy, s.fz_n, s.pressure_radius_m, strict=True):
            writer.writerow([int(s.segment_id), repr(float(x)), repr(float(y)), repr(float(fz)), repr(float(rad))])
    return buf.getvalue()

def _require_matplotlib() -> None:
    """Raise a clear ImportError when the optional matplotlib extra is absent."""
    try: import matplotlib  # noqa: F401
    except ImportError as exc: raise ImportError("matplotlib is required to render CoP/CoG figures; install the plotting extra") from exc

def render_cop_pressure_trace_figure(cop_xyz: Any, fz_n: Any, cop_segment_id: Any, *, title: str = "CoP Pressure Trace") -> Figure:
    """Render segmented CoP pressure traces to a headless Agg matplotlib Figure."""
    _require_matplotlib()
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    segments = build_cop_pressure_trace_segments(cop_xyz, fz_n, cop_segment_id)
    fig = Figure(figsize=(6.0, 6.0), dpi=100); FigureCanvasAgg(fig); ax = fig.add_subplot(111)
    for seg in segments:
        ax.plot(seg.points_xy[:, 0], seg.points_xy[:, 1], linewidth=1.5, label=f"segment {seg.segment_id}")
        ax.scatter(seg.points_xy[:, 0], seg.points_xy[:, 1], s=(seg.pressure_radius_m * 400.0) ** 2, alpha=0.65, edgecolors="none")
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title(title); ax.grid(True, alpha=0.3)
    if segments: ax.legend(loc="best")
    return fig

def build_golfer_cog_ground_symbol(center_xy: Any, radius_m: float = COG_RADIUS_DEFAULT_M) -> CogGroundSymbol:
    """Build the 4-quadrant alternating black/white circle-crosshair CoG symbol."""
    c = _as_f64(center_xy, "center_xy")
    if c.shape != (2,): raise GrfCopContractError(f"center_xy must have shape (2,), got {c.shape}")
    if isinstance(radius_m, (bool, np.bool_)) or not isinstance(radius_m, (int, float, np.integer, np.floating)) or not math.isfinite(float(radius_m)):
        raise GrfCopContractError("radius_m must be finite")
    r = float(radius_m)
    if not COG_RADIUS_MIN_M <= r <= COG_RADIUS_MAX_M: raise GrfCopContractError(f"radius_m must be in [{COG_RADIUS_MIN_M}, {COG_RADIUS_MAX_M}] m, got {r}")
    colors = ("black", "white", "black", "white")
    quads = tuple(CogQuadrant(i, 90.0 * i, 90.0 * (i + 1), colors[i]) for i in range(4))
    return CogGroundSymbol((float(c[0]), float(c[1])), r, quads, "white", r * 1.25)

def render_golfer_cog_symbol_figure(symbol: CogGroundSymbol, *, title: str = "Golfer CoG Symbol") -> Figure:
    """Render a CogGroundSymbol to a headless Agg matplotlib Figure."""
    _require_matplotlib()
    from matplotlib import patches
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    cx, cy = symbol.center_xy; r = symbol.radius_m
    fig = Figure(figsize=(3.0, 3.0), dpi=100); FigureCanvasAgg(fig); ax = fig.add_subplot(111)
    ax.add_patch(patches.Circle((cx, cy), r * 1.15, facecolor=symbol.halo_color, edgecolor="none", zorder=0))
    for q in symbol.quadrants:
        ax.add_patch(patches.Wedge((cx, cy), r, q.start_angle_deg, q.end_angle_deg, facecolor=q.face_color, edgecolor=q.edge_color, linewidth=0.8, zorder=1))
    ax.add_patch(patches.Circle((cx, cy), r, facecolor="none", edgecolor="black", linewidth=1.2, zorder=2))
    half = symbol.crosshair_half_length_m if symbol.crosshair_half_length_m is not None else r * 1.25
    ax.plot([cx - half, cx + half], [cy, cy], color="black", linewidth=1.0, zorder=3); ax.plot([cx, cx], [cy - half, cy + half], color="black", linewidth=1.0, zorder=3)
    span = max(half, r * 1.15) * 1.3; ax.set_xlim(cx - span, cx + span); ax.set_ylim(cy - span, cy + span)
    ax.set_aspect("equal", adjustable="box"); ax.set_title(title); ax.axis("off")
    return fig
# fmt: on
