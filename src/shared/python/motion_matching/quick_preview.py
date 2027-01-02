"""Stamped visual preview of a match (#18582); troubleshooting only, Z up."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.motion_matching.loaders._align import detect_impact_index
from src.shared.python.motion_matching.video_frame_source import (
    MarkerFrameSource,
    load_marker_frame_source,
)

STAMP = "PREVIEW - not acceptance evidence"
EVENTS = ("address", "top", "impact", "finish")
VIEWS = ("face_on", "down_the_line")
_UP = np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class PreviewData:
    """Marker frames of one match plus what the results file says about them."""

    frames: MarkerFrameSource
    labels: tuple[str, ...]
    events: Mapping[str, int]
    left_handed: bool

    def valid(self) -> NDArray[np.bool_]:
        """``(n, k)`` samples with a finite capture and model position."""
        finite = np.isfinite(self.frames.target_markers_m).all(axis=2)
        finite &= np.isfinite(self.frames.model_markers_m).all(axis=2)
        mask = self.frames.marker_validity
        return np.asarray(finite if mask is None else finite & mask, dtype=bool)


@dataclass(frozen=True)
class MarkerErrors:
    """Model-to-capture distances in millimetres (``nan`` when unseen)."""

    distance_mm: NDArray[np.float64]
    overall_rms_mm: float
    frame_rms_mm: NDArray[np.float64]
    frame_max_mm: NDArray[np.float64]


def load_preview_data(results: Path | str) -> PreviewData:
    """Read a candidate package or replay record NPZ (ValueError if unplayable)."""
    frames = load_marker_frame_source(Path(results))
    with np.load(results, allow_pickle=False) as data:
        files = data.files
        text = str(data["manifest_json"]) if "manifest_json" in files else "{}"
        manifest = json.loads(text)
        names = data["labels"] if "labels" in files else manifest.get("marker_names")
    labels = tuple(str(n) for n in names) if names is not None else ()
    count = frames.target_markers_m.shape[1]
    if len(labels) != count:
        labels = tuple(f"marker {i}" for i in range(count))
    events = dict(manifest.get("event_indices", {}))
    lefty = str(manifest.get("handedness", "")).lower().startswith("l")
    return PreviewData(frames, labels, events, lefty)


def marker_errors(data: PreviewData) -> MarkerErrors:
    """Distance of every model marker from its captured marker."""
    delta = data.frames.model_markers_m - data.frames.target_markers_m
    distance = np.where(data.valid(), np.linalg.norm(delta, axis=2) * 1000.0, np.nan)
    seen = np.isfinite(distance)
    if not seen.any():
        raise ValueError("no marker sample has both a capture and a model position")
    squared = np.where(seen, distance, 0.0) ** 2
    count = seen.sum(axis=1)
    rms = np.sqrt(squared.sum(axis=1) / np.maximum(count, 1))
    worst = np.where(seen, distance, -np.inf).max(axis=1)
    return MarkerErrors(
        distance,
        float(np.sqrt(squared.sum() / seen.sum())),
        np.where(count > 0, rms, np.nan),
        np.where(count > 0, worst, np.nan),
    )


def _detect_top_impact(data: PreviewData) -> tuple[int, int]:
    """Top is the slowest sample before peak speed; impact returns to address.

    Uses the quickest captured marker (the club end), gaps interpolated.
    """
    t = data.frames.time_s
    valid = data.valid()
    target = data.frames.target_markers_m
    tracks = [
        np.stack([np.interp(t, t[seen], target[seen, k, a]) for a in range(3)], 1)
        for k, seen in enumerate(valid.T)
        if seen.sum() >= 2
    ]
    if not tracks:
        raise ValueError("no marker is captured often enough to find swing events")
    speeds = [np.linalg.norm(np.gradient(p, t, axis=0), axis=1) for p in tracks]
    best = int(np.argmax([np.percentile(v, 98) for v in speeds]))
    head, speed = tracks[best], speeds[best]
    peak = max(2, int(detect_impact_index(t, head)))
    start = int(np.argmax(speed > 0.1 * speed[peak]))
    # Skip the first half of the motion so the takeaway is not read as the top.
    low = min((start + peak) // 2, peak - 1)
    top = low + int(np.argmin(speed[low:peak]))
    away = np.linalg.norm(head[top + 1 :] - head[0], axis=1)
    return top, top + 1 + int(np.argmin(away))


def key_frames(
    data: PreviewData, overrides: Mapping[str, int] | None = None
) -> tuple[dict[str, int], str]:
    """Frame of each of :data:`EVENTS` and where top and impact came from.

    ``overrides`` beat the results file, which beats detection.
    """
    count = data.frames.frame_count
    given = dict(overrides or {})
    for name, index in given.items():
        if name not in EVENTS or not 0 <= index < count:
            raise ValueError(f"event {name!r}={index}: frame must be 0..{count - 1}")
    stored = {
        n: int(i) for n, i in data.events.items() if n in EVENTS and 0 <= i < count
    }
    frames = {"address": 0, "finish": count - 1, **stored, **given}
    if {"top", "impact"} <= given.keys():
        source = "supplied"
    elif {"top", "impact"} <= frames.keys():
        source = "from the results file"
    else:
        top, impact = _detect_top_impact(data)
        frames = {"top": top, "impact": impact, **frames}
        source = "estimated from the fastest marker"
    return {name: frames[name] for name in EVENTS}, source


def view_axes(
    data: PreviewData, *, left_handed: bool | None = None
) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """Screen ``(right, up)`` axes per view, from paired left/right markers."""
    lefty = data.left_handed if left_handed is None else left_handed
    index = {label: k for k, label in enumerate(data.labels)}
    address = data.frames.target_markers_m[0]
    lateral: NDArray[np.float64] = np.zeros(3)
    for label, k in index.items():
        if label.startswith("L"):
            other = index.get("R" + label[1:])
        else:
            other = index.get(label.replace("Left", "Right"))
        if other is not None and other != k:
            lateral += np.nan_to_num(address[k] - address[other])
    lateral[2] = 0.0
    norm = float(np.linalg.norm(lateral))
    fallback = np.array([-1.0 if lefty else 1.0, 0.0, 0.0])
    lateral = lateral / norm if norm > 1e-9 else fallback
    target = -lateral if lefty else lateral
    return {
        "face_on": (lateral, _UP),
        "down_the_line": (np.cross(target, _UP), _UP),
    }


def failed_checks(receipt: Mapping[str, Any] | None) -> list[str] | None:
    """Gates the receipt fails or does not measure; ``None`` without a receipt."""
    if receipt is None:
        return None
    from src.shared.python.motion_matching.acceptance import GateStatus, evaluate

    lines = []
    for gate in evaluate(receipt).gates:
        if gate.status not in (GateStatus.FAILED, GateStatus.MISSING):
            continue
        detail = gate.reason or gate.status.value
        if gate.measured is not None:
            detail = f"{gate.measured:.4g} {gate.unit} (limit {gate.threshold:.4g})"
        lines.append(f"{gate.name}: {detail}")
    return lines


def _check_text(failed: list[str] | None) -> str:
    if failed is None:
        return "Checks: not run (no receipt)"
    shown = [line[:90] for line in failed[:6]]
    if len(failed) > len(shown):
        shown.append(f"... and {len(failed) - len(shown)} more (see summary.json)")
    return "\n".join([f"FAILED OR MISSING CHECKS ({len(failed)}):", *shown])


class _Painter:
    """Draws match frames into matplotlib figures with one fixed scale."""

    def __init__(self, data: PreviewData, left_handed: bool | None) -> None:
        self.data = data
        self.views = view_axes(data, left_handed=left_handed)
        self.valid = data.valid()
        points = data.frames.target_markers_m[self.valid]
        self.centre = (points.min(axis=0) + points.max(axis=0)) / 2.0
        self.half = float(np.ptp(points, axis=0).max()) / 2 + 0.15

    def draw(self, ax: Any, view: str, frame: int, title: str) -> None:
        """Captured (circles) against model (crosses), joined by error lines."""
        axes = np.stack(self.views[view])
        seen = self.valid[frame]
        source = self.data.frames
        capture = (source.target_markers_m[frame][seen] - self.centre) @ axes.T
        model = (source.model_markers_m[frame][seen] - self.centre) @ axes.T
        ax.clear()
        for a, b in zip(capture, model, strict=True):
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#d62728", linewidth=1)
        ax.scatter(*capture.T, s=28, facecolors="none", edgecolors="black")
        ax.scatter(*model.T, s=22, marker="x", color="#1f77b4")
        ax.set(xlim=(-self.half, self.half), ylim=(-self.half, self.half))
        ax.set(aspect="equal", xticks=[], yticks=[])
        ax.set_title(title, fontsize=10)
        mark = {"ha": "center", "va": "center", "rotation": 30, "alpha": 0.18}
        ax.text(0.5, 0.5, "PREVIEW", transform=ax.transAxes, fontsize=44, **mark)


def _figure(columns: int, rows: int) -> tuple[Any, Any]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    height = 5.0 * rows + 2.6
    figure = Figure(figsize=(5.0 * columns, height), dpi=100)
    FigureCanvasAgg(figure)
    grid = figure.subplots(rows, columns, squeeze=False)
    figure.subplots_adjust(0.02, 1.7 / height, 0.98, 1 - 0.8 / height, 0.05)
    figure.suptitle(f"{STAMP}  (o capture, x model)", fontsize=11, color="#b00000")
    return figure, grid


def _save(figure: Any, footer: str, path: Path) -> Path:
    figure.text(0.02, 0.01, footer, fontsize=8, va="bottom")
    figure.savefig(path)
    return path


def _write_clip(painter: _Painter, path: Path) -> Path:
    from src.shared.python.motion_matching.export import write_video_frames

    times = painter.data.frames.time_s
    figure, grid = _figure(len(VIEWS), 1)
    images = []
    for frame in np.unique(np.linspace(0, len(times) - 1, 60).round().astype(int)):
        for ax, view in zip(grid[0], VIEWS, strict=True):
            painter.draw(ax, view, int(frame), f"{view} t={times[frame]:.2f} s")
        figure.canvas.draw()
        images.append(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy())
    return write_video_frames(images, path, 20)


def render_preview(
    results: Path | str,
    out_dir: Path | str,
    *,
    receipt: Path | str | None = None,
    events: Mapping[str, int] | None = None,
    left_handed: bool | None = None,
    clip: str | None = None,
) -> tuple[tuple[Path, ...], Mapping[str, Any]]:
    """Write the stills, a contact sheet, ``summary.json`` and an optional clip.

    ``receipt`` defaults to ``receipt.json`` beside ``results`` when present.
    Returns the files written and the summary. Raises ``ValueError`` for
    unplayable results, bad events or ``clip``.
    """
    if clip not in (None, "mp4", "gif"):
        raise ValueError(f"clip must be 'mp4' or 'gif', got {clip!r}")
    data = load_preview_data(results)
    frames, event_source = key_frames(data, events)
    sibling = Path(results).with_name("receipt.json")
    if receipt is None and sibling.is_file():
        receipt = sibling
    failed = failed_checks(
        None if receipt is None else json.loads(Path(receipt).read_text("utf-8"))
    )
    errors = marker_errors(data)
    painter = _Painter(data, left_handed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    note = f"Top and impact: {event_source}.\n{_check_text(failed)}"
    files: list[Path] = []
    sheet, sheet_grid = _figure(len(EVENTS), len(VIEWS))
    per_event = {}
    for column, (name, frame) in enumerate(frames.items()):
        rms = float(errors.frame_rms_mm[frame])
        worst = float(errors.frame_max_mm[frame])
        per_event[name] = {"frame": frame, "rms_mm": rms, "max_mm": worst}
        row_mm = errors.distance_mm[frame]
        label = data.labels[int(np.nanargmax(row_mm))] if rms == rms else "none"
        numbers = f"RMS {rms:.1f} mm, worst {worst:.1f} mm ({label})"
        title = f"{name} - frame {frame}, RMS {rms:.1f} mm"
        for row, view in enumerate(VIEWS):
            figure, grid = _figure(1, 1)
            painter.draw(grid[0][0], view, frame, f"{view}: {title}")
            footer = f"{numbers}; swing RMS {errors.overall_rms_mm:.1f} mm\n{note}"
            files.append(_save(figure, footer, out / f"{name}_{view}.png"))
            painter.draw(sheet_grid[row][column], view, frame, f"{view}: {title}")
    footer = f"swing RMS {errors.overall_rms_mm:.1f} mm. {note}"
    files.append(_save(sheet, footer, out / "sheet.png"))
    if clip is not None:
        files.append(_write_clip(painter, out / f"preview.{clip}"))

    summary = {
        "stamp": STAMP,
        "overall_rms_mm": errors.overall_rms_mm,
        "events": per_event,
        "event_source": event_source,
        "failed_checks": failed,
    }
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return (*files, summary_path), summary
