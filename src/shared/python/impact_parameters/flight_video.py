"""Animated ball-flight video of a showpiece render (SHOW-C7, #14563).

The animated side/top card of a :class:`~.flight_report.FlightSummary`: the
ball travels the reported trajectory over its reported times, with the still
card's impact overlay.  Frame times come from the shared
:class:`~video_timing.frame_schedule.FrameSchedule`; the MP4 is written by the
shared H.264-first :class:`~video_codec.mp4_writer.Mp4Writer`.

The video stays off-repo (SHOW privacy rule).  :class:`FlightVideo` is the
committable receipt: the SHA-256 of the file and of the input trajectory
identify a render without carrying it.

Design by Contract:
    Preconditions: ``fps`` and the frame size are positive; an animated flight
    has one finite, strictly increasing time per trajectory point.
    Postconditions: a returned receipt names a non-empty file whose recorded
    SHA-256 is its digest, with one frame per scheduled time (a held,
    annotated card when the flight is not valid).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.contracts import ensure, require
from src.shared.python.video_codec.mp4_writer import Mp4Writer
from src.shared.python.video_timing.frame_schedule import FrameSchedule

from .conditions import ImpactConditions
from .flight_report import FlightSummary, overlay_lines

#: Pixels per inch of the drawn frames (fixed canvas density).
FRAME_DPI = 100
#: Default video rate, frames per second.
DEFAULT_VIDEO_FPS = 30.0
#: Default frame size, ``(width, height)`` pixels.
DEFAULT_VIDEO_SIZE = (960, 540)
#: Seconds a non-valid flight is held as one annotated card.
INVALID_HOLD_S = 1.0
#: Fraction of the trajectory extent added as axis margin.
AXIS_MARGIN_FRACTION = 0.05
#: Smallest axis span drawn, so a flat track is not a zero-height axis.
MIN_AXIS_SPAN_M = 1.0
#: Fraction of the canvas height kept for the text overlay.
OVERLAY_HEIGHT_FRACTION = 0.16
#: Bytes read per hashing step.
_HASH_CHUNK = 1 << 20
#: ``FlightSummary`` axis drawn on each panel: (horizontal, vertical, y label).
_VIEWS = ((0, 2, "height (m)"), (0, 1, "right of target (m)"))


@dataclass(frozen=True)
class FlightVideo:
    """Receipt of one rendered flight video (the video itself stays off-repo).

    ``duration_s`` is the playback duration, ``frames / fps`` (the schedule
    includes both the launch and the landing frame).
    """

    path: Path
    frames: int
    fps: float
    duration_s: float
    sha256: str
    codec: str
    valid: bool
    caption: tuple[str, ...]
    trajectory_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Committable manifest record (file name only, no host path)."""
        return {
            "path": self.path.name,
            "frames": self.frames,
            "fps": self.fps,
            "duration_s": self.duration_s,
            "sha256": self.sha256,
            "codec": self.codec,
            "flight_valid": self.valid,
            "trajectory_sha256": self.trajectory_sha256,
            "caption": list(self.caption),
        }


def file_sha256(path: str | Path) -> str:
    """SHA-256 hex digest of the bytes of ``path``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trajectory_sha256(trajectory: np.ndarray) -> str:
    """SHA-256 of a trajectory's float64 bytes (array identity)."""
    bytes_ = np.ascontiguousarray(np.asarray(trajectory, dtype=float)).tobytes()
    return hashlib.sha256(bytes_).hexdigest()


def frame_schedule(
    flight: FlightSummary, fps: float = DEFAULT_VIDEO_FPS
) -> FrameSchedule:
    """Frame times of ``flight`` at ``fps`` (``ValueError`` without usable times)."""
    require(math.isfinite(fps) and fps > 0.0, "fps must be positive and finite", fps)
    times: np.ndarray | None = flight.times_s
    require(times is not None, "flight has no per-point times to animate", flight)
    return FrameSchedule(np.asarray(times, dtype=float), fps=fps)


def _axis_limits(values: np.ndarray) -> tuple[float, float]:
    """Padded limits of ``values`` (at least :data:`MIN_AXIS_SPAN_M` wide)."""
    lo, hi = float(values.min()), float(values.max())
    pad = AXIS_MARGIN_FRACTION * max(hi - lo, MIN_AXIS_SPAN_M)
    return lo - pad, hi + pad


def _canvas(size: tuple[int, int]) -> Any:
    """A headless Agg figure of ``size`` pixels (never touches the pyplot backend)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    width, height = size
    fig = Figure(figsize=(width / FRAME_DPI, height / FRAME_DPI), dpi=FRAME_DPI)
    FigureCanvasAgg(fig)
    return fig


def _rgb(fig: Any) -> np.ndarray:
    """RGB ``uint8`` pixels of a drawn figure."""
    fig.canvas.draw()
    return np.array(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], dtype=np.uint8)


def _draw_flight_frame(
    flight: FlightSummary,
    positions: np.ndarray,
    index: int,
    when_s: float,
    lines: list[str],
    size: tuple[int, int],
) -> np.ndarray:
    """One side/top frame: full path faint, travelled path bold, ball at ``index``."""
    path, ball = np.asarray(flight.trajectory_m, dtype=float), positions[index]
    fig = _canvas(size)
    axes = fig.subplots(2, 1, height_ratios=(2, 1))
    for ax, (h, v, label) in zip(np.atleast_1d(axes), _VIEWS, strict=True):
        sign = -1.0 if v == 1 else 1.0  # y is left of target; draw right of it
        ax.plot(path[:, h], sign * path[:, v], color="0.8", lw=1.0)
        ax.plot(path[: index + 1, h], sign * path[: index + 1, v], lw=2.0)
        ax.plot(ball[h], sign * ball[v], "o", color="black", ms=6)
        ax.set_xlim(*_axis_limits(path[:, h]))
        ax.set_ylim(*_axis_limits(sign * path[:, v]))
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_title(
        f"{lines[0]}   t = {when_s:.2f} s of {flight.flight_time_s:.2f} s", fontsize=9
    )
    axes[-1].set_xlabel("down-range (m)")
    fig.text(
        0.01, 0.01, "\n".join(lines[1:]), family="monospace", fontsize=8, va="bottom"
    )
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=OVERLAY_HEIGHT_FRACTION)
    return _rgb(fig)


def _draw_invalid_card(
    flight: FlightSummary,
    conditions: ImpactConditions,
    title: str,
    size: tuple[int, int],
) -> np.ndarray:
    """Held card for a flight outside the model's validity: the reason, no ball."""
    fig = _canvas(size)
    reason = flight.invalid_reason or "flight outside the model's validity"
    for y, text, font in (
        (0.55, "FLIGHT NOT SHOWN", 16),
        (0.45, reason, 9),
    ):
        fig.text(
            0.5, y, text, ha="center", va="center", color="firebrick", fontsize=font
        )
    caption = "\n".join(overlay_lines(title, conditions, flight))
    fig.text(0.01, 0.01, caption, family="monospace", fontsize=8, va="bottom")
    return _rgb(fig)


def flight_frames(
    flight: FlightSummary,
    conditions: ImpactConditions,
    title: str,
    *,
    fps: float = DEFAULT_VIDEO_FPS,
    size: tuple[int, int] = DEFAULT_VIDEO_SIZE,
) -> Iterator[np.ndarray]:
    """RGB frames of the animated card (a held card when the flight is invalid)."""
    require(math.isfinite(fps) and fps > 0.0, "fps must be positive and finite", fps)
    require(len(size) == 2 and min(size) > 0, "size must be (width, height) > 0", size)
    if not flight.valid:
        card = _draw_invalid_card(flight, conditions, title, size)
        for _ in range(max(1, int(round(fps * INVALID_HOLD_S)))):
            yield card
        return
    schedule = frame_schedule(flight, fps)
    positions = schedule.interpolate(np.asarray(flight.trajectory_m, dtype=float))
    lines = overlay_lines(title, conditions, flight)
    for index, when_s in enumerate(schedule.sample_times_s):
        yield _draw_flight_frame(flight, positions, index, float(when_s), lines, size)


def write_mp4(
    frames: Iterator[np.ndarray], path: Path, fps: float, size: tuple[int, int]
) -> tuple[str, int]:
    """Write RGB ``frames`` to ``path`` via the shared writer; ``(codec, count)``."""
    writer = Mp4Writer(path, fps, size)
    require(writer.isOpened(), "no MP4 writer could be opened", path)
    count = 0
    try:
        for frame in frames:
            require(
                frame.dtype == np.uint8 and frame.shape == (size[1], size[0], 3),
                "frame must be uint8 (height, width, 3)",
                frame.shape,
            )
            writer.write(np.ascontiguousarray(frame[:, :, ::-1]))  # RGB -> BGR
            count += 1
    finally:
        writer.release()
    return writer.codec, count


def render_flight_video(
    flight: FlightSummary,
    conditions: ImpactConditions,
    title: str,
    out_path: str | Path,
    *,
    fps: float = DEFAULT_VIDEO_FPS,
    size: tuple[int, int] = DEFAULT_VIDEO_SIZE,
) -> FlightVideo:
    """Render the animated flight card to ``out_path`` (``.mp4``) and receipt it."""
    path = Path(out_path)
    require(path.suffix.lower() == ".mp4", "out_path must be an .mp4 file", path)
    require(len(size) == 2 and min(size) > 0, "size must be (width, height) > 0", size)
    path.parent.mkdir(parents=True, exist_ok=True)
    codec, frames = write_mp4(
        flight_frames(flight, conditions, title, fps=fps, size=size), path, fps, size
    )
    digest = file_sha256(path)
    ensure(path.stat().st_size > 0, "video file must be non-empty", path)
    return FlightVideo(
        path=path,
        frames=frames,
        fps=float(fps),
        duration_s=frames / fps,
        sha256=digest,
        codec=codec,
        valid=flight.valid,
        caption=tuple(overlay_lines(title, conditions, flight)),
        trajectory_sha256=trajectory_sha256(flight.trajectory_m),
    )
