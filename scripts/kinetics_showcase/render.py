"""Draw chart panels with a moving time cursor and encode them as an MP4."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from scripts.kinetics_showcase.videos import Panel
from src.shared.python.impact_parameters.flight_video import write_mp4
from src.shared.python.video_timing.frame_schedule import FrameSchedule

NOTE = "Computed from a model and its motion, not measured. ZTCF is instantaneous."
FPS = 30.0
SIZE = (1280, 720)


def frames(
    title: str, t: np.ndarray, panels: Sequence[Panel], cursor_times: np.ndarray
) -> Iterator[np.ndarray]:
    """RGB frames of :data:`SIZE` pixels, one per cursor time."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12.8, 7.2), dpi=100)
    canvas = FigureCanvasAgg(figure)
    figure.set_layout_engine("constrained")
    figure.suptitle(title, fontsize=16)
    figure.supxlabel(f"Time (s)\n{NOTE}", fontsize=9)
    axes = figure.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    for axis, panel in zip(axes, panels, strict=True):
        for i, (name, values) in enumerate(panel.series.items()):
            axis.plot(t, values, ("-", "--", ":")[i // 10 % 3], label=name)
        axis.set(title=panel.title, ylabel=panel.ylabel, xlim=(t[0], t[-1]))
        axis.grid(alpha=0.3)
        columns = 1 + (len(panel.series) - 1) // 9
        axis.legend(loc="upper left", bbox_to_anchor=(1, 1), ncols=columns, fontsize=7)
    cursors = [axis.axvline(t[0], color="black") for axis in axes]
    canvas.draw()
    figure.set_layout_engine("none")
    for now in cursor_times:
        for cursor in cursors:
            cursor.set_xdata([now, now])
        canvas.draw()
        yield np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def render(
    title: str, t: np.ndarray, panels: Sequence[Panel], path: Path, slowdown: float
) -> int:
    """Return the frame count; ``path`` exists only if every frame was written."""
    times = FrameSchedule(t, fps=FPS, speed=1.0 / slowdown).sample_times_s
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.stem}.part{path.suffix}")
    try:
        _, count = write_mp4(frames(title, t, panels, times), partial, FPS, SIZE)
        partial.rename(path)
    finally:
        partial.unlink(missing_ok=True)
    return count
