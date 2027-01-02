"""One video per package: matched figures plus absolute and normalised traces."""
# fmt: off

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg

from src.shared.python.swing_comparison.kinetics_pair import Swing, sample

from .packages import KINDS, Package

COLOURS = ("#e4572e", "#1770aa")
VIEWS = (("Face-on", 1, -1.0), ("Down-the-line", 0, 1.0))  # title, world axis, sign


def _bones(swing: Swing, frames: np.ndarray) -> np.ndarray:
    """(samples, bones, 2 ends, 3): skeleton links plus the club."""
    d = swing.data
    points = sample(d["body_pos"], frames)
    links = [points[:, [parent, child]]
             for child, parent in enumerate(d["body_parent"]) if parent >= 0]
    club = np.stack([sample(d["hands_pos"], frames), sample(d["face_pos"], frames)], 1)
    return np.stack([*links, club], 1)


def _arrows(package: Package, swings, frames) -> tuple[list, list, float | None]:
    """Arrow tails and tips drawn with one scale over finite samples only.

    A sample is drawable when both its tail and its vector length are finite.
    The shared peak is the largest length among drawable samples, or ``None``
    when none remain in either swing; non-drawable tips are NaN so nothing is
    drawn for them.
    """
    def pick(swing: Swing, spec: str) -> np.ndarray:
        name, _, joint = spec.partition(":")
        return swing.joint(name, joint) if joint else np.asarray(swing.data[name])

    tail, vector = ([sample(pick(s, spec), f) for s, f in zip(swings, frames, strict=True)]
                    for spec in package.arrow or ())
    lengths = [np.linalg.norm(v, axis=1) for v in vector]
    drawable = [np.isfinite(t).all(1) & np.isfinite(n)
                for t, n in zip(tail, lengths, strict=True)]
    peaks = [float(n[ok].max()) for n, ok in zip(lengths, drawable, strict=True) if ok.any()]
    peak = max(peaks) if peaks else None
    scale = max(peak, 1e-9) if peak is not None else 1.0
    tips = [np.where(ok[:, None], t + 0.9 * v / scale, np.nan)
            for t, v, ok in zip(tail, vector, drawable, strict=True)]
    return tail, tips, peak


def _arrow_caption(peak: float | None) -> str:
    """Caption for the shared arrow scale, or that none is available."""
    if peak is None:
        return "Arrow: unavailable (no finite load sample)"
    return f"Arrow: 0.9 m = {peak:.0f} N (same for both)"


def _shade(axis, time: np.ndarray, rejected: np.ndarray, colour: str) -> None:
    """Shade each rejected sample's own interval, so an isolated one stays visible."""
    middles = (time[1:] + time[:-1]) / 2
    edges = np.concatenate([time[:1], middles, time[-1:]])
    axis.fill_between(np.repeat(edges, 2)[1:-1], 0, 1, where=np.repeat(rejected, 2),
                      transform=axis.get_xaxis_transform(), color=colour, alpha=0.18)


def _traces(fig, grid, package: Package, swings, frames, time) -> list:
    cursors = []
    for row, channel in enumerate(package.channels):
        for column, normalised in ((2, False), (3, True)):
            axis = fig.add_subplot(grid[row, column])
            for swing, at, colour in zip(swings, frames, COLOURS, strict=True):
                values = channel.sampled(swing, at, normalised)
                axis.plot(time, values, color=colour, lw=2)
                _shade(axis, time, ~swing.valid(at) | ~np.isfinite(values), colour)
            unit = KINDS[channel.kind][2 if normalised else 0]
            axis.set_title(f"{channel.label} [{unit}]", fontsize=12)
            axis.grid(alpha=0.3)
            cursors.append(axis.axvline(time[0], color="black", lw=1))
    return cursors


def _limit(values: np.ndarray, low: float, high: float) -> tuple[float, float]:
    """Axis limits from finite values only; a unit box when none remain."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return (-1.0, 1.0)
    return (float(finite.min()) - low, float(finite.max()) + high)


def _figures(fig, grid, bones: list) -> list:
    """Both swings in each view on shared finite limits; returns the artists."""
    everything = np.concatenate([b.reshape(-1, 3) for b in bones])
    moving = []
    for column, (title, world, sign) in enumerate(VIEWS):
        axis = fig.add_subplot(grid[:, column])
        across = sign * everything[:, world]
        axis.set(title=title, aspect="equal", xticks=[], yticks=[],
                 xlim=_limit(across, 0.2, 0.2),
                 ylim=_limit(everything[:, 2], 0.1, 0.3))
        for i, colour in enumerate(COLOURS):
            lines = [axis.plot([], [], color=colour, lw=3, alpha=0.75)[0] for _ in bones[i][0]]
            force = axis.plot([], [], color=colour, lw=5, marker="o", markevery=[-1])[0]
            moving.append((i, world, sign, lines, force))
    return moving


def render_package(
    package: Package, swings: tuple[Swing, ...], frames: tuple[np.ndarray, ...],
    clock: np.ndarray, note: str, out: Path,
) -> Path:
    """Write ``<key>_<title>.mp4``; both swings share scales, colours and camera."""
    import imageio_ffmpeg

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    grid = fig.add_gridspec(
        len(package.channels), 4, width_ratios=(1.1, 1.1, 2.2, 2.2),
        left=0.02, right=0.99, top=0.88, bottom=0.10, wspace=0.18, hspace=0.45)
    fig.suptitle(package.title, fontsize=22)
    fig.text(0.5, 0.015, note, ha="center", fontsize=11, wrap=True)
    for i, swing in enumerate(swings):
        fig.text(0.02 + 0.2 * i, 0.93, swing.label, color=COLOURS[i], fontsize=18)
    time = clock - np.interp(
        swings[1].event("impact"), np.arange(len(swings[1].data["t"])), swings[1].data["t"])
    cursors = _traces(fig, grid, package, swings, frames, time)
    bones = [_bones(s, f) for s, f in zip(swings, frames, strict=True)]
    arrows = _arrows(package, swings, frames) if package.arrow else None
    if arrows:
        fig.text(0.02, 0.07, _arrow_caption(arrows[2]))
    moving = _figures(fig, grid, bones)
    fig.text(0.98, 0.93, "Shaded: excluded, nonfinite, residual over 50 N or untrusted",
             ha="right", fontsize=11)
    stamp = fig.text(0.98, 0.955, "", ha="right", fontsize=14)
    animated = [stamp, *cursors, *(a for *_, lines, f in moving for a in [*lines, f])]
    for artist in animated:
        artist.set_animated(True)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    name = package.title.translate(str.maketrans(" ", "_", ",()"))
    path = out / f"{package.key}_{name}.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(path), (1920, 1080), fps=30, pix_fmt_in="rgba", quality=7,
        macro_block_size=8)
    writer.send(None)
    for k, now in enumerate(time):
        canvas.restore_region(background)
        for i, world, sign, lines, force in moving:
            for line, bone in zip(lines, bones[i][k], strict=True):
                line.set_data(sign * bone[:, world], bone[:, 2])
            if arrows:
                ends = np.stack([arrows[0][i][k], arrows[1][i][k]])
                force.set_data(sign * ends[:, world], ends[:, 2])
        for cursor in cursors:
            cursor.set_xdata([now, now])
        stamp.set_text(f"{now:+.3f} s from impact (reference clock)")
        for artist in animated:
            fig.draw_artist(artist)
        writer.send(canvas.buffer_rgba())
    writer.close()
    plt.close(fig)
    return path
