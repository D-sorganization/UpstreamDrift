"""One video per package: matched figures plus absolute and normalised traces."""
# fmt: off

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg

from src.shared.python.swing_comparison.kinetics_pair import Swing, sample

from .golfers import VIEWS as CAMERAS
from .golfers import GolferPanels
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


def _arrows(package: Package, swings, frames) -> tuple[list, list, float]:
    """Arrow tails and tips drawn with one scale for both swings."""
    def pick(swing: Swing, spec: str) -> np.ndarray:
        name, _, joint = spec.partition(":")
        return swing.joint(name, joint) if joint else np.asarray(swing.data[name])

    tail, vector = ([sample(pick(s, spec), f) for s, f in zip(swings, frames, strict=True)]
                    for spec in package.arrow or ())
    sizes = np.concatenate([np.linalg.norm(v, axis=1) for v in vector])
    # A few late load spikes must not shrink every other arrow to nothing.
    full = max(float(np.percentile(sizes, 90)), 1e-9)
    tips = [
        t + v * (0.9 / full) * np.minimum(1.0, (1.5 / 0.9) * full
             / np.maximum(np.linalg.norm(v, axis=1), 1e-9))[:, None]
        for t, v in zip(tail, vector, strict=True)
    ]
    return tail, tips, full


def _traces(fig, grid, package: Package, swings, frames, time) -> list:
    cursors = []
    for row, channel in enumerate(package.channels):
        for column, normalised in ((2, False), (3, True)):
            axis = fig.add_subplot(grid[row, column + grid.ncols - 4])
            for swing, at, colour in zip(swings, frames, COLOURS, strict=True):
                series = channel.normalised(swing) if normalised else channel.values(swing)
                axis.plot(time, sample(series, at), color=colour, lw=2)
                axis.fill_between(time, 0, 1, where=sample(swing.over_limit(), at) > 0.5,
                                  transform=axis.get_xaxis_transform(), color=colour, alpha=0.18)
            unit = KINDS[channel.kind][2 if normalised else 0]
            axis.set_title(f"{channel.label} [{unit}]", fontsize=16)
            axis.tick_params(labelsize=14)
            axis.grid(alpha=0.3)
            cursors.append(axis.axvline(time[0], color="black", lw=1))
    return cursors


def _figures(fig, grid, bones: list) -> list:
    """Both swings in each view on shared limits; returns the moving artists."""
    everything = np.concatenate([b.reshape(-1, 3) for b in bones])
    moving = []
    for column, (title, world, sign) in enumerate(VIEWS):
        axis = fig.add_subplot(grid[:, column])
        across = sign * everything[:, world]
        axis.set(title=title, aspect="equal", xticks=[], yticks=[],
                 xlim=(across.min() - 0.2, across.max() + 0.2),
                 ylim=(everything[:, 2].min() - 0.1, everything[:, 2].max() + 0.3))
        for i, colour in enumerate(COLOURS):
            lines = [axis.plot([], [], color=colour, lw=3, alpha=0.75)[0] for _ in bones[i][0]]
            force = axis.plot([], [], color=colour, lw=5, marker="o", markevery=[-1])[0]
            moving.append((i, world, sign, lines, force))
    return moving


def _pictures(fig, panels: GolferPanels, swings) -> list:
    """A 2 by 2 grid of golfers: views down, swings across."""
    slots = []
    for row, (title, _) in enumerate(CAMERAS):
        for i in range(len(swings)):
            axis = fig.add_axes((0.004 + 0.230 * i, 0.495 - 0.405 * row, 0.229, 0.394))
            axis.set_axis_off()
            image = axis.imshow(panels.image(i, row, 0))
            label = axis.text(0.03, 0.95, f"{title}", transform=axis.transAxes,
                              color="white", fontsize=16, va="top")
            slots.append((i, row, image, label))
    return slots


def render_package(
    package: Package, swings: tuple[Swing, ...], frames: tuple[np.ndarray, ...],
    clock: np.ndarray, note: str, out: Path, panels: GolferPanels | None = None,
) -> Path:
    """Write ``<key>_<title>.mp4``; both swings share scales, colours and camera."""
    import imageio_ffmpeg

    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    grid = fig.add_gridspec(
        len(package.channels), 4 if panels is None else 2,
        width_ratios=(1.1, 1.1, 2.2, 2.2) if panels is None else (1, 1),
        left=0.02 if panels is None else 0.515, right=0.99, top=0.865,
        bottom=0.10, wspace=0.18, hspace=0.45)
    fig.suptitle(package.title, fontsize=30)
    fig.text(0.5, 0.012, note, ha="center", fontsize=17, wrap=True)
    for i, swing in enumerate(swings):
        fig.text(0.02 + 0.23 * i, 0.895, swing.label, color=COLOURS[i], fontsize=22)
    time = clock - np.interp(
        swings[1].event("impact"), np.arange(len(swings[1].data["t"])), swings[1].data["t"])
    cursors = _traces(fig, grid, package, swings, frames, time)
    bones = [_bones(s, f) for s, f in zip(swings, frames, strict=True)]
    arrows = _arrows(package, swings, frames) if package.arrow else None
    if arrows:
        fig.text(0.02, 0.062, f"Arrow 0.9 m = {arrows[2]:.0f} N, capped at 1.5 m",
                 fontsize=16)
    moving = [] if panels else _figures(fig, grid, bones)
    pictures = _pictures(fig, panels, swings) if panels else []
    fig.text(0.99, 0.905, "Shaded: that swing fails the force check (over 50 N)",
             ha="right", fontsize=17)
    stamp = fig.text(0.99, 0.935, "", ha="right", fontsize=18)
    animated = [stamp, *cursors, *(a for *_, lines, f in moving for a in [*lines, f])]
    animated += [x for *_, image, label in pictures for x in (image, label)]
    for artist in animated:
        artist.set_animated(True)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    name = package.title.translate(str.maketrans(" ", "_", ",()"))
    path = out / f"{package.key}_{name}.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(path), (1920, 1080), fps=15 if panels else 30, pix_fmt_in="rgba", quality=7,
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
        for i, view, image, _ in pictures:
            arrow = None
            if arrows:
                arrow = (arrows[0][i][k], arrows[1][i][k], COLOURS[i])
            image.set_data(panels.image(i, view, k, arrow))
        for cursor in cursors:
            cursor.set_xdata([now, now])
        stamp.set_text(f"{now:+.3f} s from impact (reference clock)")
        for artist in animated:
            fig.draw_artist(artist)
        writer.send(canvas.buffer_rgba())
    writer.close()
    plt.close(fig)
    return path
