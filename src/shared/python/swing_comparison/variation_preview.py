"""Matched flexible-shaft previews from v1 samples and model-specific projection."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.shared.python.video_codec import Mp4Writer

from .variation import SwingSample, SwingVariationBundle, SwingVariationSet
from .variation_view import FIXTURE_WATERMARK

NAMES = ("baseline", "125mph", "longer", "shorter")
EVENTS = (0, 60, 96, 120)
Point = tuple[float, float]
_font = lru_cache(maxsize=10)(ImageFont.load_default)


@dataclass(frozen=True)
class Pose:
    """Projected shaft stations (grip first), body path in metres and grip force in N."""

    shaft: tuple[Point, ...]
    body: tuple[Point, ...]
    force: Point | None = None


Project = Callable[[SwingVariationBundle, SwingSample], Pose]
Approve = Callable[[SwingVariationBundle], bool]


@dataclass(frozen=True)
class _Track:
    shaft: np.ndarray
    body: np.ndarray
    force: np.ndarray | None
    torque: np.ndarray | None


def _align(run: SwingVariationBundle, project: Project) -> _Track | None:
    rows = run.samples
    top, hit = run.top_index, run.impact_index
    if top is None or hit is None or rows[0].shaft_q is None:
        return None
    phase = np.array([s.phase for s in rows])
    grid = np.interp(np.arange(121), EVENTS, phase[[0, top, hit, -1]])
    poses = [project(run, s) for s in rows]

    def align(values: list[object], minimum: int = 0) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if not np.isfinite(array).all() or (
            minimum
            and (array.ndim != 3 or array.shape[1] < minimum or array.shape[2] != 2)
        ):
            raise ValueError("Invalid projected geometry")
        return np.apply_along_axis(lambda v: np.interp(grid, phase, v), 0, array)

    forces = [p.force for p in poses]
    if any(f is not None and len(f) != 2 for f in forces):
        raise ValueError("Expected two grip force components")
    return _Track(
        align([p.shaft for p in poses], 3),
        align([p.body for p in poses], 2),
        align(list(forces)) if any(f is not None for f in forces) else None,
        np.abs(align([s.loads.joint_torques_nm for s in rows if s.loads])).max(axis=1)
        if rows[0].loads
        else None,
    )


@dataclass(frozen=True)
class Movie:
    """Four synchronized tracks sharing a single orthographic view and load scales."""

    runs: SwingVariationSet
    tracks: tuple[_Track | None, ...]
    stamp: str
    peak_nm: float
    peak_n: float
    center: np.ndarray
    scale: float

    def caption(self, i: int) -> str:
        """Return the status or the reason for suppressing a missing trajectory."""
        run = self.runs.bundles[i]
        if not run.samples:
            return "no data — solver failed"
        if self.tracks[i] is None:
            return "no shaft data — kinematic preview only"
        return f"{run.achieved_chs_mph:.1f} mph   /   {run.validity.value}"


def prepare(
    runs: SwingVariationSet, project: Project, *, approve: Approve | None = None
) -> Movie:
    """Validate preset order. Only individually approved solver results can go live."""
    runs = SwingVariationSet.model_validate(runs.model_dump(warnings=False))
    group = runs.bundles
    if (
        tuple(b.arc_length_scale for b in group) != (1, 1, 1.12, 0.88)
        or len({b.shaft_model_id for b in group}) != 1
        or (
            group[1].achieved_chs_mph is not None
            and not 124.9 <= group[1].achieved_chs_mph <= 125.1
        )
    ):
        raise ValueError("Expected matched baseline, 125mph, longer, shorter presets")
    stamp = (
        FIXTURE_WATERMARK
        if any(b.source == "fixture" for b in group)
        else "PREVIEW ONLY"
    )
    if approve is not None:
        if not all(
            b.source == "solver"
            and b.samples
            and b.samples[0].loads
            and approve(b) is True
            for b in group
        ):
            raise ValueError("All four live solver bundles need loads and acceptance")
        stamp = ""
    tracks = tuple(_align(b, project) for b in group)
    valid = [t for t in tracks if t]
    points = [a.reshape(-1, 2) for t in valid for a in (t.shaft, t.body)]
    cloud = np.concatenate(points) if points else np.zeros((1, 2))
    bounds = np.ptp(cloud, axis=0)
    return Movie(
        runs,
        tracks,
        stamp,
        max((float(t.torque.max()) for t in valid if t.torque is not None), default=0),
        max(
            (
                float(np.linalg.norm(t.force, axis=1).max())
                for t in valid
                if t.force is not None
            ),
            default=0,
        ),
        cloud.min(axis=0) + bounds / 2,
        1 / max(bounds[0] / 350, bounds[1] / 190, 1e-9),
    )


def _tile(movie: Movie, i: int, k: int) -> np.ndarray:
    canvas = Image.new("RGB", (640, 360), "#101e2b")
    draw = ImageDraw.Draw(canvas)
    accent = ("#69dec9", "#ffc473", "#95baff", "#dcafff")[i]
    run = movie.runs.bundles[i]

    def label(
        x: int, y: int, text: str, size: int = 15, color: str = "#ecf4fa"
    ) -> None:
        draw.text((x, y), text, fill=color, font=_font(size))

    draw.rectangle((0, 0, 4, 359), fill=accent)
    label(21, 14, NAMES[i].upper(), 22, accent)
    label(174, 18, movie.caption(i))
    label(501, 18, movie.stamp, 16, "#ffac80")
    label(22, 329, f"{run.source}   /   spec {run.spec_hash[:12]}", 14, "#a2b8cb")
    label(470, 329, f"FRAME   {k:03d} / 120", 14)
    draw.line((22, 299, 612, 299), "#43566b", 2)
    draw.line((22, 299, 22 + 590 * k / 120, 299), accent, 3)
    for n, event in zip(EVENTS, ("Address", "Top", "Impact", "End"), strict=True):
        x = int(22 + 590 * n / 120)
        draw.ellipse((x - 4, 295, x + 4, 303), fill=accent)
        label(max(22, x - 21), 305, event, 12)
    track = movie.tracks[i]
    if track is not None:

        def screen(path: np.ndarray) -> list[Point]:
            xy = (path - movie.center) * [movie.scale, -movie.scale] + [222, 167]
            return [(float(x), float(y)) for x, y in xy]

        draw.line(screen(track.body[k]), "#8299b1", 8, "curve")
        shaft = screen(track.shaft[k])
        draw.line(shaft, accent, 4, "curve")
        draw.line(screen(track.shaft[: k + 1, -1]), "#577188", 2)
        for x0, y0 in (shaft[0], shaft[-1]):
            draw.ellipse((x0 - 5, y0 - 5, x0 + 5, y0 + 5), fill="#ffffff")
        force = (
            float(np.linalg.norm(track.force[k])) if track.force is not None else None
        )
        torque = track.torque[k] if track.torque is not None else None
        for y, title, value, peak in (
            (106, "Grip force  /  N", force, movie.peak_n),
            (184, "Max |torque|  /  N m", torque, movie.peak_nm),
        ):
            label(445, y, title, 14, "#afc4da")
            label(445, y + 19, "n/a" if value is None else f"{value:.1f}", 21)
            draw.line((445, y + 51, 605, y + 51), "#364b60", 6)
            if value and peak:
                draw.line((445, y + 51, 445 + 160 * value / peak, y + 51), accent, 6)
    return np.asarray(canvas)[:, :, ::-1].copy()


def render_previews(
    runs: SwingVariationSet,
    project: Project,
    output: Path,
    *,
    approve: Approve | None = None,
) -> None:
    """Write four 30 fps clips and their matching grid into a new directory."""
    if output.exists():
        raise FileExistsError(output)
    movie = prepare(runs, project, approve=approve)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "clips"
        stage.mkdir()
        with ExitStack() as stack:
            writers = []
            for name in (*NAMES, "comparison"):
                size = (1280, 720) if name == "comparison" else (640, 360)
                writer = Mp4Writer(stage / f"{name}.mp4", 30, size)
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise OSError("MP4 encoder unavailable")
                writers.append(writer)
            for k in range(121):
                tiles = [_tile(movie, i, k) for i in range(4)]
                grid = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
                for writer, frame in zip(writers, [*tiles, grid], strict=True):
                    writer.write(frame)
        import cv2

        for name in (*NAMES, "comparison"):
            reader = cv2.VideoCapture(str(stage / f"{name}.mp4"))
            try:
                expected = (720, 1280, 3) if name == "comparison" else (360, 640, 3)
                for _ in range(121):
                    ok, frame = reader.read()
                    if not ok or frame is None or frame.shape != expected:
                        raise OSError(f"incomplete preview: {name}")
                if reader.grab():
                    raise OSError(f"incomplete preview: {name}")
            finally:
                reader.release()
        stage.rename(output)
