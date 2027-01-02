"""Render a private video and matching phase-end plot from pinned exports.

Run python -m scripts.research.render_drift_transfer PHASES.json --sha256 HEX
--out NEW_DIRECTORY. See docs/physics/drift_transfer_render.md.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.research.drift_phase_inputs import INTERFACES, load_phases
from src.shared.python.biomechanics.drift_control_transfer import MIN_PHASE_NET_FRACTION

FPS = 24
WIDTH, HEIGHT = 1600, 1008
TITLE = "Zero-Input Part of Outward Work Along the Recorded Motion"
PHASES = ("Top to lead arm horizontal", "Lead arm horizontal to 20 ms before impact")
PARTS = ("drift", "control", "total")
FIELDS = ("work_j", "force_power_w", "couple_power_w")
COLORS = ("#52e1c0", "#ffb970", "#ebf3fe")
MUTED, DIM, RULE = "#a9bdd0", "#142437", "#39536a"
NAMES = {
    "right_shoulder": "Right shoulder",
    "right_elbow": "Right elbow",
    "left_shoulder": "Left shoulder",
    "left_elbow": "Left elbow",
    "hands_club": "Hands to club",
}


def external(path: Path) -> Path:
    """Resolve aliases and reject the source tree and any other Git worktree."""
    location = path.resolve()
    checkout = Path(__file__).resolve().parents[2]
    # Linked worktrees use a gitfile. A regular checkout has a HEAD.
    # Some sandboxes mount empty, read-only .git directories on temp roots.
    markers = (parent / ".git" for parent in (location, *location.parents))
    if location.is_relative_to(checkout) or any(
        marker.is_file() or (marker / "HEAD").exists() for marker in markers
    ):
        raise ValueError("Inputs and outputs must stay outside the repository")
    return location


def schedule(times: Sequence[float]) -> list[int]:
    """Three seconds per phase on a linear clock, then hold the exact endpoint."""
    t = np.asarray(times, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(t).all()
        or not (np.diff(t) > 0).all()
    ):
        raise ValueError("Expected increasing finite phase times")
    clock = np.linspace(t[0], t[-1], 3 * FPS, endpoint=False)
    indices = np.searchsorted(t, clock, side="right") - 1
    return indices.tolist() + [len(t) - 1] * FPS


def snapshot(phase: dict[str, Any], index: int) -> dict[str, Any]:
    """The lossless values read by the on-screen table and the plot sidecar."""
    sample = range(len(phase["time_s"]))[index]
    rows: dict[str, Any] = {}
    for key in INTERFACES:
        source = phase["interfaces"][key]
        row: dict[str, Any] = {
            part: {field: source[part][field][sample] for field in FIELDS}
            for part in PARTS
        }
        if sample == len(phase["time_s"]) - 1:
            row["shares"] = source["phase_end_drift_control_pct"]
        rows[key] = row
    return rows


@lru_cache(maxsize=24)
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    from matplotlib import get_data_path

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


def _curves(
    pen: ImageDraw.ImageDraw, t: np.ndarray, signals: dict[str, Any], i: int, y: int
) -> None:
    """Each interface has a fixed, signed scale for the entire phase."""
    left, right = 255, 765
    x = left + (right - left) * (t - t[0]) / (t[-1] - t[0])
    values = np.asarray([signals[part]["work_j"] for part in PARTS])
    limit = float(np.abs(values).max())
    height = values / (limit or 1.0) * 49
    pen.line((left, y, right, y), fill=RULE, width=2)
    pen.line((x[i], y - 57, x[i], y + 57), fill=RULE, width=1)
    for j, color in enumerate(COLORS):
        points = list(zip(x[: i + 1], y - height[j, : i + 1], strict=True))
        if len(points) > 1:
            pen.line(points, fill=color, width=3)
        px, py = points[-1]
        pen.ellipse((px - 4, py - 4, px + 4, py + 4), fill=color)
    pen.text(
        (34, y + 29), f"± {limit:.4g} J", fill=MUTED, font=_font(17, False), anchor="lm"
    )


def draw(phase: dict[str, Any], number: int, index: int) -> Image.Image:
    """One shared frame composer for the animation and both plot panels."""
    board = Image.new("RGB", (WIDTH, HEIGHT), "#0a1624")
    pen = ImageDraw.Draw(board)

    def text(
        x: int,
        y: int,
        s: str,
        size: int = 19,
        color: str = COLORS[2],
        bold: bool = False,
        align: str = "lm",
    ) -> None:
        pen.text((x, y), s, font=_font(size, bold), fill=color, anchor=align)

    t = np.asarray(phase["time_s"])
    i = range(len(t))[index]
    text(32, 36, TITLE, 30, bold=True)
    text(1565, 36, "PRIVATE   /   SYNTHETIC", 19, COLORS[1], True, "rm")
    text(32, 84, f"0{number + 1}     {PHASES[number]}", 22, COLORS[0], True)
    text(
        1565,
        84,
        f"Phase time   {(t[i] - t[0]) * 1000:.3f}  /  {(t[-1] - t[0]) * 1000:.3f} ms",
        19,
        MUTED,
        align="rm",
    )
    pen.line((32, 113, 1568, 113), fill=RULE)
    text(34, 141, "Interface", 18, MUTED, True)
    text(255, 141, "Cumulative work from phase start", 18, MUTED, True)
    for x, title in (
        (1085, "Work  /  J"),
        (1255, "Force  /  W"),
        (1420, "Couple  /  W"),
        (1568, "End share"),
    ):
        text(x, 141, title, 17, MUTED, True, "rm")
    for j, (key, row) in enumerate(snapshot(phase, i).items()):
        y = 235 + j * 136
        if j % 2 == 0:
            pen.rounded_rectangle((16, y - 65, 1584, y + 65), 8, fill=DIM)
        text(34, y - 9, NAMES[key], 19, bold=True)
        _curves(pen, t, phase["interfaces"][key], i, y)
        for k, (part, color) in enumerate(zip(PARTS, COLORS, strict=True)):
            line = y + 36 * (k - 1)
            text(808, line, part.title(), 18, color, True)
            for x, field in zip((1085, 1255, 1420), FIELDS, strict=True):
                text(x, line, f"{row[part][field]:+.5g}", 19, color, align="rm")
            if k < 2 and "shares" in row:
                share = row["shares"]
                value = "Withheld" if share is None else f"{share[k]:+.4g}%"
                text(1568, line, value, 17, color, align="rm")
    text(
        32,
        873,
        "Positive into the distal segment    /    Pointwise zero command at the achieved state    /    Control = total − drift",
        19,
        bold=True,
    )
    text(
        32,
        909,
        "Closed two-point grip, hands combined    •    Rigid shaft, no spring energy    •    Earlier muscle work and gravity shaped the motion.",
        18,
        MUTED,
    )
    text(
        32,
        943,
        "Separate from forward-integrated ZTCF and induced-power accounting. Kinetics stop 20 ms before impact.",
        18,
        MUTED,
    )
    text(
        32,
        977,
        "Shares only at phase ends. Withheld for zero net work or |net| < 0.2 × integral of |drift power| + |control power| over the phase.",
        17,
        MUTED,
    )
    return board


class SidePanel(Protocol):
    """An optional additional plate bound to the exact displayed time."""

    width: int

    def __call__(self, section: int, index: int, time_s: float) -> Image.Image: ...


def _write(
    phases: tuple[dict[str, Any], dict[str, Any]],
    pin: str,
    directory: Path,
    panel: SidePanel | None,
) -> None:
    import imageio.v2 as imageio
    from src.tools.native_viewer_export.core import imageio_writer

    width = WIDTH + (panel.width if panel is not None else 0)

    def frame(phase: dict[str, Any], section: int, index: int) -> Image.Image:
        chart = draw(phase, section, index)
        if panel is None:
            return chart
        side = panel(section, index, phase["time_s"][index])
        if side.size != (panel.width, HEIGHT):
            raise ValueError("Side panel has the wrong dimensions")
        full = Image.new("RGB", (width, HEIGHT))
        full.paste(side, (0, 0))
        full.paste(chart, (panel.width, 0))
        return full

    paired = Image.new("RGB", (width, 2 * HEIGHT))
    video = directory / "work.mp4"
    writer = imageio_writer(video, FPS, crf=16)
    timeline = []
    try:
        for section, phase in enumerate(phases):
            end = frame(phase, section, len(phase["time_s"]) - 1)
            paired.paste(end, (0, section * HEIGHT))
            times = phase["time_s"]
            for index in schedule(times):
                image = end if index == len(times) - 1 else frame(phase, section, index)
                writer.append_data(np.asarray(image))
                timeline.append(
                    {"phase": section, "sample": index, "time_s": times[index]}
                )
    finally:
        writer.close()
    reader = imageio.get_reader(str(video))
    try:
        if (
            reader.get_meta_data()["size"] != (width, HEIGHT)
            or reader.get_meta_data()["fps"] != FPS
            or sum(1 for _ in reader.iter_data()) != len(timeline)
        ):
            raise ValueError("Encoder failed to preserve the frame timeline")
    finally:
        reader.close()
    paired.save(directory / "work.png")
    values = [snapshot(phase, -1) for phase in phases]
    (directory / "plot_values.json").write_text(
        json.dumps(values, allow_nan=False, indent=2), encoding="utf-8"
    )
    files = {}
    for name in ("work.mp4", "work.png", "plot_values.json"):
        with (directory / name).open("rb") as f:
            files[name] = hashlib.file_digest(f, "sha256").hexdigest()
    record = {
        "schema": "drift-transfer-render-v1",
        "source": "synthetic",
        "private": True,
        "input_sha256": pin,
        "threshold": MIN_PHASE_NET_FRACTION,
        "phases": PHASES,
        "frames": len(timeline),
        "size_px": [width, HEIGHT],
        "timeline": timeline,
        "fps": FPS,
        "model": phases[0]["model"],
        "codec": "libx264",
        "crf": 16,
        "files": files,
    }
    (directory / "manifest.json").write_text(
        json.dumps(record, allow_nan=False, indent=2), encoding="utf-8"
    )


def render_private(
    path: Path, pin: str, destination: Path, *, panel: SidePanel | None = None
) -> None:
    """Validate both phases and publish a complete private output directory."""
    out = external(destination)
    if out.exists() or destination.is_symlink():
        raise FileExistsError(out)
    phases = load_phases(external(path), pin)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir(mode=0o700)
        _write(phases, pin, staged, panel)
        staged.rename(out)


def main(argv: Sequence[str] | None = None) -> int:
    """Verify the pin and both phases before opening a private output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phases", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    options = parser.parse_args(argv)
    render_private(options.phases, options.sha256, options.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
