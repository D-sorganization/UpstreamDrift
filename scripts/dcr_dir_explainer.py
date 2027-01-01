"""Render the synthetic DCR/DIR explainer for UpstreamDrift #18159.

Run from the repository root with Python, Pillow, NumPy and FFmpeg (libx264,
libvpx-vp9). The output directory must be new. No measurements are read.

    python3 -m scripts.dcr_dir_explainer --out out/dcr-dir

One normalized acceleration coordinate, absolute-value norm, W = B = 1,
|u| <= 1, epsilon = 0. At the same state, d = |W a_d| = 3,
capacity c = max |W B u| = 1 and realized input effect r = |W B u_used|.
DCR = d/c and DIR = d/r are dimensionless. Time only paces the explanation.
No energy, torque, reachability or trajectory is inferred. See AffineDrift,
articles/drift-control-ratio.qmd, "Canonical DCR Definition".
"""

from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from src.shared.python.core.process_safety import managed_popen
from src.shared.python.video_codec import find_ffmpeg

FPS = 25
DURATION = 33
SIZE = (1920, 1080)
LABEL = "synthetic, one fixed state, epsilon = 0"
TAKEAWAY = "Using little is not the same as having little."
FONTS = Path(__file__).resolve().parents[1] / "docs/sphinx/_static/fonts"
INK, PAPER, MUTED, RULE = "#0C2030", "#FFF8E8", "#B8CDDB", "#375062"
CAPACITY, USED = "#54DCC7", "#FFBD61"


@dataclass(frozen=True)
class Example:
    """Magnitudes in the same acceleration units. None denotes a missing ratio."""

    drift: float
    capacity: float
    used: float

    def __post_init__(self) -> None:
        values = self.drift, self.capacity, self.used
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in values):
            raise TypeError("acceleration magnitudes must be real numbers")
        try:
            if any(not math.isfinite(x) or x < 0 for x in values):
                raise ValueError("magnitudes must be finite and nonnegative")
            if self.used > self.capacity:
                raise ValueError("used input exceeds capacity")
            if any(
                r is not None and not math.isfinite(r) for r in (self.dcr, self.dir)
            ):
                raise ValueError("ratio overflows")
        except OverflowError as exc:
            raise ValueError("magnitude exceeds floating-point range") from exc

    @property
    def dcr(self) -> float | None:
        """Return drift divided by capacity, or None for zero capacity."""
        return self.drift / self.capacity if self.capacity else None

    @property
    def dir(self) -> float | None:
        """Return drift divided by realized input effect, or None for zero effect."""
        return self.drift / self.used if self.used else None


# Exact divisors keep the block counts integral. Never tween the two ratios
# independently, and keep hypothetical zero cases outside the comparison.
STEPS = ((0, 1.0), (8, 0.75), (9, 0.6), (10, 0.5), (13, 0.3), (14, 0.25), (15, 0.2))


def example_at(frame: int) -> Example | None:
    """Return the fixed-state comparison, or None on the boundary-case inset."""
    if isinstance(frame, bool) or not isinstance(frame, int):
        raise TypeError("frame must be an integer")
    if not 0 <= frame < DURATION * FPS:
        raise ValueError("frame outside the explainer")
    if 20 * FPS <= frame < 28 * FPS:
        return None
    used = next(value for start, value in reversed(STEPS) if frame >= start * FPS)
    return Example(3, 1, used)


@dataclass(frozen=True)
class Cue:
    start: int
    title: str
    subtitle: str
    caption: str


CUES = (
    Cue(
        0,
        "One Drift, Two Ratios",
        "At this state, the weighted acceleration with zero input is 3.",
        f"{LABEL}\nWeighted drift 3. Capacity 1.",
    ),
    Cue(
        4,
        "Both Ratios Start at 3",
        "Each block represents one unit of acceleration. Three fit in either row.",
        "Use the full capacity of 1.\nDCR = 3 and DIR = 3.",
    ),
    Cue(
        8,
        "Same Capacity, Less Input",
        "Shorter input blocks fit more times into the same drift.",
        "Input 0.75, then 0.6.\nDIR 4, then 5.",
    ),
    Cue(
        10,
        "Half the Input Doubles DIR",
        "The input contributes 0.5 units of acceleration. Six blocks fit.",
        "At input 0.5, DIR = 6.\nDCR stays at 3.",
    ),
    Cue(
        13,
        "Same Capacity, Less Input",
        "Only the acceleration contributed by the input changes.",
        "Input 0.3, then 0.25.\nDIR 10, then 12.",
    ),
    Cue(
        15,
        "One Fifth of Capacity",
        "The same drift spans 3 capacity blocks and 15 used input blocks.",
        "Used input is 0.2. Capacity stays 1.\nDCR = 3 and DIR = 15.",
    ),
    Cue(
        20,
        "When a Denominator Is Zero",
        "These are separate cases. A dash marks an undefined ratio.",
        "With zero input and capacity 1,\nDCR stays 3. DIR is undefined.",
    ),
    Cue(
        24,
        "When a Denominator Is Zero",
        "These are separate cases. A dash marks an undefined ratio.",
        "With zero capacity, both ratios\nare undefined.",
    ),
    Cue(
        28,
        TAKEAWAY,
        "DCR uses the largest allowed input effect. DIR uses the effect of the chosen input.",
        "Using little is not the same\nas having little.",
    ),
)


def _vtt() -> str:
    lines = ["WEBVTT", ""]
    ends = [cue.start for cue in CUES[1:]] + [DURATION]
    for cue, end in zip(CUES, ends, strict=True):
        lines.extend(
            [f"00:00:{cue.start:02}.000 --> 00:00:{end:02}.000", cue.caption, ""]
        )
    return "\n".join(lines)


@lru_cache
def _font(size: int, style: str) -> ImageFont.FreeTypeFont:
    face = (
        "RobotoSlab/roboto-slab-v7-bold" if style == "title" else f"Lato/lato-{style}"
    )
    return ImageFont.truetype(FONTS / (face + ".ttf"), size)


def _text(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    size: int,
    color: str = PAPER,
    anchor: str = "lm",
    style: str = "bold",
) -> None:
    draw.text((x, y), text, font=_font(size, style), fill=color, anchor=anchor)


def _header(draw: ImageDraw.ImageDraw, cue: Cue) -> None:
    for y, n, color in [(60, 3, CAPACITY), (80, 6, USED)]:
        for x in range(100, 196, 96 // n):
            draw.rectangle((x, y, x + 96 // n - 5, y + 11), fill=color)
    _text(draw, 220, 75, "LOCAL ACCELERATION RATIOS", 30, MUTED)
    _text(draw, 1820, 75, LABEL, 34, PAPER, "rm")
    draw.line((100, 124, 1820, 124), RULE, 2)
    _text(draw, 100, 196, cue.title, 70, style="title")
    _text(draw, 100, 282, cue.subtitle, 40, MUTED, style="regular")


def _ruler(
    draw: ImageDraw.ImageDraw,
    top: int,
    name: str,
    unit: float,
    ratio: str,
    value: float | None,
    color: str,
) -> None:
    if value is None or value <= 0 or not value.is_integer():
        raise ValueError("the ruler requires a positive whole block count")
    count = int(value)
    _text(draw, 100, top + 20, name, 39)
    _text(draw, 100, top + 91, f"{unit:g}", 76, color)
    _text(draw, 1494, top + 24, f"3 ÷ {unit:g}", 42, MUTED)
    _text(draw, 1494, top + 93, f"{ratio} = {count}", 69, color)
    for i in range(count):
        x0 = 450 + round(960 * i / count)
        x1 = 450 + round(960 * (i + 1) / count)
        draw.rounded_rectangle((x0 + 3, top, x1 - 3, top + 114), radius=8, fill=color)
        _text(draw, (x0 + x1) // 2, top + 57, str(i + 1), 37, INK, "mm")
    draw.line((450, top + 137, 1410, top + 137), RULE, 3)


def _comparison(draw: ImageDraw.ImageDraw, example: Example) -> None:
    draw.line((450, 382, 450, 365, 735, 365), MUTED, 3)
    draw.line((1125, 365, 1410, 365, 1410, 382), MUTED, 3)
    _text(draw, 930, 364, f"Weighted Drift = {example.drift:g}", 38, PAPER, "mm")
    _ruler(draw, 405, "Capacity", example.capacity, "DCR", example.dcr, CAPACITY)
    _ruler(draw, 625, "Used Input", example.used, "DIR", example.dir, USED)
    draw.line((100, 823, 1820, 823), RULE, 2)
    _text(
        draw,
        960,
        880,
        "One normalized acceleration coordinate     •     Absolute-value norm     •     W = 1     •     B = 1     •     |u| ≤ 1",
        33,
        MUTED,
        "mm",
    )


def _boundaries(draw: ImageDraw.ImageDraw, second: int) -> None:
    for x, label in [(100, "Condition"), (1110, "DCR"), (1510, "DIR")]:
        _text(draw, x, 375, label, 37, MUTED)
    for i, (label, note, case) in enumerate(
        [
            (
                "Zero Used Input",
                "Capacity stays at 1. The input contributes 0.",
                Example(3, 1, 0),
            ),
            ("Zero Capacity", "Only u = 0 is allowed in this case.", Example(3, 0, 0)),
        ]
    ):
        y = 495 + i * 200
        draw.line((100, y - 75, 1820, y - 75), RULE, 2)
        if i == int(second >= 24):
            draw.rectangle((66, y - 35, 75, y + 80), fill=USED if i == 0 else CAPACITY)
        _text(draw, 100, y - 5, label, 51)
        _text(draw, 100, y + 60, note, 36, MUTED, style="regular")
        for x, value in [(1110, case.dcr), (1510, case.dir)]:
            _text(
                draw,
                x,
                y + 15,
                "—" if value is None else f"{value:g}",
                77,
                MUTED if value is None else CAPACITY,
            )
    draw.line((100, 823, 1820, 823), RULE, 2)
    _text(
        draw,
        960,
        880,
        "The weighted drift stays at 3. Neither ratio can divide by zero.",
        34,
        MUTED,
        "mm",
    )


@lru_cache(maxsize=1)
def _scene(cue: Cue, example: Example | None) -> Image.Image:
    """Cache only the current backdrop. Callers draw on a copy."""
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    _header(draw, cue)
    if example is None:
        _boundaries(draw, cue.start)
    else:
        _comparison(draw, example)
    return image


def render_frame(frame: int) -> Image.Image:
    """Count the two rows in parallel on the 25 fps presentation clock."""
    example = example_at(frame)
    cue = next(cue for cue in reversed(CUES) if frame >= cue.start * FPS)
    image = _scene(cue, example).copy()
    if example is None:
        return image
    draw = ImageDraw.Draw(image)
    phase = min(1.0, (frame - cue.start * FPS) / (2 * FPS))
    x = 450 + round(960 * phase * phase * (3 - 2 * phase))
    for top, color in [(405, CAPACITY), (625, USED)]:
        draw.line((450, top + 137, x, top + 137), color, 5)
        draw.ellipse((x - 7, top + 130, x + 7, top + 144), fill=color)
        if phase < 1:
            draw.polygon(
                [(x - 10, top + 127), (x + 10, top + 127), (x, top + 116)], color
            )
    return image


def _encode(out: Path) -> None:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise FileNotFoundError("FFmpeg with libx264 and libvpx-vp9 is required")
    common = [
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-g",
        str(4 * FPS),
    ]
    command = [
        ffmpeg, "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(FPS), "-i", "-",
        "-filter_complex_threads", "1", "-filter_complex", "[0:v]format=yuv420p,split[mp4][webm]",
        "-map", "[mp4]", *common, "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-movflags", "+faststart", str(out / "dcr-dir.mp4"),
        "-map", "[webm]", *common, "-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "5",
        "-b:v", "0", "-crf", "20", str(out / "dcr-dir.webm"),
    ]  # fmt: skip
    with managed_popen(command, stdin=subprocess.PIPE, timeout=120) as process:
        if process.stdin is None:
            raise OSError("could not open FFmpeg input")
        with process.stdin as pipe:
            for frame in range(DURATION * FPS):
                image = render_frame(frame)
                pipe.write(image.tobytes())
            image.save(out / "dcr-dir.png")
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def main(argv: Sequence[str] | None = None) -> int:
    """Create one new folder of silent media, or leave existing files intact."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    out = parser.parse_args(argv).out.absolute()
    if out.exists() or out.is_symlink():
        parser.error(f"output already exists: {out}")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            stage = Path(temp) / "media"
            stage.mkdir()
            _encode(stage)
            (stage / "dcr-dir.vtt").write_text(_vtt(), encoding="utf-8", newline="\n")
            stage.rename(out)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
