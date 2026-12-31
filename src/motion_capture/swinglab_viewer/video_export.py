"""Offline MP4 export for SwingLab swing videos (#17943).

The viewer records playback in the browser (WebM via MediaRecorder); this
helper converts that recording — or raises the playback speed back up — to a
shareable H.264 MP4 with FFmpeg. The command is built as an argument list and
never goes through a shell.
"""

import math
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

ALLOWED_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
# libx264 with yuv420p needs even sides; a browser canvas can have odd ones.
EVEN_PAD = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
RunFn = Callable[..., subprocess.CompletedProcess[str]]


def _validate_speed(speed: float) -> float:
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise TypeError("speed must be a number.")
    value = float(speed)
    if not math.isfinite(value) or value not in ALLOWED_SPEEDS:
        raise ValueError(f"speed must be one of {ALLOWED_SPEEDS}.")
    return value


def build_ffmpeg_args(
    source: Path, dest: Path, *, speed: float, ffmpeg: str = "ffmpeg"
) -> list[str]:
    """Return the FFmpeg argument list that re-times ``source`` into ``dest`` (.mp4).

    The one video filter chain re-times first and then pads odd sides to even.
    """
    value = _validate_speed(speed)
    source, dest = Path(source), Path(dest)
    if dest.suffix.lower() != ".mp4":
        raise ValueError("MP4 export destination must end in .mp4.")
    args = [ffmpeg, "-y", "-i", str(source)]
    video_filters = [EVEN_PAD]
    if value != 1.0:
        # Playback was recorded slowed down; setpts stretches timestamps back.
        video_filters.insert(0, f"setpts={1.0 / value:.3f}*PTS")
        args += ["-af", f"atempo={value:.3f}"]
    args += ["-vf", ",".join(video_filters)]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(dest)]
    return args


def export_mp4(
    source: Path,
    dest: Path,
    *,
    speed: float = 1.0,
    ffmpeg: str | None = None,
    run: RunFn = subprocess.run,
) -> Path:
    """Convert ``source`` to an H.264 ``.mp4`` at ``dest``; return ``dest``.

    Raises FileNotFoundError for a missing source or FFmpeg binary, ValueError
    for an unsupported speed or destination, and RuntimeError (carrying
    FFmpeg's stderr tail) when the conversion fails.
    """
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"Source video not found: {source}")
    binary = ffmpeg or shutil.which("ffmpeg")
    if not binary:
        raise FileNotFoundError(
            "ffmpeg not found on PATH; install FFmpeg to export MP4."
        )
    completed = run(
        build_ffmpeg_args(source, dest, speed=speed, ffmpeg=binary),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if completed.returncode != 0:
        tail = (completed.stderr or "").strip().splitlines()[-5:]
        raise RuntimeError(
            f"FFmpeg MP4 export failed: {' | '.join(tail) or 'no stderr'}"
        )
    return Path(dest)
