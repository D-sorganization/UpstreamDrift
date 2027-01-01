"""Offline MP4 export for SwingLab swing videos (#17943).

The viewer records playback in the browser (WebM via MediaRecorder); this
helper converts that recording — or raises the playback speed back up — to a
shareable H.264 MP4 with FFmpeg. The command is built as an argument list and
never goes through a shell. Needs FFmpeg 5.1 or later (``-fps_mode``).
"""

import math
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

ALLOWED_SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
# libx264 with yuv420p needs even sides; a browser canvas can have odd ones.
EVEN_PAD = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
# Browser recordings have a variable frame rate and a nominal 1000 fps. Write each
# input frame once at its own (re-timed) time. The fine time base keeps re-timed
# frames from colliding, and without B-frames the MP4 duration covers the last one.
TIME_BASE = "1/90000"
# Some FFmpeg builds leave packets without a duration: 7.0 the final one, and the
# MP4 edit list then hides that frame; 5.1 all of them. Fill a missing duration
# from the next timestamp; only the final packet repeats the previous interval.
LAST_FRAME_HOLD = (
    r"setts=duration=if(DURATION\,DURATION\,if(gt(NEXT_PTS\,PTS)\,NEXT_PTS-PTS"
    r"\,if(N\,PTS-PREV_INPTS\,3000)))"
)
CADENCE_ARGS = (
    *("-fps_mode:v", "vfr", "-enc_time_base:v", TIME_BASE),
    *("-bf", "0", "-bsf:v", LAST_FRAME_HOLD),
)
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
    Every input frame is written once: none is duplicated to fill a frame rate.
    """
    value = _validate_speed(speed)
    source, dest = Path(source), Path(dest)
    if dest.suffix.lower() != ".mp4":
        raise ValueError("MP4 export destination must end in .mp4.")
    args = [ffmpeg, "-y", "-i", str(source)]
    video_filters = [f"settb={TIME_BASE}", EVEN_PAD]
    if value != 1.0:
        # Playback was recorded slowed down; setpts stretches timestamps back.
        video_filters.insert(1, f"setpts={1.0 / value:.3f}*PTS")
        # atempo starts at 0.5, so a slower recording needs it twice.
        steps = (0.5, value / 0.5) if value < 0.5 else (value,)
        args += ["-af", ",".join(f"atempo={step:.3f}" for step in steps)]
    args += ["-vf", ",".join(video_filters), *CADENCE_ARGS]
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
