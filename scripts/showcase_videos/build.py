"""Draw the registered videos from rendered frames and record what was used (#18279).

The work folder is the one ``scripts.showcase_frames`` renders into:
``tl_<key>.json`` and ``<fr|ks>_<key>/<fo|dtl>/<sample>.png``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import itertools
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryFile
from typing import Any

import numpy as np
from PIL import Image

from scripts.showcase_frames.job import MODES, PANES
from scripts.showcase_render.runner import sha256
from scripts.showcase_videos.camera import Camera
from scripts.showcase_videos.videos import VIDEOS, Sample, Video
from src.shared.python.video_codec import find_ffmpeg

MANIFEST = "videos.manifest.json"
FPS = 30.0

Writer = Callable[..., tuple[str, int]]


def write_golfer_mp4(
    frames: Iterator[np.ndarray], path: Path, fps: float, size: tuple[int, int]
) -> tuple[str, int]:
    """Encode RGB frames with libx264, yuv420p, CRF 16 and faststart.

    Preconditions: positive finite fps, positive even dimensions, uint8 RGB
    frames. Raw frames are spooled to temporary disk, keeping memory bounded.
    Postcondition: ffmpeg succeeded; unsupported/failed encoding raises.
    """
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if len(size) != 2 or any(n <= 0 or n % 2 for n in size):
        raise ValueError("size must contain two positive even dimensions")
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise RuntimeError("H.264 encoding requires ffmpeg with libx264")
    with TemporaryFile() as raw:
        count = 0
        for frame in frames:
            if frame.dtype != np.uint8 or frame.shape != (size[1], size[0], 3):
                raise ValueError("frame must be uint8 (height, width, 3)")
            raw.write(frame.tobytes())
            count += 1
        if not count:
            raise ValueError("at least one frame is required")
        raw.seek(0)
        command = [
            ffmpeg, "-y", "-v", "error", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size", f"{size[0]}x{size[1]}",
            "-framerate", str(fps), "-i", "pipe:0", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
            "-movflags", "+faststart", str(path),
        ]  # fmt: skip
        try:
            subprocess.run(  # noqa: S603 - fixed argv, no shell
                command, stdin=raw, capture_output=True, check=True, timeout=600
            )
        except (OSError, subprocess.SubprocessError) as error:
            path.unlink(missing_ok=True)
            raise RuntimeError("H.264 encoding failed; no video promoted") from error
    return "libx264", count


def _timeline(path: Path, mode: str) -> tuple[list[int], list[Any], dict[str, Camera]]:
    """Samples to draw, the ball position per sample and one camera per pane."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        balls = [frame["ball"] for frame in data["frames"]]
        cameras = {
            name: Camera(
                tuple(data["cam"][name]["eye"]),
                tuple(data["cam"][name]["at"]),
                data["cam"][name]["fov"],
                *data["pane"][name],
            )
            for name in PANES
        }
        samples = list(data["keys"] if mode == "keys" else range(len(balls)))
        if not samples or any(i not in range(len(balls)) for i in samples):
            raise ValueError("no samples, or a key outside the frames")
    except (KeyError, TypeError) as error:
        raise ValueError(f"bad timeline {path.name}: {error!r}") from error
    return samples, balls, cameras


def _image(path: Path, view: Camera) -> np.ndarray:
    with Image.open(path) as opened:
        image = np.asarray(opened.convert("RGB"))
    if image.shape[:2] != (view.height, view.width):
        raise ValueError(f"{path.name} does not match the pane size of its camera")
    return image


def _compose(
    video: Video,
    frames: Path,
    samples: list[int],
    balls: list[Any],
    cameras: dict[str, Camera],
) -> Iterator[np.ndarray]:
    for index in samples:
        panes = {
            name: _image(frames / name / f"{index:05d}.png", cameras[name])
            for name in PANES
        }
        yield video.compose(Sample(panes, cameras, balls[: index + 1]))


def build(
    work: Path,
    out: Path,
    key: str,
    *,
    commit: str,
    names: Sequence[str] | None = None,
    mode: str = "full",
    writer: Writer = write_golfer_mp4,
) -> Path:
    """Write ``<name>.mp4`` per video and return the manifest beside them.

    Preconditions: known names and mode, ``out`` outside ``work``, every frame
    present. Postcondition: commit and file hashes recorded, no machine paths;
    only the golfer encoding contract is promoted, never MPEG-4 fallback.
    """
    chosen = list(names or VIDEOS)
    if unknown := sorted(set(chosen) - set(VIDEOS)):
        raise ValueError(f"unknown video(s): {', '.join(unknown)}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}: {mode}")
    work, out = work.resolve(), out.resolve()
    if out.is_relative_to(work):
        raise ValueError("the out folder must be outside the work folder")
    timeline = work / f"tl_{key}.json"
    samples, balls, cameras = _timeline(timeline, mode)
    frames = work / f"{MODES[mode]}_{key}"
    used = [frames / pane / f"{i:05d}.png" for pane in PANES for i in samples]
    if absent := [p for p in [timeline, *used] if not p.is_file()]:
        raise FileNotFoundError(f"{len(absent)} input(s) missing, first: {absent[0]}")
    inputs = {p.relative_to(work).as_posix(): sha256(p) for p in [timeline, *used]}
    out.mkdir(parents=True, exist_ok=True)
    (out / MANIFEST).unlink(missing_ok=True)
    done: dict[str, Any] = {}
    outputs: dict[str, str] = {}
    for name in chosen:
        final, part = out / f"{name}.mp4", out / f"{name}.part.mp4"
        final.unlink(missing_ok=True)
        pictures = _compose(VIDEOS[name], frames, samples, balls, cameras)
        first = next(pictures)
        size = (first.shape[1], first.shape[0])
        try:
            codec, count = writer(itertools.chain([first], pictures), part, FPS, size)
            if codec != "libx264":
                raise RuntimeError(f"{name}: golfer encoding contract requires libx264")
            if count != len(samples) or not part.is_file() or not part.stat().st_size:
                raise RuntimeError(f"{name}: {count} of {len(samples)} frames written")
            part.replace(final)
        finally:
            part.unlink(missing_ok=True)
        done[name] = {"title": VIDEOS[name].title, "codec": codec, "frames": count}
        outputs[final.name] = sha256(final)
    record = {
        "commit": commit,
        "key": key,
        "mode": mode,
        "fps": FPS,
        "videos": done,
        "inputs": inputs,
        "outputs": outputs,
    }
    path = out / MANIFEST
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path
