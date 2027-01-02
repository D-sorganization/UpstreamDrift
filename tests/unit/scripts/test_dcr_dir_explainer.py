"""Independent arithmetic and black-box media checks for #18159."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from src.shared.python.core.process_safety import managed_popen

ROOT = Path(__file__).resolve().parents[3]
ENTRY = (
    sys.executable,
    "-I",
    *(["-O"] if not __debug__ else []),
    "-c",
    "import runpy, sys; sys.path.insert(0, '.'); "
    "runpy.run_module('scripts.dcr_dir_explainer', run_name='__main__')",
)
# First and last seconds (end exclusive), used input, expected DIR.
STEPS = (
    (0, 8, 1, 3),
    (8, 9, 0.75, 4),
    (9, 10, 0.6, 5),
    (10, 13, 0.5, 6),
    (13, 14, 0.3, 10),
    (14, 15, 0.25, 12),
    (15, 20, 0.2, 15),
    (28, 33, 0.2, 15),
)


@pytest.mark.unit
def test_examples_at_every_frame() -> None:
    from scripts.dcr_dir_explainer import example_at

    for start, stop, used, count in STEPS:
        for frame in range(start * 25, stop * 25):
            sample = example_at(frame)
            assert sample is not None
            assert (sample.drift, sample.capacity, sample.used) == (3, 1, used)
            assert (sample.dcr, sample.dir) == (3, count)
    assert all(example_at(i) is None for i in range(20 * 25, 28 * 25))


@pytest.mark.unit
def test_zero_denominators_leave_gaps() -> None:
    from scripts.dcr_dir_explainer import Example

    unused = Example(3, 1, 0)
    assert (unused.dcr, unused.dir) == (3, None)
    for drift in [3, 0]:
        unavailable = Example(drift, 0, 0)
        assert (unavailable.dcr, unavailable.dir) == (None, None)
    assert Example(0, 1, 1).dir == 0
    assert Example(3, 1, 1e-14).dir == 3e14  # no positive floor


@pytest.mark.unit
@pytest.mark.parametrize(
    "args",
    [
        (3, 0, 1),
        (3, 1, 1.1),
        (-1, 1, 1),
        (3, -1, 0),
        (3, 1, -0.1),
        (3, float("inf"), 0),
        (3, 1, float("nan")),
    ],
)
def test_impossible_magnitudes(args: tuple[float, float, float]) -> None:
    from scripts.dcr_dir_explainer import Example

    with pytest.raises(ValueError):
        Example(*args)


@pytest.mark.unit
def test_invalid_frame_and_magnitude_types() -> None:
    from scripts.dcr_dir_explainer import Example, example_at

    for frame in (-1, 825):
        with pytest.raises(ValueError):
            example_at(frame)
    with pytest.raises(TypeError):
        example_at(True)
    with pytest.raises(TypeError):
        Example(3, True, 0)
    with pytest.raises(ValueError):
        Example(10**400, 1, 1)
    with pytest.raises(ValueError):
        Example(3, 1, 5e-324)


def _run(*args: str | Path) -> bytes:
    return subprocess.run(
        args, cwd=ROOT, check=True, capture_output=True, timeout=240
    ).stdout


def _probe(path: Path, *options: str) -> dict:
    return json.loads(_run("ffprobe", "-v", "error", "-of", "json", *options, path))


@pytest.mark.unit
def test_refuses_existing_output(tmp_path: Path) -> None:
    sentinel = tmp_path / "dcr-dir.mp4"
    sentinel.write_bytes(b"keep")
    with pytest.raises(subprocess.CalledProcessError) as error:
        _run(*ENTRY, "--out", tmp_path)
    assert b"already exists" in error.value.stderr
    assert sentinel.read_bytes() == b"keep"
    assert list(tmp_path.iterdir()) == [sentinel]


@pytest.mark.unit
def test_missing_encoder_leaves_no_partial_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import dcr_dir_explainer as cli

    monkeypatch.setattr(cli, "find_ffmpeg", lambda: None)
    with pytest.raises(SystemExit) as failure:
        cli.main(["--out", str(tmp_path / "new")])
    assert failure.value.code == 2
    assert not list(tmp_path.iterdir())


def _check_captions(path: Path) -> None:
    cues = path.read_text(encoding="utf-8").strip().split("\n\n")
    assert cues.pop(0) == "WEBVTT"
    packets = _probe(path, "-show_packets")["packets"]
    assert len(packets) == len(cues)
    expected = [
        (0, 4, "synthetic, one fixed state, epsilon = 0"),
        (4, 8, "DCR = 3"),
        (8, 10, "Input 0.75, then 0.6. DIR 4, then 5."),
        (10, 13, "DIR = 6"),
        (13, 15, "Input 0.3, then 0.25. DIR 10, then 12."),
        (15, 20, "DIR = 15"),
        (20, 24, "zero input"),
        (24, 28, "zero capacity"),
        (28, 33, "Using little is not the same as having little."),
    ]
    for packet, cue, (start, end, phrase) in zip(packets, cues, expected, strict=True):
        assert float(packet["pts_time"]) == start
        assert float(packet["duration_time"]) == end - start
        body = cue.splitlines()[1:]
        assert 1 <= len(body) <= 2
        assert max(map(len, body)) <= 42
        assert phrase.lower() in " ".join(body).lower()


@lru_cache
def _glyph(text: str, size: int, width: int) -> np.ndarray:
    # Independent literal expectations. A wrong label can have the right
    # block count, so read the encoded numbers as well as the geometry.
    font = ImageFont.truetype(
        ROOT / "docs/sphinx/_static/fonts/Lato/lato-bold.ttf", size
    )
    image = Image.new("L", (width, size + 8))
    ImageDraw.Draw(image).text(
        (5, size // 2 + 4), text, fill=255, font=font, anchor="lm"
    )
    return np.array(image) > 127


def _expect_text(
    frame: np.ndarray, x: int, y: int, text: str, size: int, width: int
) -> None:
    expected = _glyph(text, size, width)
    top = y - size // 2 - 4
    actual = frame[top : top + size + 8, x - 5 : x - 5 + width] > 115
    # Intersection / union of glyph masks, allowing lossy edge antialiasing.
    assert (actual & expected).sum() > 0.90 * (actual | expected).sum(), text


def _check_frame(frame: np.ndarray, index: int) -> None:
    if 500 <= index < 700:
        for x, y, label in [
            (1110, 510, "3"),
            (1510, 510, "—"),
            (1110, 710, "—"),
            (1510, 710, "—"),
        ]:
            _expect_text(frame, x, y, label, 77, 220)
        top = 465 if index < 600 else 665
        assert frame[top : top + 90, 68:74].mean() > 150  # highlighted condition
        return
    _, _, used, count = next(
        step for step in STEPS if step[0] * 25 <= index < step[1] * 25
    )
    for top, label, divisor, result in [(405, "DCR", 1, 3), (625, "DIR", used, count)]:
        _expect_text(frame, 100, top + 91, f"{divisor:g}", 76, 283)
        _expect_text(frame, 1494, top + 24, f"3 ÷ {divisor:g}", 42, 340)
        _expect_text(frame, 1494, top + 93, f"{label} = {result}", 69, 350)
        strip = frame[top + 19, 440:1420] > 90
        assert np.count_nonzero(strip[1:] & ~strip[:-1]) == result


def _check_video(path: Path, codec: str, poster: np.ndarray) -> None:
    info = _probe(
        path,
        "-show_streams",
        "-show_format",
        "-show_packets",
        "-show_entries",
        "stream=codec_name,pix_fmt,width,height,avg_frame_rate:format=duration:packet=pts_time",
    )
    (stream,) = info["streams"]  # exactly one video and no audio
    assert stream["codec_name"] == codec and stream["pix_fmt"] == "yuv420p"
    assert (stream["width"], stream["height"]) == (1920, 1080)
    assert stream["avg_frame_rate"] == "25/1"
    assert float(info["format"]["duration"]) == 33
    assert sorted(float(p["pts_time"]) for p in info["packets"]) == [
        i / 25 for i in range(825)
    ]
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-i",
        str(path),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-threads",
        "1",
        "-",
    ]
    with managed_popen(command, stdout=subprocess.PIPE, timeout=30) as process:
        assert process.stdout is not None
        with process.stdout as pipe:
            for index in range(825):
                data = pipe.read(1920 * 1080)
                frame = np.frombuffer(data, dtype=np.uint8).reshape(1080, 1920)
                _check_frame(frame, index)
            assert not pipe.read(1)
    assert process.returncode == 0
    assert np.abs(frame.astype(float) - poster).mean() < 4


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.timeout(300)
def test_actual_cli_renders_silent_timed_media(tmp_path: Path) -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required for media integration")
    out = tmp_path / "new output"
    _run(*ENTRY, "--out", out)
    assert sorted(p.name for p in out.iterdir()) == [
        "dcr-dir.mp4",
        "dcr-dir.png",
        "dcr-dir.vtt",
        "dcr-dir.webm",
    ]
    _check_captions(out / "dcr-dir.vtt")
    with Image.open(out / "dcr-dir.png") as image:
        assert image.size == (1920, 1080) and image.mode == "RGB"
        poster = np.array(image.convert("L"))
    _check_video(out / "dcr-dir.mp4", "h264", poster)
    _check_video(out / "dcr-dir.webm", "vp9", poster)
