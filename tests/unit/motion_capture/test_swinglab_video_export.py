"""FFmpeg MP4 export helper contracts for the SwingLab viewer (#17943)."""

import shutil
import subprocess
from pathlib import Path

import pytest

from src.motion_capture.swinglab_viewer.video_export import (
    build_ffmpeg_args,
    export_mp4,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

EVEN_PAD = "pad=ceil(iw/2)*2:ceil(ih/2)*2"


def _can_convert() -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        return False
    listing = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return "libx264" in listing and "libvpx-vp9" in listing


def test_build_args_scale_speed_and_encode_h264(tmp_path: Path) -> None:
    src, dst = tmp_path / "swing.webm", tmp_path / "swing.mp4"
    args = build_ffmpeg_args(src, dst, speed=0.25)
    assert args[0] == "ffmpeg"
    assert "-i" in args and str(src) in args and str(dst) in args
    assert "setpts=4.000*PTS" in " ".join(args)
    assert "libx264" in args


def test_build_args_accept_speed_one_without_atempo_filter(tmp_path: Path) -> None:
    args = build_ffmpeg_args(tmp_path / "a.webm", tmp_path / "b.mp4", speed=1)
    assert not any("setpts" in a for a in args)


@pytest.mark.parametrize(
    "bad_speed", [True, 0, -1.0, float("nan"), float("inf"), 99.0, "0.5"]
)
def test_build_args_reject_invalid_speed(tmp_path: Path, bad_speed: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        build_ffmpeg_args(tmp_path / "a.webm", tmp_path / "b.mp4", speed=bad_speed)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_suffix", [".avi", ".webm", ""])
def test_build_args_require_mp4_output(tmp_path: Path, bad_suffix: str) -> None:
    with pytest.raises(ValueError, match="mp4"):
        build_ffmpeg_args(tmp_path / "a.webm", tmp_path / f"b{bad_suffix}", speed=1)


def test_export_mp4_runs_ffmpeg_without_shell(tmp_path: Path) -> None:
    src, dst = tmp_path / "swing.webm", tmp_path / "swing.mp4"
    src.write_bytes(b"fake-webm")
    calls: list[list[str]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        dst.write_bytes(b"fake-mp4")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    out = export_mp4(src, dst, speed=0.5, ffmpeg="ffmpeg", run=fake_run)
    assert out == dst
    assert calls and calls[0][0] == "ffmpeg"
    assert "setpts=2.000*PTS" in " ".join(calls[0])


def test_export_mp4_surfaces_ffmpeg_failure(tmp_path: Path) -> None:
    src = tmp_path / "a.webm"
    src.write_bytes(b"fake-webm")

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="bad stream")

    with pytest.raises(RuntimeError, match="bad stream"):
        export_mp4(src, tmp_path / "b.mp4", speed=1, ffmpeg="ffmpeg", run=fake_run)


def test_export_mp4_rejects_missing_source_before_running(tmp_path: Path) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("runner must not be called")

    with pytest.raises(FileNotFoundError):
        export_mp4(tmp_path / "missing.webm", tmp_path / "b.mp4", speed=1, run=boom)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("speed", "chain"), [(1.0, EVEN_PAD), (0.25, f"setpts=4.000*PTS,{EVEN_PAD}")]
)
def test_build_args_pad_to_even_in_the_one_video_filter_chain(
    tmp_path: Path, speed: float, chain: str
) -> None:
    args = build_ffmpeg_args(tmp_path / "a.webm", tmp_path / "b.mp4", speed=speed)
    assert args.count("-vf") == 1
    assert args[args.index("-vf") + 1].endswith(chain)


@pytest.mark.skipif(
    not _can_convert(), reason="needs ffmpeg with libx264 and libvpx-vp9, and ffprobe"
)
@pytest.mark.parametrize("speed", [1.0, 0.5])
def test_export_mp4_converts_an_odd_sized_recording(
    tmp_path: Path, speed: float
) -> None:
    source = tmp_path / "odd.webm"
    subprocess.run(
        ["ffmpeg", "-f", "lavfi", "-i", "testsrc=size=1281x801:rate=10:duration=0.5"]
        + ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", str(source)],
        capture_output=True,
        check=True,
    )
    out = export_mp4(source, tmp_path / "odd.mp4", speed=speed)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0"]
        + ["-show_entries", "stream=width,height:format=duration"]
        + ["-of", "default=noprint_wrappers=1", str(out)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    stream = dict(line.split("=", 1) for line in probe.split())
    assert (stream["width"], stream["height"]) == ("1282", "802")
    assert float(stream["duration"]) == pytest.approx(0.5 / speed, abs=0.15)
