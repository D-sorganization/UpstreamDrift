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


def _find_ffmpeg() -> str | None:
    """PATH's FFmpeg, else the build imageio-ffmpeg ships (the one CI installs)."""
    binary = shutil.which("ffmpeg")
    if not binary:
        try:
            import imageio_ffmpeg

            binary = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            return None
    listing = subprocess.run(
        [binary, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return binary if "libx264" in listing and "libvpx-vp9" in listing else None


@pytest.fixture(scope="module")
def ffmpeg() -> str:
    binary = _find_ffmpeg()
    if binary is None:
        pytest.skip("needs FFmpeg with libx264 and libvpx-vp9")
    return binary


def _write_webm(ffmpeg: str, path: Path, size: str, times_ms: tuple[int, ...]) -> None:
    """A VP9 WebM with one frame at each of ``times_ms``, like a browser recording."""
    keep = "+".join(f"eq(n,{t})" for t in times_ms)
    seconds = (times_ms[-1] + 1) / 1000
    subprocess.run(
        [ffmpeg, "-f", "lavfi", "-i", f"testsrc=size={size}:rate=1000:d={seconds}"]
        + ["-vf", f"select='{keep}'", "-fps_mode", "vfr"]
        + ["-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p", str(path)],
        capture_output=True,
        check=True,
    )
    # A browser writes no DefaultDuration (frame-rate hint), so FFmpeg has to guess
    # the rate from the timestamps. Some builds (Debian 5.1) omit it for this input
    # too; where present, blank it with a same-size EBML Void.
    data = path.read_bytes()
    header = data[: data.index(b"\x1f\x43\xb6\x75")]  # up to the first Cluster
    hint = header.find(b"\x23\xe3\x83")
    if hint < 0:
        return
    # A uint element's size is a one-byte EBML integer: high bit, then the length.
    end = hint + 4 + (data[hint + 3] & 0x7F)
    void = bytes([0xEC, 0x80 | (end - hint - 2)]) + bytes(end - hint - 2)
    path.write_bytes(data[:hint] + void + data[end:])


def _video(ffmpeg: str, path: Path) -> tuple[str, list[float], float]:
    """Frame size, decoded frame times and container duration in seconds.

    Decodes, as a player does: a frame the MP4 edit list hides is not listed.
    """
    listing = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path), "-map", "0:v:0"]
        + ["-fps_mode", "passthrough", "-enc_time_base:v", "1/90000"]
        + ["-f", "framecrc", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    size, tick, times = "", 0.0, []
    for line in listing.stdout.splitlines():
        if line.startswith("#tb 0:"):
            numerator, denominator = line.split(":")[1].split("/")
            tick = int(numerator) / int(denominator)
        elif line.startswith("#dimensions 0:"):
            size = line.split(":")[1].strip()
        elif not line.startswith("#"):
            times.append(int(line.split(",")[2]) * tick)
    hours, minutes, seconds = (
        listing.stderr.split("Duration: ")[1].split(",")[0].split(":")
    )
    return size, sorted(times), int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def test_build_args_chain_atempo_below_its_lower_limit() -> None:
    args = build_ffmpeg_args(
        Path("in.webm"), Path("out.mp4"), speed=0.25, ffmpeg="ffmpeg"
    )
    assert args[args.index("-af") + 1] == "atempo=0.500,atempo=0.500"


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


def _assert_covers_last_frame(duration: float, times: list[float]) -> None:
    """The file reaches its last frame and ends within one frame interval of it.

    FFmpeg reports the duration to 10 ms. A browser WebM stores no final frame
    duration: FFmpeg estimates one (at most 100 ms here) or the helper repeats the
    previous interval.
    """
    hold = max(0.1, times[-1] - times[-2])
    assert times[-1] - 0.01 <= duration <= times[-1] + hold + 0.01


@pytest.mark.parametrize("speed", [1.0, 0.5])
def test_export_mp4_converts_an_odd_sized_recording(
    tmp_path: Path, ffmpeg: str, speed: float
) -> None:
    source = tmp_path / "odd.webm"
    _write_webm(ffmpeg, source, "1281x801", (0, 100, 200, 300, 400))
    out = export_mp4(source, tmp_path / "odd.mp4", speed=speed, ffmpeg=ffmpeg)
    size, times, duration = _video(ffmpeg, out)
    assert size == "1282x802"
    assert times == pytest.approx([t / speed for t in (0, 0.1, 0.2, 0.3, 0.4)])
    _assert_covers_last_frame(duration, times)


# Irregular browser timestamps: near-coincident pairs, and the sparse cadence of
# a software-rendered Chromium recording, where FFmpeg guesses a low frame rate.
BUNCHED_MS = (0, 7, 14, 120, 131, 260, 330, 337, 500, 610, 740, 880, 900)
SPARSE_MS = (0, 173, 296, 359, 420, 537, 648, 710, 772, 837)


@pytest.mark.parametrize("times_ms", [BUNCHED_MS, SPARSE_MS], ids=["bunched", "sparse"])
@pytest.mark.parametrize("speed", [1.0, 0.5, 0.25, 4.0])
def test_export_mp4_keeps_each_variable_rate_frame_once_and_retimes_it(
    tmp_path: Path, ffmpeg: str, speed: float, times_ms: tuple[int, ...]
) -> None:
    source = tmp_path / "vfr.webm"
    _write_webm(ffmpeg, source, "390x270", times_ms)
    out = export_mp4(source, tmp_path / "vfr.mp4", speed=speed, ffmpeg=ffmpeg)
    _, times, duration = _video(ffmpeg, out)
    assert len(times) == len(times_ms), "no frame is duplicated or dropped"
    assert times == pytest.approx([t / 1000 / speed for t in times_ms], abs=0.001)
    _assert_covers_last_frame(duration, times)
