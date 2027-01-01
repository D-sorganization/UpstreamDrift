"""Fail closed on unsupported golfer-video encoding (#18279, PR #18404)."""

from pathlib import Path
import subprocess
from typing import Any

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("PIL.Image")

from scripts.showcase_videos import build  # noqa: E402
from tests.unit.scripts.test_showcase_videos import _work  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("failure", ["missing", "failed", "timeout"])
def test_encoder_failure_never_promotes_video_or_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    work, out = _work(tmp_path / "work"), tmp_path / "out"
    out.mkdir()
    (out / build.MANIFEST).write_text("stale", encoding="utf-8")
    (out / "views.mp4").write_bytes(b"stale")
    monkeypatch.setattr(
        build, "find_ffmpeg", lambda: None if failure == "missing" else "ffmpeg"
    )

    def fail(command: list[str], **kwargs: Any) -> None:
        Path(command[-1]).write_bytes(b"partial")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 600)
        raise subprocess.CalledProcessError(1, command, stderr=b"libx264 unavailable")

    monkeypatch.setattr(build.subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="H.264"):
        build.build(work, out, "demo", commit="a" * 40, names=["views"])
    assert not (out / build.MANIFEST).exists()
    assert not list(out.glob("*.mp4"))


def test_encoder_explicitly_requests_the_golfer_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = [np.full((48, 96, 3), value, np.uint8) for value in (10, 90)]
    path = tmp_path / "video.mp4"
    monkeypatch.setattr(build, "find_ffmpeg", lambda: "ffmpeg")

    def encode(command: list[str], **kwargs: Any) -> None:
        for flag, value in {
            "-c:v": "libx264",
            "-pix_fmt": "yuv420p",
            "-crf": "16",
            "-movflags": "+faststart",
            "-framerate": "30.0",
            "-pixel_format": "rgb24",
            "-video_size": "96x48",
        }.items():
            assert command[command.index(flag) + 1] == value
        assert kwargs["check"] is True
        assert kwargs["timeout"] > 0
        assert kwargs["stdin"].read() == b"".join(frame.tobytes() for frame in frames)
        Path(command[-1]).write_bytes(b"encoded")

    monkeypatch.setattr(build.subprocess, "run", encode)
    assert build.write_golfer_mp4(iter(frames), path, 30.0, (96, 48)) == ("libx264", 2)


def test_mpeg4_fallback_is_never_promoted(tmp_path: Path) -> None:
    work, out = _work(tmp_path / "work"), tmp_path / "out"

    def fallback(frames: Any, path: Path, *args: Any) -> tuple[str, int]:
        count = sum(1 for _ in frames)
        path.write_bytes(b"mp4v")
        return "mp4v", count

    with pytest.raises(RuntimeError, match="encoding contract"):
        build.build(
            work, out, "demo", commit="a" * 40, names=["views"], writer=fallback
        )
    assert not (out / build.MANIFEST).exists()
    assert not list(out.glob("*.mp4"))


def test_real_encoder_produces_decodable_h264_with_faststart(tmp_path: Path) -> None:
    ffmpeg = build.find_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg unavailable")
    work, out = _work(tmp_path / "work"), tmp_path / "out"
    manifest = build.build(work, out, "demo", commit="a" * 40, names=["views"])
    path = out / "views.mp4"
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
        assert codec in {"avc1", "h264"}
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            assert frame.shape == (48, 104, 3)
            count += 1
        assert count == 4
    finally:
        capture.release()
    content = path.read_bytes()
    assert content.index(b"moov") < content.index(b"mdat")
    decoded = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-xerror",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "yuv420p" in decoded.stderr
    assert manifest.is_file()
