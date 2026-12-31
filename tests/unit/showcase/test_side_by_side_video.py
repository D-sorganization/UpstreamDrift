"""Synthetic end-to-end checks for fitted showcase inputs (#17978)."""

from hashlib import sha256
import io
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import cv2
import numpy as np
import pytest

from src.shared.python.showcase.side_by_side_cli import (
    EXIT_CONTRACT_ERROR,
    build_pacing_schedule,
    main,
)
from src.shared.python.video_codec.mp4_writer import find_ffmpeg
from tests.unit.motion_capture.test_swinglab_parsers import _make_c3d, _make_rw3

pytestmark = pytest.mark.unit


def _fit(root: Path, ext: str) -> tuple[Path, Path]:
    source = root / f"swing.{ext}"
    fit = root / "fit.npz"
    points = np.ones((24, 1, 3))
    source.write_bytes(
        _make_c3d(points, ("GRIP",))
        if ext == "c3d"
        else _make_rw3(points, ("GRIP",)).encode()
    )
    rng = np.random.default_rng(17978)
    xyz = rng.normal(size=(24, 19, 3)) * 0.25
    xyz[:, :, 2] += 1
    np.savez(
        fit,
        source_sha256=sha256(source.read_bytes()).hexdigest(),
        impact_frame=16,
        joints_m=xyz,
        grip_wrench=rng.normal(size=(24, 6)),
        ground_wrench=rng.normal(size=(24, 6)),
    )
    return source, fit


@pytest.mark.parametrize("ext", ["rw3", "c3d"])
def test_encodes_both_fitted_formats(tmp_path: Path, ext: str) -> None:
    source, fit = _fit(tmp_path, ext)
    output = tmp_path / "clip.mp4"
    args = [str(source), str(output)]
    if ext == "c3d":
        fit.rename(f"{source}.showcase.npz")
    else:
        args.extend(["--fit", str(fit)])
    assert main(args) == 0
    ffmpeg = find_ffmpeg()
    assert ffmpeg is not None
    # ``ffmpeg -i`` with no output exits 1 after describing the streams. It is
    # the binary Mp4Writer itself uses, so no separate ffprobe is needed.
    info = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(output)],
        capture_output=True,
        text=True,
        check=False,
    ).stderr
    (stream,) = [line for line in info.splitlines() if "Video:" in line]
    assert "Video: h264" in stream and "avc1" in stream and "yuv420p" in stream
    video = cv2.VideoCapture(str(output))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == 30
        frames = []
        while True:
            ok, frame = video.read()
            if not ok:
                break
            assert frame.shape == (1080, 1920, 3)
            frames.append(sha256(frame.tobytes()).digest())
        assert len(set(frames)) == len(frames) == 10
    finally:
        video.release()


def test_wrong_fit_leaves_previous_video_intact(tmp_path: Path) -> None:
    source, fit = _fit(tmp_path, "c3d")
    source.write_bytes(source.read_bytes() + b"modified")
    output = tmp_path / "clip.mp4"
    output.write_bytes(b"previous")
    assert main([str(source), str(output), "--fit", str(fit)]) == EXIT_CONTRACT_ERROR
    assert output.read_bytes() == b"previous"


def test_contact_between_video_ticks_is_rendered_once() -> None:
    ticks = build_pacing_schedule([i / 96 for i in range(137)], 101)
    assert [tick.index for tick in ticks if tick.source_time_s == 101 / 96] == [63]


@pytest.mark.parametrize(
    "key,value",
    [
        ("impact_frame", True),
        ("joints_m", np.zeros((25, 19, 3))),
        ("ground_wrench", np.full((24, 6), np.nan)),
    ],
)
def test_misaligned_fit_rejected(tmp_path: Path, key: str, value: object) -> None:
    source, fit = _fit(tmp_path, "c3d")
    with np.load(fit) as data:
        fields: dict[str, Any] = dict(data)
    fields.update({key: value})
    np.savez(fit, **fields)
    output = tmp_path / "clip.mp4"
    assert main([str(source), str(output), "--fit", str(fit)]) == EXIT_CONTRACT_ERROR
    assert not output.exists()


def _rewrite(fit: Path, **changes: object) -> None:
    with np.load(fit) as data:
        fields: dict[str, Any] = dict(data)
    fields.update(changes)
    np.savez(fit, **fields)


def _decoded(path: Path) -> list[np.ndarray]:
    video = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                return frames
            frames.append(frame)
    finally:
        video.release()


def test_loads_stop_at_impact_and_later_samples_cannot_leak_back(
    tmp_path: Path,
) -> None:
    from src.shared.python.showcase.side_by_side_video import _read_fit

    source, fit = _fit(tmp_path, "c3d")
    wrench = np.zeros((24, 6))
    wrench[:17, 2] = 900.0  # impact_frame is 16; later loads are unmodelled
    _rewrite(fit, grip_wrench=wrench, ground_wrench=wrench)

    *_, grip, ground = _read_fit(source, fit)

    assert grip.shape == ground.shape == (17, 6)
    assert ground[-1, 2] == pytest.approx(900.0)
    assert grip[-1, 2] == pytest.approx(900.0)


def test_post_impact_loads_never_reach_the_video(tmp_path: Path) -> None:
    """Plots, cursor, HUD and force arrow must not read samples after impact."""
    source, fit = _fit(tmp_path, "c3d")
    with np.load(fit) as data:
        grip, ground = data["grip_wrench"].copy(), data["ground_wrench"].copy()
    videos = []
    for name, later in (("quiet", 0.0), ("loud", 5000.0)):
        grip[17:], ground[17:] = later, later
        _rewrite(fit, grip_wrench=grip, ground_wrench=ground)
        output = tmp_path / f"{name}.mp4"
        assert main([str(source), str(output), "--fit", str(fit)]) == 0
        videos.append(_decoded(output))
    quiet, loud = videos
    assert len(quiet) == len(loud) == 10
    for index, (a, b) in enumerate(zip(quiet, loud, strict=True)):
        assert np.array_equal(a, b), f"frame {index} read a post-impact load"


def test_chart_titles_are_title_case_and_zero_has_no_sign() -> None:
    from src.shared.python.showcase.side_by_side_video import _METRICS, _readout

    assert [name for name, _, _ in _METRICS] == [
        "Grip Force",
        "Grip Couple",
        "Vertical GRF",
        "Free Moment",
    ]
    assert _readout(-0.04) == _readout(-0.0) == "0.0"
    assert _readout(-0.06) == "-0.1"
    assert _readout(None) == "--"


def _run_module(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the real one-command entry point with OpenGL switched off."""
    return subprocess.run(
        [sys.executable, "-m", "src.shared.python.showcase.side_by_side_cli", *args],
        cwd=Path(__file__).resolve().parents[3],
        env={**os.environ, "MUJOCO_GL": "disable"},
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )


def test_entry_point_reports_the_specific_contract_code(tmp_path: Path) -> None:
    source, fit = _fit(tmp_path, "rw3")
    source.write_bytes(_make_rw3(np.ones((1, 1, 3)), ("GRIP",)).encode())
    _rewrite(
        fit,
        source_sha256=sha256(source.read_bytes()).hexdigest(),
        impact_frame=0,
        joints_m=np.ones((1, 19, 3)),
        grip_wrench=np.zeros((1, 6)),
        ground_wrench=np.zeros((1, 6)),
    )
    result = _run_module(str(source), str(tmp_path / "clip.mp4"), "--fit", str(fit))
    assert result.returncode == EXIT_CONTRACT_ERROR
    assert "[showcase-cli][code=freeze-frame]" in result.stderr


def test_missing_opengl_is_a_diagnostic_not_a_crash(tmp_path: Path) -> None:
    source, fit = _fit(tmp_path, "c3d")
    output = tmp_path / "clip.mp4"
    result = _run_module(str(source), str(output), "--fit", str(fit))
    assert result.returncode == EXIT_CONTRACT_ERROR
    assert "[showcase-cli][code=render]" in result.stderr
    assert "MUJOCO_GL" in result.stderr
    assert not output.exists()


def test_broken_opengl_import_is_a_render_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PyOpenGL raises AttributeError on import when libEGL is missing."""
    compositor = "src.shared.python.showcase.side_by_side_video"

    class _NoEgl:
        def find_spec(self, name: str, *_: object) -> None:
            if name == compositor:
                raise AttributeError("no attribute 'eglQueryString'")

    source, fit = _fit(tmp_path, "c3d")
    monkeypatch.delitem(sys.modules, compositor, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_NoEgl(), *sys.meta_path])
    errors = io.StringIO()
    args = [str(source), str(tmp_path / "clip.mp4"), "--fit", str(fit)]
    assert main(args, err_stream=errors) == EXIT_CONTRACT_ERROR
    assert "[showcase-cli][code=render]" in errors.getvalue()
    assert "MUJOCO_GL" in errors.getvalue()


def test_glyphs_hold_the_impact_load_and_age_after_contact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.python.showcase import parkland
    from src.shared.python.showcase.side_by_side_video import _read_fit

    source, fit = _fit(tmp_path, "c3d")
    held = _read_fit(source, fit)[3][-1]
    calls: list[tuple[np.ndarray, float]] = []

    def record(*args: Any) -> np.ndarray:
        image, wrench, since = args[3], args[5], args[6]
        calls.append((np.array(wrench), since))
        return image

    monkeypatch.setattr(parkland, "composite_grip", record)
    assert main([str(source), str(tmp_path / "clip.mp4"), "--fit", str(fit)]) == 0

    after = [(wrench, since) for wrench, since in calls if since > 0]
    assert after and all(np.array_equal(wrench, held) for wrench, _ in after)
    ages = [since for _, since in calls]
    assert ages == sorted(ages) and ages[0] < 0 < ages[-1]
