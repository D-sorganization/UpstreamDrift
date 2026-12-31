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


@pytest.mark.parametrize(
    "key,value",
    [
        ("joints_units", "mm"),
        ("grip_wrench_units", "lbf, lbf*ft"),
        ("ground_wrench_units", "N, N*mm"),
        ("world_frame", "+Y downrange, +Z up"),
    ],
)
def test_wrong_declared_units_or_frame_are_rejected(
    tmp_path: Path, key: str, value: str
) -> None:
    from src.shared.python.showcase.side_by_side_video import _read_fit

    source, fit = _fit(tmp_path, "c3d")
    _rewrite(fit, **{key: value})
    with pytest.raises(ValueError, match=key):
        _read_fit(source, fit)


@pytest.mark.parametrize("missing", ["joints_m", "grip_wrench", "ground_wrench"])
def test_missing_channel_is_rejected(tmp_path: Path, missing: str) -> None:
    source, fit = _fit(tmp_path, "c3d")
    with np.load(fit) as data:
        fields: dict[str, Any] = dict(data)
    del fields[missing]
    np.savez(fit, **fields)
    errors = io.StringIO()
    args = [str(source), str(tmp_path / "clip.mp4"), "--fit", str(fit)]
    assert main(args, err_stream=errors) == EXIT_CONTRACT_ERROR
    assert missing in errors.getvalue()


def _withheld(fit: Path) -> dict[str, np.ndarray]:
    with np.load(fit) as data:
        fields = {
            k: data[k].copy() for k in ("joints_m", "grip_wrench", "ground_wrench")
        }
    fields["grip_wrench"][17:] = np.nan  # impact_frame is 16
    fields["ground_wrench"][17:] = np.nan
    fields["joints_m"][17:, 18] = np.nan
    return fields


def test_loads_and_ball_may_be_withheld_where_they_are_not_shown(
    tmp_path: Path,
) -> None:
    source, fit = _fit(tmp_path, "c3d")
    _rewrite(fit, **_withheld(fit))
    output = tmp_path / "clip.mp4"
    assert main([str(source), str(output), "--fit", str(fit)]) == 0
    assert len(_decoded(output)) == 10


def test_a_withheld_ball_is_not_drawn(tmp_path: Path) -> None:
    source, fit = _fit(tmp_path, "c3d")
    with np.load(fit) as data:
        joints = data["joints_m"].copy()
    joints[:, :18] = joints[0, :18]  # a still golfer: only the ball differs
    joints[:, 18] = (0.0, 0.0, 1.2)
    videos = []
    for name, ball in (("shown", 1.2), ("hidden", np.nan)):
        joints[:, 18, 2] = ball
        if np.isnan(ball):
            joints[:, 18] = np.nan
        _rewrite(fit, joints_m=joints)
        output = tmp_path / f"{name}.mp4"
        assert main([str(source), str(output), "--fit", str(fit)]) == 0
        videos.append(_decoded(output))
    shown, hidden = videos
    assert not np.array_equal(shown[0], hidden[0])


@pytest.mark.parametrize(
    "key,index,value",
    [
        ("grip_wrench", (16, 0), np.nan),
        ("ground_wrench", (3, 2), np.nan),
        ("grip_wrench", (20, 0), np.inf),
        ("joints_m", (20, 17, 0), np.nan),
        ("joints_m", (2, 18, 0), np.inf),
    ],
)
def test_non_finite_shown_values_are_rejected(
    tmp_path: Path, key: str, index: tuple[int, ...], value: float
) -> None:
    from src.shared.python.showcase.side_by_side_video import _read_fit

    source, fit = _fit(tmp_path, "c3d")
    with np.load(fit) as data:
        array = data[key].copy()
    array[index] = value
    _rewrite(fit, **{key: array})
    with pytest.raises(ValueError, match=key):
        _read_fit(source, fit)


def _ramp_fit(tmp_path: Path) -> tuple[Path, Path]:
    """A fit with visible motion and a linear load ramp up to impact."""
    source, fit = _fit(tmp_path, "c3d")
    joints = np.zeros((24, 19, 3))
    joints[:, :, 2] = np.linspace(1.6, 0.1, 19)
    joints[:, :, 0] = np.linspace(-0.3, 0.3, 19) + np.linspace(0, 0.5, 24)[:, None]
    wrench = np.zeros((24, 6))
    wrench[:, 2] = wrench[:, 5] = 100.0 * np.arange(24)
    wrench[:, 0] = wrench[:, 3] = 10.0 * np.arange(24)
    _rewrite(fit, joints_m=joints, grip_wrench=wrench, ground_wrench=wrench)
    return source, fit


def _coloured(panel: np.ndarray, rgb_as_bgr: tuple[int, int, int]) -> int:
    """Pixels close to a plot colour (H.264 chroma blurs thin lines)."""
    distance = np.abs(panel.astype(int) - np.array(rgb_as_bgr)).sum(axis=2)
    return int((distance < 110).sum())


def test_five_keyframes_show_every_panel(tmp_path: Path) -> None:
    """#17978 visual QC: no blank viewport, missing curve or empty readout."""
    from src.shared.python.showcase.side_by_side_cli import (
        PANEL_KEYS,
        build_showcase_layout,
    )
    from src.shared.python.showcase.side_by_side_video import _METRICS

    source, fit = _ramp_fit(tmp_path)
    output = tmp_path / "clip.mp4"
    assert main([str(source), str(output), "--fit", str(fit)]) == 0
    frames = _decoded(output)
    keyframes = [frames[i] for i in np.linspace(0, len(frames) - 1, 5).astype(int)]
    layout = build_showcase_layout()

    def panel(frame: np.ndarray, key: str) -> np.ndarray:
        r = layout.panels[key]
        return frame[r.y : r.y + r.height, r.x : r.x + r.width]

    for number, frame in enumerate(keyframes):
        assert (panel(frame, "hud_bar") > 180).all(axis=2).sum() > 500, number
        for key in PANEL_KEYS[1:3]:
            view = panel(frame, key)
            blue, green, red = (view[:, :, i].astype(int) for i in range(3))
            sky = (blue > 180) & (blue > red + 40)
            turf = (green > blue + 10) & (green > red + 10) & (green > 60)
            # The navy shirt is unlike sky, turf and trees: the player is drawn.
            shirt = (blue > green + 25) & (green < 70)
            assert sky.mean() > 0.05, (number, key, "sky")
            assert turf.mean() > 0.2, (number, key, "turf")
            assert shirt.sum() > 1_000, (number, key, "player")
        for key, (_, _, colour) in zip(PANEL_KEYS[3:], _METRICS, strict=True):
            assert _coloured(panel(frame, key)[60:-35], colour) > 200, (number, key)
    moved = cv2.absdiff(
        panel(keyframes[0], "face_on_3d"), panel(keyframes[-1], "face_on_3d")
    )
    assert (moved.sum(axis=2) > 60).sum() > 5_000, "the viewport never moves"


def test_readout_and_cursor_sample_the_same_instant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.shared.python.showcase import side_by_side_video as video

    source, fit = _ramp_fit(tmp_path)
    texts: list[str] = []
    real = video._label

    def record(frame: np.ndarray, text: str, *rest: Any) -> None:
        texts.append(text)
        real(frame, text, *rest)

    monkeypatch.setattr(video, "_label", record)
    args = [str(source), str(tmp_path / "clip.mp4"), "--fit", str(fit)]
    assert main([*args, "--swing-speed", "0.4"]) == 0
    # 120 Hz capture at 0.4x and 30 fps advances 1.6 samples a frame: the second
    # frame sits at sample 1.6, where the vertical ramp reads 160 N, not 100 N.
    assert "160.0 N" in texts
    assert "100.0 N" not in texts


@pytest.mark.parametrize("failure", ["cv2", "mujoco", TypeError, AttributeError])
def test_library_failures_are_render_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Any
) -> None:
    import mujoco

    from src.shared.python.showcase import side_by_side_video as video

    error = {"cv2": cv2.error, "mujoco": mujoco.FatalError}.get(failure, failure)

    def fail(*_: object) -> None:
        raise error("library said no")

    source, fit = _fit(tmp_path, "c3d")
    monkeypatch.setattr(video, "_charts", fail)
    errors = io.StringIO()
    args = [str(source), str(tmp_path / "clip.mp4"), "--fit", str(fit)]
    assert main(args, err_stream=errors) == EXIT_CONTRACT_ERROR
    assert "[showcase-cli][code=render]" in errors.getvalue()
    assert "library said no" in errors.getvalue()


def test_running_the_file_directly_still_works(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[3]
    script = root / "src/shared/python/showcase/side_by_side_cli.py"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "showcase-cli" in result.stdout
