"""Tests for video export functionality."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tests.support.optional_deps import scoped_import_with_optional_mocks

_VIDEO_EXPORT_MODULE = (
    "src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.video_export"
)
_REPO_ROOT = Path(__file__).resolve().parents[4]
_VIDEO_EXPORT_PATH = (
    _REPO_ROOT
    / "src"
    / "engines"
    / "physics_engines"
    / "mujoco"
    / "python"
    / "mujoco_humanoid_golf"
    / "video_export.py"
)

# Mock constants for headless environment
WIDTH = 640
HEIGHT = 480
FPS = 30

video_export: Any = None
VideoExporter: Any = None
VideoFormat: Any = None
create_metrics_overlay: Any = None
export_simulation_video: Any = None


class _FakeMjModel:
    pass


class _FakeMjData:
    pass


class _FakeMjtObj:
    mjOBJ_BODY = object()


class _FakeMjtJoint:
    pass


class _FakeMjtGeom:
    pass


def _make_fake_mujoco_module() -> ModuleType:
    module = ModuleType("mujoco")
    module.MjModel = _FakeMjModel  # type: ignore[attr-defined]
    module.MjData = _FakeMjData  # type: ignore[attr-defined]
    module.mjtObj = _FakeMjtObj  # type: ignore[attr-defined]
    module.mjtJoint = _FakeMjtJoint  # type: ignore[attr-defined]
    module.mjtGeom = _FakeMjtGeom  # type: ignore[attr-defined]
    module.Renderer = MagicMock()  # type: ignore[attr-defined]
    module.mj_forward = MagicMock()  # type: ignore[attr-defined]
    module.mj_step = MagicMock()  # type: ignore[attr-defined]
    return module


@pytest.fixture
def fake_mujoco_module() -> ModuleType:
    return _make_fake_mujoco_module()


@pytest.fixture
def video_export_module(fake_mujoco_module: ModuleType) -> Iterator[ModuleType]:
    with scoped_import_with_optional_mocks(
        _VIDEO_EXPORT_MODULE,
        {
            "mujoco": fake_mujoco_module,
            "cv2": MagicMock(),
            "imageio": MagicMock(),
        },
        module_path=_VIDEO_EXPORT_PATH,
    ) as module:
        yield module


@pytest.fixture(autouse=True)
def video_export_symbols(video_export_module: ModuleType) -> None:
    globals()["video_export"] = video_export_module
    globals()["VideoExporter"] = video_export_module.VideoExporter
    globals()["VideoFormat"] = video_export_module.VideoFormat
    globals()["create_metrics_overlay"] = video_export_module.create_metrics_overlay
    globals()["export_simulation_video"] = video_export_module.export_simulation_video


def _patch_video_export_mj(mock_mj: MagicMock):
    return patch.object(video_export, "mj", mock_mj)


def _patch_video_export_flag(name: str, value: bool = True):
    return patch.object(video_export, name, value)


def _make_mock_mj(**overrides: Any) -> MagicMock:
    """Create a mock mujoco module that preserves enum types but stubs C functions."""
    mock = MagicMock()
    mock.mjtObj = _FakeMjtObj
    mock.mjtJoint = _FakeMjtJoint
    mock.mjtGeom = _FakeMjtGeom
    mock.mj_name2id.return_value = -1
    # Return a dummy black frame from the Renderer mock
    renderer_inst = MagicMock()
    renderer_inst.render.return_value = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    mock.Renderer.return_value = renderer_inst
    for key, val in overrides.items():
        setattr(mock, key, val)
    return mock


@pytest.fixture
def mock_mujoco(fake_mujoco_module: ModuleType) -> tuple[MagicMock, MagicMock]:
    """Create mock MuJoCo model and data."""
    model = MagicMock(spec=fake_mujoco_module.MjModel)
    model.nq = 2
    model.nv = 2
    model.nu = 1

    data = MagicMock(spec=fake_mujoco_module.MjData)
    data.qpos = np.zeros(2)
    data.qvel = np.zeros(2)
    data.ctrl = np.zeros(1)

    return model, data


@pytest.fixture
def mock_cv2(video_export_module: ModuleType) -> Any:
    """Mock cv2 module."""
    mock = video_export_module.cv2
    mock.reset_mock()

    writer = MagicMock()
    writer.isOpened.return_value = True
    mock.VideoWriter.return_value = writer
    mock.cvtColor.side_effect = lambda img, code: img
    mock.COLOR_RGB2BGR = 1  # type: ignore[attr-defined]
    mock.FONT_HERSHEY_SIMPLEX = 1  # type: ignore[attr-defined]
    mock.VideoWriter_fourcc.return_value = 0x7634706D  # mp4v

    return mock


@pytest.fixture
def mock_imageio(video_export_module: ModuleType) -> Any:
    """Mock imageio module."""
    mock = video_export_module.imageio
    mock.reset_mock()
    return mock


class TestVideoExporter:
    """Tests for the VideoExporter class."""

    def test_video_export_init(self, mock_mujoco: tuple[MagicMock, MagicMock]) -> None:
        """Test VideoExporter initialization."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        with _patch_video_export_mj(mock_mj):
            exporter = VideoExporter(model, data, WIDTH, HEIGHT, FPS)

        assert exporter.width == WIDTH
        assert exporter.height == HEIGHT
        assert exporter.fps == FPS
        assert exporter.format == VideoFormat.MP4
        mock_mj.Renderer.assert_called_once_with(model, width=WIDTH, height=HEIGHT)

    def test_start_recording_mp4(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_cv2: Any,
    ) -> None:
        """Test starting MP4 recording."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        with (
            _patch_video_export_mj(mock_mj),
            _patch_video_export_flag("CV2_AVAILABLE"),
        ):
            exporter = VideoExporter(model, data, WIDTH, HEIGHT, FPS, VideoFormat.MP4)
            success = exporter.start_recording("test.mp4")

        assert success
        mock_cv2.VideoWriter.assert_called_once()
        args = mock_cv2.VideoWriter.call_args[0]
        assert args[0] == "test.mp4"
        assert args[2] == FPS
        assert args[3] == (WIDTH, HEIGHT)
        assert exporter.writer is not None

    def test_start_recording_gif(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_imageio: Any,
    ) -> None:
        """Test starting GIF recording."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        with (
            _patch_video_export_mj(mock_mj),
            _patch_video_export_flag("IMAGEIO_AVAILABLE"),
        ):
            exporter = VideoExporter(model, data, WIDTH, HEIGHT, FPS, VideoFormat.GIF)
            success = exporter.start_recording("test.gif")

        assert success
        assert exporter.frames == []
        assert exporter.writer is None

    def test_add_frame_video(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_cv2: Any,
    ) -> None:
        """Test adding a frame to video recording."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        with (
            _patch_video_export_mj(mock_mj),
            _patch_video_export_flag("CV2_AVAILABLE"),
        ):
            exporter = VideoExporter(model, data, WIDTH, HEIGHT, FPS, VideoFormat.MP4)
            exporter.start_recording("test.mp4")
            exporter.add_frame()

        renderer = mock_mj.Renderer.return_value
        renderer.update_scene.assert_called_with(data, camera=-1)
        renderer.render.assert_called_once()
        mock_cv2.cvtColor.assert_called_once()
        mock_cv2.VideoWriter.return_value.write.assert_called_once()
        assert exporter.frame_count == 1

    def test_add_frame_gif(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_imageio: Any,
    ) -> None:
        """Test adding a frame to GIF recording."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        with (
            _patch_video_export_mj(mock_mj),
            _patch_video_export_flag("IMAGEIO_AVAILABLE"),
        ):
            exporter = VideoExporter(model, data, WIDTH, HEIGHT, FPS, VideoFormat.GIF)
            exporter.start_recording("test.gif")
            exporter.add_frame()

        assert len(exporter.frames) == 1
        assert exporter.frame_count == 1

    def test_finish_recording_video(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_cv2: Any,
    ) -> None:
        """Test finishing video recording."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        with (
            _patch_video_export_mj(mock_mj),
            _patch_video_export_flag("CV2_AVAILABLE"),
        ):
            exporter = VideoExporter(model, data, WIDTH, HEIGHT, FPS, VideoFormat.MP4)
            exporter.start_recording("test.mp4")
            exporter.finish_recording()

        mock_cv2.VideoWriter.return_value.release.assert_called_once()
        assert exporter.writer is None

    def test_finish_recording_gif(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_imageio: Any,
    ) -> None:
        """Test finishing GIF recording."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        with (
            _patch_video_export_mj(mock_mj),
            _patch_video_export_flag("IMAGEIO_AVAILABLE"),
        ):
            exporter = VideoExporter(model, data, WIDTH, HEIGHT, FPS, VideoFormat.GIF)
            exporter.start_recording("test.gif")
            exporter.add_frame()
            exporter.finish_recording("test.gif")

        mock_imageio.mimsave.assert_called_once()
        assert exporter.frames == []

    def test_export_recording(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_cv2: Any,
    ) -> None:
        """Test full export recording workflow."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        initial_state = np.zeros(4)  # nq=2 + nv=2

        def control_func(t: float) -> np.ndarray:
            """Return zero control for the given time."""
            return np.array([0.0])

        def progress_cb(current: int, total: int) -> None:
            """No-op progress callback."""

        with (
            _patch_video_export_mj(mock_mj),
            _patch_video_export_flag("CV2_AVAILABLE"),
        ):
            success = exporter = VideoExporter(
                model, data, WIDTH, HEIGHT, FPS, VideoFormat.MP4
            )
            success = exporter.export_recording(
                "test.mp4",
                initial_state,
                control_func,
                duration=0.1,
                progress_callback=progress_cb,
            )

        assert success
        assert exporter.frame_count > 0
        mock_cv2.VideoWriter.return_value.release.assert_called_once()

    def test_metrics_overlay(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_cv2: Any,
    ) -> None:
        """Test metrics overlay rendering on frames."""
        model, data = mock_mujoco
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)

        metrics = {"Test Metric": lambda d: 42.0}

        with _patch_video_export_flag("CV2_AVAILABLE"):
            out_frame = create_metrics_overlay(frame, 1.0, data, metrics)

        assert mock_cv2.putText.call_count >= 2
        assert out_frame is not frame

    def test_export_simulation_video_function(
        self,
        mock_mujoco: tuple[MagicMock, MagicMock],
        mock_cv2: Any,
    ) -> None:
        """Test the export_simulation_video convenience function."""
        model, data = mock_mujoco
        mock_mj = _make_mock_mj()

        N = 10
        states = np.zeros((N, 4))
        controls = np.zeros((N, 1))
        times = np.linspace(0, 1, N)

        with (
            _patch_video_export_mj(mock_mj),
            _patch_video_export_flag("CV2_AVAILABLE"),
        ):
            success = export_simulation_video(
                model,
                data,
                "output.mp4",
                states,
                controls,
                times,
                video_export.VideoExportOptions(
                    width=WIDTH, height=HEIGHT, fps=FPS, show_metrics=True
                ),
            )

        assert success
        mock_cv2.VideoWriter.assert_called_once()


@pytest.mark.unit
class TestVideoExportOptions:
    """DbC contract of the ``export_simulation_video`` parameter object."""

    def test_defaults_are_hd_with_metrics(self) -> None:
        opts = video_export.VideoExportOptions()
        assert (opts.width, opts.height) == (
            video_export.HD_WIDTH,
            video_export.HD_HEIGHT,
        )
        assert opts.fps == video_export.DEFAULT_FPS
        assert opts.camera_id is None
        assert opts.show_metrics is True
        assert opts.progress_callback is None

    def test_is_frozen(self) -> None:
        import dataclasses

        opts = video_export.VideoExportOptions()
        with pytest.raises(dataclasses.FrozenInstanceError):
            opts.fps = 60  # type: ignore[misc]

    @pytest.mark.parametrize("field", ["width", "height", "fps"])
    @pytest.mark.parametrize("bad", [0, -1, 2.5, True])
    def test_rejects_non_positive_integer_sizes(self, field: str, bad: Any) -> None:
        with pytest.raises(ValueError, match=field):
            video_export.VideoExportOptions(**{field: bad})

    def test_rejects_camera_below_free_camera(self) -> None:
        with pytest.raises(ValueError, match="camera_id"):
            video_export.VideoExportOptions(camera_id=-2)

    def test_rejects_non_callable_progress_callback(self) -> None:
        with pytest.raises(TypeError, match="progress_callback"):
            video_export.VideoExportOptions(progress_callback=42)  # type: ignore[arg-type]

    def test_export_reports_progress_through_options(
        self, mock_mujoco: tuple[MagicMock, MagicMock], mock_cv2: Any
    ) -> None:
        model, data = mock_mujoco
        n_frames = 4
        calls: list[tuple[int, int]] = []
        with (
            _patch_video_export_mj(_make_mock_mj()),
            _patch_video_export_flag("CV2_AVAILABLE"),
        ):
            ok = export_simulation_video(
                model,
                data,
                "output.mp4",
                np.zeros((n_frames, 4)),
                np.zeros((n_frames, 1)),
                np.linspace(0, 1, n_frames),
                video_export.VideoExportOptions(
                    width=WIDTH,
                    height=HEIGHT,
                    show_metrics=False,
                    progress_callback=lambda i, n: calls.append((i, n)),
                ),
            )
        assert ok
        assert calls == [(i, n_frames) for i in range(1, n_frames + 1)]
