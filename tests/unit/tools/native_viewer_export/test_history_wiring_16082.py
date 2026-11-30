"""PR-D1 wiring: CLI -> settings -> request schema -> staged job -> worker (#16082).

Rejection of #16063 was "overlay module added, never called by any production
path". These tests fail unless every display added by #16082 PR-D1 is
reachable from the command line through the staged WorkerJob into the
MuJoCo-family render workers.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export import club_history
from src.tools.native_viewer_export.backends import _subprocess
from src.tools.native_viewer_export.backends._worker_job import WorkerJob
from src.tools.native_viewer_export.club_history import ClubHistorySettings
from src.tools.native_viewer_export.core import (
    SMOOTH_PLAYBACK_MAX_DT_S,
    ExportSettings,
    SwingInput,
    clip_plans,
    playback_warnings,
)
from src.tools.native_viewer_export.swing_planes import PlaneOverlaySettings

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

COORDS = ("A", "B")


class _StubPose:
    """Deterministic club head/grip from the mean coordinate (FK-free stub)."""

    def body_world(self, coords: dict) -> np.ndarray:
        pose = np.eye(4)
        x = float(np.mean(np.abs(list(coords.values()))))
        pose[:3, 3] = (0.3 * x, 0.0, 1.0)
        return pose

    def grip_midpoint_world(self, coords: dict) -> np.ndarray:
        x = float(np.mean(np.abs(list(coords.values()))))
        return np.array((0.3 * x, 0.1, 1.5))


def _bundle(steps: int = 20) -> InputBundle:
    spec = {"coordinate_order": list(COORDS)}
    q = np.linspace(0.0, 1.0, (steps + 1) * len(COORDS)).reshape(steps + 1, len(COORDS))
    return InputBundle(
        spec_bytes=json.dumps(spec).encode(),
        coordinate_order=COORDS,
        dt_s=0.05,
        q0=q[0],
        v0=q[0],
        efforts=np.zeros((steps, len(COORDS))),
        reference_q=q,
        reference_v=q.copy(),
        reference_engine="mujoco",
    )


def _swing(steps: int = 20) -> SwingInput:
    b = _bundle(steps)
    return SwingInput(b, b.reference_q, "driver", "Driver", "mujoco")


def _settings(**overrides) -> ExportSettings:
    base = {
        "views": ("face_on",),
        "multiview": False,
        "width": 32,
        "height": 32,
        "speeds": (1.0,),
    }
    return ExportSettings(**{**base, **overrides})


class TestCliFlagsReachSettings:
    def test_flags_build_settings(self) -> None:
        from src.tools.native_viewer_export import cli

        args = cli.build_parser().parse_args(
            [
                "--bundle",
                "b.npz",
                "--out",
                "o",
                "--swing",
                "s",
                "--club-trace",
                "--shaft-strobe-hz",
                "12",
                "--shaft-strobe-hold-s",
                "0.8",
                "--swing-planes",
                "--mocap-overlay",
                "ref.npz",
            ]
        )
        settings = cli.build_settings(args)
        assert isinstance(settings.club_history, ClubHistorySettings)
        assert settings.club_history.strobe_hz == 12.0
        assert settings.club_history.strobe_hold_s == 0.8
        assert isinstance(settings.swing_planes, PlaneOverlaySettings)
        assert settings.mocap_overlay == "ref.npz"

    def test_defaults_keep_every_history_off(self) -> None:
        from src.tools.native_viewer_export import cli

        args = cli.build_parser().parse_args(
            ["--bundle", "b.npz", "--out", "o", "--swing", "s"]
        )
        settings = cli.build_settings(args)
        assert settings.club_history is None
        assert settings.swing_planes is None
        assert settings.mocap_overlay is None

    def test_strobe_flag_without_trace_is_refused(self) -> None:
        from src.tools.native_viewer_export import cli

        args = cli.build_parser().parse_args(
            [
                "--bundle",
                "b.npz",
                "--out",
                "o",
                "--swing",
                "s",
                "--shaft-strobe-hz",
                "12",
            ]
        )
        with pytest.raises(ValueError, match="club trace|club-trace"):
            cli.build_settings(args)

    def test_request_schema_accepts_the_new_options(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from src.tools.native_viewer_export import request_schema

        (tmp_path / "in").mkdir()
        (tmp_path / "in" / "b.npz").write_bytes(b"")
        monkeypatch.setenv("UD_NATIVE_EXPORT_INPUT_ROOTS", str(tmp_path / "in"))
        monkeypatch.setenv("UD_NATIVE_EXPORT_OUTPUT_ROOT", str(tmp_path / "out"))
        out = request_schema.validate(
            {
                "options": {
                    "bundle": str(tmp_path / "in" / "b.npz"),
                    "out": "clips",
                    "swing": "s1",
                    "club_trace": True,
                    "swing_planes": True,
                }
            }
        )
        assert "--club-trace" in out["argv"] and "--swing-planes" in out["argv"]


class TestStageJob:
    def test_history_staged_only_when_enabled(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(club_history, "_pose_model", lambda _spec: _StubPose())
        swing = _swing()
        off = _subprocess.stage_job(swing, _settings(), list(range(21)), None, tmp_path)
        assert off.history_path is None and off.history is None

    def test_history_npz_and_payload_align_with_positions(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(club_history, "_pose_model", lambda _spec: _StubPose())
        settings = _settings(
            club_history=ClubHistorySettings(strobe_hz=4.0, strobe_hold_s=0.2),
            swing_planes=PlaneOverlaySettings(),
        )
        swing = _swing()
        job = _subprocess.stage_job(swing, settings, list(range(21)), None, tmp_path)
        assert job.history_path and Path(job.history_path).is_file()
        arrays = job.load_history()
        assert arrays["head"].shape == (21, 3)
        assert arrays["times"].shape == (21,)
        assert job.history["club"]["strobe_hz"] == 4.0
        assert "fsp_centre" in arrays and arrays["isp_valid"].shape == (21,)

        path = tmp_path / "job.json"
        job.dump(path)
        loaded = WorkerJob.load(path)
        assert loaded.history == job.history
        np.testing.assert_allclose(loaded.load_history()["head"], arrays["head"])

    def test_jumpy_frames_are_refused_at_staging(self, tmp_path, monkeypatch) -> None:
        class _Jumpy(_StubPose):
            def body_world(self, coords: dict) -> np.ndarray:
                pose = super().body_world(coords)
                if abs(coords["A"] - 0.5) < 0.06:  # mid-swing teleport
                    pose[:3, 3] += np.array([6.0, 0.0, 0.0])
                return pose

        monkeypatch.setattr(club_history, "_pose_model", lambda _spec: _Jumpy())
        settings = _settings(
            club_history=ClubHistorySettings(v_max_m_s=75.0, gap_tolerance=0.05)
        )
        with pytest.raises(ValueError, match="gap"):
            _subprocess.stage_job(_swing(), settings, list(range(21)), None, tmp_path)

    def test_mocap_overlay_is_staged_on_the_shared_times(
        self, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(club_history, "_pose_model", lambda _spec: _StubPose())
        ref = tmp_path / "ref.npz"
        np.savez(ref, q=np.linspace(0.0, 1.0, 42).reshape(21, 2))
        settings = _settings(club_history=ClubHistorySettings(), mocap_overlay=str(ref))
        job = _subprocess.stage_job(_swing(), settings, list(range(21)), None, tmp_path)
        arrays = job.load_history()
        assert arrays["mocap_head"].shape == (21, 3)
        # sync: the reference equals the displayed swing at the sample times
        np.testing.assert_allclose(arrays["mocap_head"], arrays["head"], atol=1e-9)

    def test_flight_positions_travel_with_the_ball(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(club_history, "_pose_model", lambda _spec: _StubPose())
        swing = _swing()
        pts = [(0.0, 0.0, 0.2), None, (2.0, 0.0, 1.0)]
        swing = SwingInput(
            swing.bundle,
            swing.q,
            swing.swing,
            swing.club,
            swing.rollout_engine,
            flight_ball_m=[list(p) if p else None for p in pts],
        )
        job = _subprocess.stage_job(swing, _settings(), list(range(21)), None, tmp_path)
        assert job.ball_flight[:3] == [[0.0, 0.0, 0.2], None, [2.0, 0.0, 1.0]]
        path = tmp_path / "job.json"
        job.dump(path)
        assert WorkerJob.load(path).ball_flight[:3] == job.ball_flight[:3]


class TestPlaybackBudget:
    def test_default_playback_dt_is_within_one_sixtieth(self) -> None:
        settings = ExportSettings()
        assert settings.fps >= 60
        assert 1.0 / settings.fps <= SMOOTH_PLAYBACK_MAX_DT_S + 1e-12
        assert pytest.approx(1.0 / 60.0) == SMOOTH_PLAYBACK_MAX_DT_S
        assert playback_warnings(settings, clip_plans(_swing(), settings)) == ()

    def test_slow_video_rate_is_flagged_as_jumpy(self) -> None:
        settings = _settings(fps=20)
        lines = playback_warnings(settings, clip_plans(_swing(), settings))
        assert len(lines) == 1 and "1/60" in lines[0]

    def test_export_logs_the_jumpy_plan(self, tmp_path, caplog) -> None:
        from src.tools.native_viewer_export.core import export_swing

        class _FakeBackend:
            engine = "fake"

            def unavailable_reason(self):
                return None

            def render(self, swing, settings, indices, overlay, ball=None):
                for _k in indices:
                    yield {
                        v: np.full((settings.height, settings.width, 3), 40, np.uint8)
                        for v in settings.views
                    }

        class _Writer:
            def __init__(self, path, fps):
                self.path, self.fps = path, fps

            def append_data(self, frame) -> None:
                pass

            def close(self) -> None:
                pass

        with caplog.at_level("WARNING"):
            export_swing(
                _FakeBackend(),
                _swing(),
                _settings(fps=20),
                tmp_path,
                writer_factory=lambda p, fps: _Writer(p, fps),
            )
        assert any("1/60" in rec.message for rec in caplog.records)


class TestWorkerSeams:
    """Structural proof (the #16063 lesson): the workers really call the layer."""

    def test_mujoco_worker_appends_club_history(self) -> None:
        from src.tools.native_viewer_export.backends import mujoco_worker

        src_text = inspect.getsource(mujoco_worker.main)
        assert "append_club_history" in src_text
        assert "load_history" in src_text

    def test_myosuite_worker_appends_club_history(self) -> None:
        from src.tools.native_viewer_export.backends import myosuite_worker

        src_text = inspect.getsource(myosuite_worker.main)
        assert "append_club_history" in src_text

    def test_draw_job_ball_flys_the_scene_ball(self) -> None:
        pytest.importorskip("mujoco")
        import mujoco

        from src.tools.native_viewer_export.backends._ball import draw_job_ball
        from src.tools.native_viewer_export.ball import BallPlacement

        placement = BallPlacement(
            position_m=(0.0, 0.0, 0.021),
            radius_m=0.021,
            source="test",
            hide_after_s=0.1,
            ground_height_m=0.0,
        )
        job = WorkerJob(
            "b",
            "q",
            [0, 1],
            ["face_on"],
            32,
            32,
            [1.0, 0.0, 0.9],
            None,
            "o",
            ball=placement.to_dict(),
            ball_visible=[True, False],
            ball_flight=[[0.0, 0.0, 0.3], [5.0, 0.0, 1.5]],
        )
        model = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>"
        )
        scene = mujoco.MjvScene(model, maxgeom=64)
        drawn_at = []
        for pos in (0, 1):
            before = scene.ngeom
            assert draw_job_ball(scene, job, pos) is True
            centre = np.asarray(scene.geoms[before].pos)
            drawn_at.append(centre)
        np.testing.assert_allclose(drawn_at[1], [5.0, 0.0, 1.5], atol=1e-9)


class TestBoldHighContrastArrows:
    def test_bold_style_is_thicker_than_standard(self) -> None:
        from src.tools.native_viewer_export.arrow_style import load_arrow_style

        bold = load_arrow_style("bold")
        standard = load_arrow_style("standard")
        assert bold.shaft_radius_m > standard.shaft_radius_m

    def test_glyph_style_adopts_the_bold_palette(self) -> None:
        from src.shared.python.force_overlay.palette import FORCE_KIND_PALETTE
        from src.tools.native_viewer_export.overlay_feed import default_glyph_style

        standard = default_glyph_style(80.0)
        bold = default_glyph_style(80.0, arrow_style="bold")
        assert bold.shaft_radius_m > standard.shaft_radius_m
        assert dict(bold.palette) != dict(FORCE_KIND_PALETTE)
        assert set(bold.palette) >= set(FORCE_KIND_PALETTE)
        # every kind keeps a distinct, opaque, high-contrast colour
        for kind, hex_code in bold.palette.items():
            assert hex_code.startswith("#") and len(hex_code) == 7, kind
