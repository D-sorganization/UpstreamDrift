"""Distinct FSP/ISP swing-plane overlays and the synced mocap reference (#16082 D1).

The functional swing plane (Kwon fit) and the instantaneous shaft-and-hub plane
must be visually distinct, carry an explicit validity mask (no invented planes
at degenerate poses), and the mocap reference overlay must play in sync with
the exported swing (shared frame times, no time-shifted poses).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.tools.native_viewer_export.club_history import ClubTrack
from src.tools.native_viewer_export.mocap_overlay import (
    MocapOverlaySettings,
    load_mocap_q,
    mocap_frames,
)
from src.tools.native_viewer_export.swing_planes import (
    PlaneOverlaySettings,
    fsp_frame,
    isp_frames,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _plane_track(n: int = 90, dt: float = 0.01) -> ClubTrack:
    """Clubhead sweeping on a tilted plane through the origin + (0, 0, 1)."""
    t = np.arange(n) * dt
    r, tilt = 0.9, np.deg2rad(60.0)  # 60 deg from vertical plane normal
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, np.cos(tilt), np.sin(tilt)])
    phase = 2.0 * np.pi * t / (n * dt)
    head = 0.5 * (
        u[None, :] * np.cos(phase)[:, None] + v[None, :] * np.sin(phase)[:, None]
    )
    head = head + np.array([1.2, 0.0, 0.6])
    grip = np.tile(np.array([1.2, 0.0, 1.1]), (n, 1))
    return ClubTrack(times_s=t, head_m=head, grip_m=grip)


class TestPlaneSettings:
    def test_defaults_are_valid_and_distinct(self) -> None:
        settings = PlaneOverlaySettings()
        assert settings.fsp_rgba[:3] != settings.isp_rgba[:3]
        assert settings.isp_radius_m < settings.fsp_radius_m

    @pytest.mark.parametrize(
        "overrides",
        [
            {"fsp_radius_m": 0.0},
            {"thickness_m": -0.01},
            {"isp_rgba": (1.0, 0.0, 0.0)},
            {"fsp_before_s": float("nan")},
        ],
    )
    def test_bad_values_raise(self, overrides: dict) -> None:
        with pytest.raises(ValueError):
            PlaneOverlaySettings(**overrides)

    def test_same_rgba_for_both_planes_is_refused(self) -> None:
        with pytest.raises(ValueError, match="distinct"):
            PlaneOverlaySettings(isp_rgba=(1.0, 0.65, 0.1, 0.55))

    def test_roundtrips_through_dict(self) -> None:
        settings = PlaneOverlaySettings(fsp_radius_m=1.4)
        assert PlaneOverlaySettings.from_dict(settings.to_dict()) == settings


class TestFsp:
    def test_recovers_the_fitted_plane_normal(self) -> None:
        track = _plane_track()
        frame = fsp_frame(track, impact_time_s=None, settings=PlaneOverlaySettings())
        assert frame is not None
        normal = np.asarray(frame["normal"])
        assert np.linalg.norm(normal) == pytest.approx(1.0, abs=1e-9)
        expected = np.array([0.0, -np.sin(np.deg2rad(60.0)), np.cos(np.deg2rad(60.0))])
        expected = expected / np.linalg.norm(expected)
        assert abs(float(normal @ expected)) == pytest.approx(1.0, abs=1e-6)
        assert normal[2] >= 0.0  # deterministic hemisphere

    def test_window_uses_only_impact_neighbourhood_points(self) -> None:
        track = _plane_track(n=200, dt=0.01)
        broken = track.head_m.copy()
        broken[:120] += np.array([0.0, 4.0, 0.0])  # off-plane garbage early on
        wild = ClubTrack(times_s=track.times_s, head_m=broken, grip_m=track.grip_m)
        settings = PlaneOverlaySettings(fsp_before_s=0.35, fsp_after_s=0.15)
        frame = fsp_frame(wild, impact_time_s=1.8, settings=settings)
        assert frame is not None
        expected = np.array([0.0, -np.sin(np.deg2rad(60.0)), np.cos(np.deg2rad(60.0))])
        expected = expected / np.linalg.norm(expected)
        assert abs(float(np.asarray(frame["normal"]) @ expected)) > 0.999

    def test_degenerate_points_yield_no_plane_not_a_fabricated_one(self) -> None:
        t = np.arange(10) * 0.02
        line = np.stack([t, np.zeros_like(t), np.ones_like(t)], axis=1) * 0.1
        track = ClubTrack(
            times_s=t, head_m=line, grip_m=np.tile([0.0, 0.0, 1.4], (10, 1))
        )
        assert (
            fsp_frame(track, impact_time_s=None, settings=PlaneOverlaySettings())
            is None
        )


class TestIsp:
    def test_states_carry_an_explicit_validity_mask(self) -> None:
        track = _plane_track()
        frames = isp_frames(track)
        assert len(frames) == 90
        assert any(f["valid"] for f in frames), "a sweeping arc has an ISP"
        for f in frames:
            normal = np.asarray(f["normal"])
            if f["valid"]:
                assert np.linalg.norm(normal) == pytest.approx(1.0, abs=1e-9)
            else:
                assert np.allclose(normal, 0.0)  # never an invented direction

    def test_stationary_club_is_invalid_not_zero_curvature(self) -> None:
        t = np.arange(8) * 0.02
        head = np.tile(np.array([0.5, 0.0, 1.0]), (8, 1))
        grip = np.tile(np.array([1.2, 0.0, 1.2]), (8, 1))
        frames = isp_frames(ClubTrack(times_s=t, head_m=head, grip_m=grip))
        assert not any(f["valid"] for f in frames)
        assert all(np.allclose(f["normal"], 0.0) for f in frames)

    def test_isp_normal_stays_in_plane_with_shaft_and_head(self) -> None:
        track = _plane_track()
        for i, frame in enumerate(isp_frames(track)):
            if not frame["valid"]:
                continue
            normal = np.asarray(frame["normal"])
            shaft = track.head_m[i] - track.grip_m[i]
            assert abs(float(normal @ shaft)) == pytest.approx(0.0, abs=1e-6)


class TestMocapLoad:
    def test_reads_q_and_times(self, tmp_path) -> None:
        q = np.linspace(0.0, 1.0, 24).reshape(12, 2)
        np.savez(tmp_path / "ref.npz", q=q)
        rows, times = load_mocap_q(tmp_path / "ref.npz", dt_s=0.05)
        assert rows.shape == (12, 2)
        assert np.allclose(times, np.arange(12) * 0.05)
        stamped = np.arange(12) * 0.1
        np.savez(tmp_path / "ref2.npz", q=q, times_s=stamped)
        _, times = load_mocap_q(tmp_path / "ref2.npz", dt_s=0.05)
        assert np.allclose(times, stamped)

    def test_rejects_bad_payloads(self, tmp_path) -> None:
        np.savez(tmp_path / "noq.npz", v=np.zeros((4, 2)))
        with pytest.raises(ValueError, match="q"):
            load_mocap_q(tmp_path / "noq.npz", dt_s=0.05)
        np.savez(tmp_path / "tiny.npz", q=np.zeros((1, 2)))
        with pytest.raises(ValueError):
            load_mocap_q(tmp_path / "tiny.npz", dt_s=0.05)

    def test_settings_validate(self) -> None:
        MocapOverlaySettings()
        with pytest.raises(ValueError):
            MocapOverlaySettings(shaft_radius_m=0.0)


class _StubPose:
    def __init__(self, scale: float = 0.3) -> None:
        self.scale = scale

    def body_world(self, coords: dict) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, 3] = (self.scale * coords["swing"], 0.0, 1.0)
        return pose

    def grip_midpoint_world(self, coords: dict) -> np.ndarray:
        return np.array((self.scale * coords["swing"], 0.1, 1.5))


def test_mocap_frames_sync_on_the_shared_video_times() -> None:
    # reference captured at 25 Hz, export playing at 60 Hz: sync means the
    # overlay shows the interpolated reference pose at the frame's own time
    rows = np.array([[0.0], [1.0], [2.0]])
    times = np.array([0.0, 0.5, 1.0])
    video = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    frames = mocap_frames(_StubPose(), ("swing",), rows, times, video)
    assert frames["head"].shape == (5, 3)
    assert np.allclose(frames["head"][2], [0.3, 0.0, 1.0])
    assert np.allclose(frames["head"][1], [0.15, 0.0, 1.0])  # interpolated
    assert np.allclose(frames["grip"][4], [0.6, 0.1, 1.5])


def test_mocap_frames_refuse_times_outside_the_capture() -> None:
    with pytest.raises(ValueError):
        mocap_frames(
            _StubPose(),
            ("swing",),
            np.array([[0.0], [1.0]]),
            np.array([0.0, 1.0]),
            np.array([0.5, 1.2]),
        )


def test_mocap_coordinate_width_must_match_the_order() -> None:
    with pytest.raises(ValueError):
        mocap_frames(
            _StubPose(),
            ("swing",),
            np.zeros((3, 2)),
            np.arange(3) * 0.1,
            np.arange(3) * 0.1,
        )
