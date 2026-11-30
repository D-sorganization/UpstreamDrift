"""Clubhead trace ribbon and stroboscopic frozen-shaft history (#16082 PR-D1).

Pure-geometry contracts (DbC) plus the MuJoCo-family scene draw layer. Lane D
of epic #16082 (expert panel th_f5086f9eb4f5): zero-gap continuous world-space
clubhead ribbon and a user-tunable strobe history persisting past shaft poses.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.tools.native_viewer_export.club_history import (
    ClubHistorySettings,
    ClubTrack,
    build_track,
    flight_ball_positions,
    frozen_shafts,
    resolve_at,
    ribbon_segments,
    strobe_indices,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _arc_track(n: int = 60, dt: float = 1.0 / 60.0) -> ClubTrack:
    """Fastest realistic driver arc: a 60 m/s head on a 0.9 m radius."""
    t = np.arange(n) * dt
    r = 0.9
    omega = 60.0 / r
    head = np.stack(
        [r * np.sin(omega * t), np.zeros(n), 1.0 + r * np.cos(omega * t)], axis=1
    )
    grip = np.tile(np.array([0.0, 0.0, 1.5]), (n, 1))
    return ClubTrack(times_s=t, head_m=head, grip_m=grip)


class TestSettings:
    def test_defaults_are_valid(self) -> None:
        settings = ClubHistorySettings()
        assert settings.strobe_hz > 0 and settings.ribbon_radius_m > 0

    @pytest.mark.parametrize(
        "overrides",
        [
            {"ribbon_radius_m": 0.0},
            {"ribbon_radius_m": float("nan")},
            {"ribbon_max_segments": 0},
            {"strobe_hz": -1.0},
            {"strobe_hold_s": 0.0},
            {"v_max_m_s": float("inf")},
            {"ribbon_rgba": (1.0, 0.0, 0.0)},
            {"ribbon_rgba": (1.0, 0.0, 0.0, 2.0)},
        ],
    )
    def test_bad_values_raise_value_error(self, overrides: dict) -> None:
        with pytest.raises(ValueError):
            ClubHistorySettings(**overrides)

    def test_roundtrips_through_dict(self) -> None:
        settings = ClubHistorySettings(strobe_hz=12.0, strobe_hold_s=0.8)
        assert ClubHistorySettings.from_dict(settings.to_dict()) == settings


class TestTrack:
    def test_shape_and_monotonicity_are_enforced(self) -> None:
        t = np.arange(4) * 0.02
        head = np.zeros((4, 3))
        grip = np.zeros((4, 3))
        ClubTrack(times_s=t, head_m=head, grip_m=grip)  # valid
        with pytest.raises(ValueError):
            ClubTrack(times_s=t, head_m=head[:3], grip_m=grip)
        with pytest.raises(ValueError):
            ClubTrack(times_s=t[::-1].copy(), head_m=head, grip_m=grip)
        bad = head.copy()
        bad[1, 0] = np.nan
        with pytest.raises(ValueError):
            ClubTrack(times_s=t, head_m=bad, grip_m=grip)

    def test_smooth_arc_meets_the_zero_gap_budget(self) -> None:
        track = _arc_track()
        assert track.checked(ClubHistorySettings()) is track

    def test_jumpy_source_violates_the_v_max_dt_budget(self) -> None:
        track = _arc_track()
        broken = track.head_m.copy()
        broken[7] += np.array([9.0, 0.0, 0.0])  # ~540 m/s between 60 fps frames
        jumpy = ClubTrack(times_s=track.times_s, head_m=broken, grip_m=track.grip_m)
        with pytest.raises(ValueError, match="gap"):
            jumpy.checked(ClubHistorySettings())

    def test_peak_speed_measures_the_head_series(self) -> None:
        assert 55.0 < _arc_track().peak_speed_m_s <= 61.0


class _StubPose:
    """Club head advances 0.3 m per unit of the 'swing' coordinate."""

    def body_world(self, coords: dict) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, 3] = (0.3 * coords["swing"], 0.0, 1.0)
        return pose

    def grip_midpoint_world(self, coords: dict) -> np.ndarray:
        return np.array((0.3 * coords["swing"], 0.1, 1.5))


def test_build_track_follows_the_pose_rows() -> None:
    q = np.array([[0.0], [1.0], [2.0]])
    track = build_track(_StubPose(), ("swing",), q, np.array([0.0, 0.5, 1.0]))
    assert np.allclose(track.head_m[:, 0], [0.0, 0.3, 0.6])
    assert np.allclose(track.grip_m[2], [0.6, 0.1, 1.5])


def test_resolve_at_interpolates_head_and_grip() -> None:
    track = build_track(
        _StubPose(), ("swing",), np.array([[0.0], [2.0]]), np.array([0.0, 1.0])
    )
    mid = resolve_at(track, np.array([0.5]))
    assert np.allclose(mid.head_m[0], [0.3, 0.0, 1.0])
    assert np.allclose(mid.grip_m[0], [0.3, 0.1, 1.5])
    with pytest.raises(ValueError):
        resolve_at(track, np.array([1.5]))  # outside the captured series


class TestRibbon:
    def test_chain_is_continuous_and_ends_at_the_current_head(self) -> None:
        track = _arc_track()
        settings = ClubHistorySettings(ribbon_max_segments=1200)
        segs = ribbon_segments(track, 30, settings)
        assert segs.shape == (30, 2, 3)
        assert np.allclose(segs[0, 0], track.head_m[0])
        assert np.allclose(segs[1:, 0, :], segs[:-1, 1, :])  # zero gaps
        assert np.allclose(segs[-1, 1], track.head_m[30])

    def test_window_caps_the_segment_count(self) -> None:
        track = _arc_track()
        segs = ribbon_segments(track, 50, ClubHistorySettings(ribbon_max_segments=8))
        assert segs.shape == (8, 2, 3)
        assert np.allclose(segs[-1, 1], track.head_m[50])


class TestStrobe:
    def test_captures_run_at_the_configured_frequency(self) -> None:
        track = _arc_track(n=121, dt=0.01)  # 1.2 s of 100 Hz samples
        idx = strobe_indices(track, ClubHistorySettings(strobe_hz=8.0))
        assert idx[0] == 0
        assert len(idx) == 10  # one capture every 1/8 s over the 1.2 s series

    def test_newest_capture_is_the_current_shaft_at_full_alpha(self) -> None:
        track = _arc_track(n=121, dt=0.01)
        settings = ClubHistorySettings(strobe_hz=8.0, strobe_hold_s=0.5)
        idx = strobe_indices(track, settings)
        captured = frozen_shafts(track, idx[-1], settings)
        a, b, alpha = captured[-1]  # newest last
        assert np.allclose(a, track.grip_m[idx[-1]])
        assert np.allclose(b, track.head_m[idx[-1]])
        assert alpha == pytest.approx(settings.strobe_rgba[3])

    def test_captures_persist_then_expire_and_show_the_past(self) -> None:
        track = _arc_track(n=121, dt=0.01)
        settings = ClubHistorySettings(strobe_hz=8.0, strobe_hold_s=0.5)
        idx = strobe_indices(track, settings)
        tail = frozen_shafts(track, 120, settings)
        assert tail
        held = np.array([np.asarray(b) for _, b, _ in tail])
        for i in idx:
            age = track.times_s[120] - track.times_s[i]
            inside = 0.0 <= age <= settings.strobe_hold_s + 1e-9
            assert inside == any(np.allclose(h, track.head_m[i]) for h in held)
        # frozen poses show PAST shaft poses, never a re-draw of the live club
        assert not np.allclose(held[0], track.head_m[120])

    def test_alpha_fades_monotonically_with_age(self) -> None:
        track = _arc_track(n=121, dt=0.01)
        settings = ClubHistorySettings(strobe_hz=8.0, strobe_hold_s=1.5)
        alphas = [alpha for _, _, alpha in frozen_shafts(track, 120, settings)]
        assert len(alphas) >= 3
        assert alphas == sorted(alphas)  # oldest (first) is the faintest

    def test_disabled_strobe_returns_nothing(self) -> None:
        track = _arc_track()
        assert frozen_shafts(track, 20, ClubHistorySettings(strobe_enabled=False)) == []


class TestFlightBallPositions:
    def test_none_before_impact_and_the_ball_point_after(self) -> None:
        def flown(t: float):
            if t < 1.0:
                return None
            return np.array([[0.0, 0.0, 0.0], [t, 0.0, 2.0]])

        got = flight_ball_positions(flown, [0.5, 1.0, 2.0])
        assert got[0] is None
        assert np.allclose(got[1], [1.0, 0.0, 2.0])
        assert np.allclose(got[2], [2.0, 0.0, 2.0])


class TestSceneDraw:
    """The MuJoCo-family scene layer: capsules, discs and the geom budget."""

    @pytest.fixture()
    def scene(self):
        mujoco = pytest.importorskip("mujoco")
        model = mujoco.MjModel.from_xml_string(
            "<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>"
        )
        return mujoco.MjvScene(model, maxgeom=256)

    @staticmethod
    def _arrays(track: ClubTrack, strobe: list[int]) -> dict:
        return {
            "head": track.head_m,
            "grip": track.grip_m,
            "times": track.times_s,
            "strobe": np.asarray(strobe, dtype=int),
        }

    def test_ribbon_alone_appends_one_cylinder_per_segment(self, scene) -> None:
        import mujoco

        from src.tools.native_viewer_export.backends._club_history import (
            append_club_history,
        )

        track = _arc_track()
        settings = ClubHistorySettings(ribbon_max_segments=1200, strobe_enabled=False)
        arrays = self._arrays(track, [])
        payload = {"club": settings.to_dict()}
        before = scene.ngeom
        added = append_club_history(scene, 10, arrays, payload)
        assert added == 10
        assert scene.ngeom == before + 10
        types = {int(scene.geoms[i].type) for i in range(before, scene.ngeom)}
        assert types == {int(mujoco.mjtGeom.mjGEOM_CYLINDER)}
        centre = np.asarray(scene.geoms[before].pos)
        mid = 0.5 * (track.head_m[0] + track.head_m[1])  # first drawn segment
        assert np.allclose(centre, mid, atol=1e-6)

    def test_strobe_adds_the_frozen_shafts_of_the_hold_window(self, scene) -> None:
        from src.tools.native_viewer_export.backends._club_history import (
            append_club_history,
        )

        track = _arc_track()
        settings = ClubHistorySettings(ribbon_max_segments=1200, strobe_hz=30.0)
        strobe = list(strobe_indices(track, settings))
        arrays = self._arrays(track, strobe)
        payload = {"club": settings.to_dict()}
        expected = 10 + len(frozen_shafts(track, 10, settings))
        assert append_club_history(scene, 10, arrays, payload) == expected

    def test_planes_and_mocap_draw_at_their_positions(self, scene) -> None:
        from src.tools.native_viewer_export.backends._club_history import (
            append_club_history,
        )

        track = _arc_track(n=30)
        arrays = {
            **self._arrays(track, []),
            "fsp_centre": np.array([0.0, 0.0, 1.0]),
            "fsp_normal": np.array([0.0, 1.0, 0.0]),
            "fsp_valid": np.array([1.0]),
            "isp_centre": np.tile([0.0, 0.0, 1.2], (30, 1)),
            "isp_normal": np.tile([0.0, 1.0, 0.0], (30, 1)),
            "isp_valid": np.ones(30),
            "mocap_head": track.head_m * 1.01,
            "mocap_grip": track.grip_m * 1.01,
        }
        planes = {
            "fsp_radius_m": 1.1,
            "isp_radius_m": 0.36,
            "thickness_m": 0.008,
            "fsp_rgba": [1.0, 0.65, 0.1, 0.55],
            "isp_rgba": [0.85, 0.15, 0.9, 0.8],
        }
        mocap = {
            "rgba": [0.15, 0.95, 0.35, 0.95],
            "shaft_radius_m": 0.007,
            "head_radius_m": 0.02,
        }
        payload = {
            "club": ClubHistorySettings(strobe_enabled=False).to_dict(),
            "planes": planes,
            "mocap": mocap,
        }
        plain_payload = {"club": payload["club"], "planes": None, "mocap": None}
        plain = append_club_history(scene, 10, self._arrays(track, []), plain_payload)
        drawn = append_club_history(scene, 10, arrays, payload)
        assert plain == 10
        assert drawn == plain + 2 + 2  # FSP disc, ISP disc, shaft line, head sphere

    def test_invalid_isp_position_skips_the_disc(self, scene) -> None:
        from src.tools.native_viewer_export.backends._club_history import (
            append_club_history,
        )

        track = _arc_track(n=30)
        planes = {
            "fsp_radius_m": 1.0,
            "isp_radius_m": 0.3,
            "thickness_m": 0.01,
            "fsp_rgba": [1.0, 1.0, 0.0, 0.5],
            "isp_rgba": [0.0, 1.0, 1.0, 0.9],
        }
        arrays = {
            **self._arrays(track, []),
            "fsp_centre": np.array([0.0, 0.0, 1.0]),
            "fsp_normal": np.array([0.0, 1.0, 0.0]),
            "fsp_valid": np.array([1.0]),
            "isp_centre": np.tile([0.0, 0.0, 1.2], (30, 1)),
            "isp_normal": np.tile([0.0, 1.0, 0.0], (30, 1)),
            "isp_valid": np.zeros(30),
        }
        payload = {
            "club": ClubHistorySettings(strobe_enabled=False).to_dict(),
            "planes": planes,
            "mocap": None,
        }
        added_invalid = append_club_history(scene, 2, arrays, payload)
        arrays["isp_valid"] = np.ones(30)
        added_valid = append_club_history(scene, 2, arrays, payload)
        assert added_invalid == 2 + 1  # ribbon + FSP
        assert added_valid == added_invalid + 1

    def test_planes_only_payload_draws_no_ribbon(self, scene) -> None:
        """--swing-planes alone (club payload None) adds planes, no trace."""
        from src.tools.native_viewer_export.backends._club_history import (
            append_club_history,
        )

        track = _arc_track(n=30)
        arrays = {
            **self._arrays(track, []),
            "isp_centre": np.tile([0.0, 0.0, 1.2], (30, 1)),
            "isp_normal": np.tile([0.0, 1.0, 0.0], (30, 1)),
            "isp_valid": np.ones(30),
        }
        payload = {
            "club": None,
            "planes": {
                "fsp_radius_m": 1.0,
                "isp_radius_m": 0.3,
                "thickness_m": 0.01,
                "fsp_rgba": [1.0, 1.0, 0.0, 0.5],
                "isp_rgba": [0.0, 1.0, 1.0, 0.9],
            },
            "mocap": None,
        }
        assert append_club_history(scene, 10, arrays, payload) == 1

    def test_geom_budget_is_honoured(self, scene) -> None:
        track = _arc_track()
        scene.maxgeom = scene.ngeom + 3
        arrays = self._arrays(track, [])
        payload = {
            "club": ClubHistorySettings(
                ribbon_max_segments=1200, strobe_enabled=False
            ).to_dict()
        }
        from src.tools.native_viewer_export.backends._club_history import (
            append_club_history,
        )

        assert append_club_history(scene, 20, arrays, payload) == 3
        assert scene.ngeom == scene.maxgeom
