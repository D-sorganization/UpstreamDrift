"""Grip-hub frames feeding the export's side panel (#16082 Phase 2, #16090/#16092)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.biomechanics.frames import (
    ClubKinematics,
    ClubWrench,
    compute_reference_frames,
)
from src.tools.native_viewer_export import side_panel_frames as spf
from src.tools.native_viewer_export.core import ClipOverlays
from src.tools.native_viewer_export.side_panel_compositor import (
    DIVIDER_PX,
    SERIES_CATALOG,
    SidePanelCompositor,
    SidePanelConfig,
)
from tests.unit.tools.native_viewer_export.test_inset_strip import _export, _feed

pytestmark = pytest.mark.unit

DT = 1e-3
R = 1.2  # clubhead circle radius about the hub (m)
OMEGA = 6.0  # rad/s
FORCE = np.array([3.0, -2.0, 5.0])


def _circle(n: int = 400, still: int = 0) -> ClubKinematics:
    """Hub at the origin, head on a circle in z=0 after ``still`` resting samples."""
    t = np.arange(n) * DT
    phase = OMEGA * np.clip(t - still * DT, 0.0, None)
    head = R * np.c_[np.cos(phase), np.sin(phase), np.zeros(n)]
    speed = np.where(np.arange(n) < still, 0.0, R * OMEGA)
    vel = speed[:, None] * np.c_[-np.sin(phase), np.cos(phase), np.zeros(n)]
    acc = -(speed**2 / R)[:, None] * np.c_[np.cos(phase), np.sin(phase), np.zeros(n)]
    return ClubKinematics(
        times_s=t,
        grip_hub_m=np.zeros((n, 3)),
        clubhead_m=head,
        clubhead_velocity_m_s=vel,
        clubhead_acceleration_m_s2=acc,
        shaft_axis=head,
        face_normal=np.tile([0.0, 0.0, 1.0], (n, 1)),
    )


def _dto(kin: ClubKinematics):
    n = np.asarray(kin.times_s).size
    wrench = ClubWrench(
        force_n=np.tile(FORCE, (n, 1)),
        torque_nm=np.zeros((n, 3)),
        point_m=np.zeros((n, 3)),
    )
    return compute_reference_frames(kin, wrench)


def test_records_carry_every_catalog_id_in_engine_report_order() -> None:
    kin = _circle()
    records = spf.frame_records(_dto(kin))
    assert len(records) == 400
    rec = records[100]
    assert set(rec["components"]) == set(SERIES_CATALOG)
    phase = OMEGA * rec["time_s"]
    tangent = np.array([-np.sin(phase), np.cos(phase), 0.0])
    inward = -np.array([np.cos(phase), np.sin(phase), 0.0])
    c = rec["components"]
    assert c["force_isp_in"] == pytest.approx(FORCE @ tangent, abs=1e-9)
    assert c["force_isp_out"] == pytest.approx(FORCE @ inward, abs=1e-9)
    assert abs(c["force_isp_about"]) == pytest.approx(5.0, abs=1e-9)
    assert c["velocity_isp_in"] == pytest.approx(R * OMEGA, abs=1e-9)
    assert c["force_club_face"] == pytest.approx(5.0, abs=1e-9)
    assert c["force_club_shaft"] == pytest.approx(FORCE @ -inward, abs=1e-9)


def test_isp_gap_at_address_while_club_frame_stays_drawn() -> None:
    records = spf.frame_records(_dto(_circle(still=50)))
    assert not records[10]["isp_valid"] and records[200]["isp_valid"]
    assert np.isnan(records[10]["components"]["force_isp_in"])
    assert np.isfinite(records[10]["components"]["force_club_shaft"])
    series = SidePanelCompositor(records, SidePanelConfig()).series
    isp_in = series.panels[0].curves[0]
    assert np.isnan(isp_in.values[0]) and np.isfinite(isp_in.values[-1])


def test_unmeasured_wrench_samples_are_not_reported_never_zero() -> None:
    kin = _circle()
    valid = np.ones(400, bool)
    valid[5] = False
    rec = spf.frame_records(_dto(kin), valid)[5]["components"]
    assert rec["force_club_shaft"] is None and rec["torque_isp_about"] is None
    assert rec["velocity_club_face"] is not None
    with pytest.raises(ValueError, match="wrench_valid"):
        spf.frame_records(_dto(kin), valid[:3])


def _analysis(force, couple, mid):
    return SimpleNamespace(
        net_force_n=force, couple_at_midpoint_nm=couple, midpoint_m=mid
    )


def test_grip_wrench_masks_unavailable_solves() -> None:
    hub = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]])
    analyses = [
        _analysis((1.0, 2.0, 3.0), (0.0, 0.0, 1.0), (0.0, 0.1, 1.0)),
        _analysis(None, None, None),
        _analysis((np.nan, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ]
    wrench, valid = spf.grip_wrench(analyses, hub)
    assert valid.tolist() == [True, False, False]
    assert np.asarray(wrench.force_n)[0].tolist() == [1.0, 2.0, 3.0]
    assert np.all(np.isfinite(np.asarray(wrench.force_n)))
    assert np.asarray(wrench.point_m)[2].tolist() == hub[2].tolist()


def test_panel_widens_a_720p_frame_beside_the_render() -> None:
    records = spf.frame_records(_dto(_circle()))
    panel = SidePanelCompositor(records, SidePanelConfig())
    frame = np.full((720, 1280, 3), 40, np.uint8)
    out = spf.draw_all(ClipOverlays(side_panel=panel), 0.2, {"face_on": frame})
    assert out["face_on"].shape == (720, 1280 + DIVIDER_PX + 435, 3)
    assert (out["face_on"][:, :1280] == frame).all()  # the 3D render is untouched


def test_off_or_unavailable_panel_leaves_frames_and_records_why() -> None:
    frame = np.full((36, 64, 3), 40, np.uint8)
    off = SimpleNamespace(side_panel=None)
    assert spf.with_panel(None, None, off, None) is None
    assert spf.manifest_record(None) is None
    why = ClipOverlays(side_panel=spf.NO_GRIP)
    assert spf.draw_all(why, 0.0, {"v": frame})["v"] is frame
    assert spf.manifest_record(why) == spf.NO_GRIP
    assert spf.side_panel_dto(None, object(), None) == spf.NO_GRIP
    with pytest.raises(TypeError, match="SidePanelConfig"):
        spf.with_panel(None, None, SimpleNamespace(side_panel="force_isp_in"), None)


def test_export_draws_the_side_panel_on_every_frame(tmp_path, monkeypatch) -> None:
    records = spf.frame_records(_dto(_circle()))
    monkeypatch.setattr(spf, "side_panel_dto", lambda *a, **k: records)
    result, sink = _export(tmp_path, _feed(), side_panel=SidePanelConfig())
    for writer in sink.values():
        assert {f.shape for f in writer.frames} == {(360, 640 + DIVIDER_PX + 218, 3)}
        assert all((f[:, :640] == 40).all() for f in writer.frames)
    assert result.side_panel["selected"] == list(SidePanelConfig().series)


def test_export_without_feed_records_why_and_keeps_frame_size(tmp_path) -> None:
    result, sink = _export(tmp_path, None, side_panel=SidePanelConfig())
    assert result.side_panel == spf.NO_GRIP
    assert {f.shape for w in sink.values() for f in w.frames} == {(360, 640, 3)}


def test_cli_side_panel_flag_builds_the_config() -> None:
    from src.tools.native_viewer_export import cli

    assert spf.side_panel_config(None) is None
    assert spf.side_panel_config("default") == SidePanelConfig()
    picked = spf.side_panel_config("force_isp_about, velocity_club_face")
    assert picked.series == ("force_isp_about", "velocity_club_face")
    with pytest.raises(ValueError):
        spf.side_panel_config(" , ")
    with pytest.raises(ValueError):
        spf.side_panel_config("not_a_series")
    argv = [
        "--bundle",
        "b.npz",
        "--out",
        "o",
        "--swing",
        "s",
        "--side-panel",
        "default",
    ]
    args = cli.build_parser().parse_args(argv)
    assert args.side_panel == "default"


HUB = np.array([0.0, 0.0, 0.5])  # off the world origin, so a zeroed hub fails


class _CircleClub:
    """Closed-form FK: head circles the hub; toe along the path, normal +z."""

    def _radial(self, c):
        p = OMEGA * c["t"]
        return np.array([np.cos(p), np.sin(p), 0.0]), np.array(
            [-np.sin(p), np.cos(p), 0.0]
        )

    def grip_midpoint_world(self, c):
        return HUB.copy()

    def face_world(self, c):
        r, tan = self._radial(c)
        return SimpleNamespace(
            centre_m=HUB + R * r, normal=np.array([0.0, 0.0, 1.0]), toe=tan, grip=r
        )


def _circle_swing(rate_hz: float, n: int):
    t = np.arange(n) / rate_hz
    bundle = SimpleNamespace(coordinate_order=("t",))
    return SimpleNamespace(bundle=bundle, q=t[:, None], source_times_s=t, n_states=n)


_FEED = SimpleNamespace(
    grip_analyses=lambda rows: [_analysis(FORCE, np.zeros(3), HUB) for _ in rows]
)


def test_club_kinematics_derives_hub_shaft_and_dt_scaled_rates() -> None:
    swing = _circle_swing(1000.0, 400)
    kin = spf.club_kinematics(_CircleClub(), swing, np.arange(400))
    phase = OMEGA * swing.source_times_s[1:-1]
    radial = np.c_[np.cos(phase), np.sin(phase), np.zeros(phase.size)]
    tangent = np.c_[-np.sin(phase), np.cos(phase), np.zeros(phase.size)]
    np.testing.assert_allclose(kin.grip_hub_m, np.tile(HUB, (400, 1)))
    shaft = np.asarray(kin.shaft_axis)[1:-1]
    np.testing.assert_allclose(
        shaft / np.linalg.norm(shaft, axis=1)[:, None], radial, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(kin.clubhead_velocity_m_s)[1:-1], R * OMEGA * tangent, atol=1e-4
    )
    acc = np.asarray(kin.clubhead_acceleration_m_s2)[2:-2]
    np.testing.assert_allclose(acc, -R * OMEGA**2 * radial[1:-1], atol=1e-3)


def test_fsp_mask_stops_at_impact() -> None:
    kin = _circle()
    mask = spf._fsp_mask(kin, impact_s=0.2)
    assert mask.sum() >= 3
    assert float(np.asarray(kin.times_s)[mask].max()) <= 0.2


def test_club_frame_toe_heel_is_the_models_own_toe_axis() -> None:
    records = spf.side_panel_dto(_circle_swing(1000.0, 400), _FEED, None, _CircleClub())
    c = records[len(records) // 2]["components"]
    phase = OMEGA * records[len(records) // 2]["time_s"]
    toe = np.array([-np.sin(phase), np.cos(phase), 0.0])
    assert c["velocity_club_toe_heel"] == pytest.approx(R * OMEGA, abs=1e-4)
    assert c["force_club_toe_heel"] == pytest.approx(FORCE @ toe, abs=1e-9)
    radial = np.array([np.cos(phase), np.sin(phase), 0.0])  # hub to face centre
    assert c["force_club_shaft"] == pytest.approx(FORCE @ radial, abs=1e-9)


@pytest.mark.parametrize(
    ("rate_hz", "n"),
    [
        (60.0, 600),
        (60.0, 601),
        (100.0, 600),
        (100.0, 601),
        (240.0, 2397),
        (240.0, 2398),
        (1000.0, 1401),
    ],
)
def test_panel_grid_keeps_the_frame_engine_rate_at_any_length(rate_hz, n) -> None:
    records = spf.side_panel_dto(_circle_swing(rate_hz, n), _FEED, None, _CircleClub())
    assert not isinstance(records, str), records
    times = [r["time_s"] for r in records]
    assert 3 <= len(records) <= spf.MAX_SAMPLES
    assert times[0] == 0.0 and times[-1] == pytest.approx((n - 1) / rate_hz)


@pytest.mark.parametrize(("rate_hz", "n"), [(20.0, 101), (20.0, 251), (50.0, 201)])
def test_source_slower_than_60_fps_is_unavailable_not_an_abort(rate_hz, n) -> None:
    reason = spf.side_panel_dto(_circle_swing(rate_hz, n), _FEED, None, _CircleClub())
    assert isinstance(reason, str) and "60 fps" in reason
