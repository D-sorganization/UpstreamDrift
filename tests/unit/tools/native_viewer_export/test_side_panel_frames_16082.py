"""Grip-hub frames feeding the export's side panel (#16082 Phase 2, #16090/#16092)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.shared.python.biomechanics.frames import (
    ClubKinematics,
    ClubWrench,
    compute_reference_frames,
)
from src.tools.native_viewer_export import inset_strip
from src.tools.native_viewer_export import side_panel_frames as spf
from src.tools.native_viewer_export.club_pose import FaceWorld, face_axes
from src.tools.native_viewer_export.core import (
    ClipOverlays,
    ExportSettings,
    export_swing,
)
from src.tools.native_viewer_export.side_panel_compositor import (
    DIVIDER_PX,
    SERIES_CATALOG,
    SidePanelCompositor,
    SidePanelConfig,
)
from tests.unit.tools.native_viewer_export.test_inset_strip import (
    _Backend,
    _Writer,
    _export,
    _feed,
    _swing,
)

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


def _export_strip_and_panel(tmp_path, feed, hud):
    """A real export with the strip, the panel and a chosen HUD flag.

    ``test_inset_strip._export`` pins ``hud=False``, so it cannot ask for a strip
    that clears a HUD block the panel then widens.
    """
    settings = ExportSettings(
        views=("face_on",),
        multiview=False,
        width=640,
        height=360,
        speeds=(1.0, 0.5),
        impact_time_s=0.8,
        impact_card=False,
        ball=False,
        hud=hud,
        inset_strip=True,
        side_panel=SidePanelConfig(),
    )
    sink: dict = {}
    result = export_swing(
        _Backend(),
        _swing(),
        settings,
        tmp_path,
        overlay=feed,
        writer_factory=lambda p, fps: _Writer(sink, p),
    )
    return result, sink


def test_export_clears_the_hud_rows_and_still_widens_for_the_panel(
    tmp_path, monkeypatch
) -> None:
    """The #16110 strip clearance and this panel meet at one line of ``_export_clip``.

    Each side pins that line alone -- the strip suites never enable a panel and the
    panel suite never enables the strip -- so the combination created by merging
    main was unpinned: the strip must still receive the HUD block, and the panel
    must still widen every frame after it.
    """
    bands: list[object] = []
    real_draw = inset_strip.StripRenderer.draw

    def recording(self, frame, t_s, *rest):
        bands.append(rest[0] if rest else None)
        return real_draw(self, frame, t_s, *rest)

    monkeypatch.setattr(inset_strip.StripRenderer, "draw", recording)
    records = spf.frame_records(_dto(_circle()))
    monkeypatch.setattr(spf, "side_panel_dto", lambda *a, **k: records)

    result, sink = _export_strip_and_panel(tmp_path, _feed(), hud=True)
    assert bands, "the strip never drew"
    assert all(band is not None for band in bands), "the strip lost its HUD band"
    for writer in sink.values():
        assert {f.shape for f in writer.frames} == {(360, 640 + DIVIDER_PX + 218, 3)}
    assert result.inset_strip["kind"] == "grf"
    assert result.side_panel["selected"] == list(SidePanelConfig().series)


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
_ROOT = Path(__file__).resolve().parents[4]

#: Hub -> face-centre unit direction of the repo's anthropomorphic driver,
#: resolved in the model's own face triad (``club_pose.FaceWorld``): MuJoCo FK
#: over ``tests/fixtures/club_face/swing_q_driver.npz`` gives these three dots.
#: They sum to 1.00000004 in squares, so they are normalised here to keep the
#: closed forms in the polarity test exact.  The grip component is negative
#: because that axis points toward the crown, not down the shaft.
_SHAFT = np.array([0.601206, -0.145824, -0.785676])
SHAFT_TOE, SHAFT_NORMAL, SHAFT_GRIP = _SHAFT / np.linalg.norm(_SHAFT)
SHAFT_LEN_M = 0.17
_FACE_NORMAL_BODY = np.array([1.0, 0.0, 0.0])
_FACE_TOE_BODY = np.array([0.0, 0.0, 1.0])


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


class _LoftedClub:
    """Closed-form FK of a lofted club whose axes come from ``club_pose.face_axes``.

    ``face_axes`` is the model's own definition: ``grip = toe x normal``, toward
    the crown, and the shaft is *not* that line (it leans ``90 deg - lie`` off
    the toe line).  Placing the hub on the shaft line behind the face therefore
    gives ``shaft . grip < 0``, as measured on the repo's driver spec.
    :class:`_CircleClub` cannot express this: its ``grip = r`` together with
    ``centre_m = HUB + R r`` makes the shaft parallel to ``+grip`` by
    construction, which is why the polarity is pinned here instead.

    The club spins about the world ``z`` axis, which is the model's ``+toe``.
    """

    def grip_midpoint_world(self, c: dict) -> np.ndarray:
        return HUB.copy()

    def face_world(self, c: dict) -> FaceWorld:
        flat = face_axes(np.eye(4), np.zeros(3), _FACE_NORMAL_BODY, _FACE_TOE_BODY)
        spin = np.array(
            [
                [math.cos(OMEGA * c["t"]), -math.sin(OMEGA * c["t"]), 0.0],
                [math.sin(OMEGA * c["t"]), math.cos(OMEGA * c["t"]), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        shaft = SHAFT_LEN_M * (
            SHAFT_TOE * flat.toe + SHAFT_NORMAL * flat.normal + SHAFT_GRIP * flat.grip
        )
        return FaceWorld(
            HUB + spin @ shaft, spin @ flat.normal, spin @ flat.toe, spin @ flat.grip
        )


#: the model's ``+toe`` of that club is world ``z``, so a force along it reads
#: the frame's toe projection straight off the published chart values
_TOE_FEED = SimpleNamespace(
    grip_analyses=lambda rows: [
        _analysis(np.array([0.0, 0.0, 1.0]), np.zeros(3), HUB) for _ in rows
    ]
)


def _lofted_records() -> list[dict]:
    records = spf.side_panel_dto(
        _circle_swing(1000.0, 400), _TOE_FEED, None, _LoftedClub()
    )
    assert not isinstance(records, str), records
    return records


def test_toe_heel_column_of_a_lofted_club_points_heel_ward() -> None:
    """``e2 = e3 x e1`` is heel-ward once the shaft really leans off the grip."""
    c = _lofted_records()[200]["components"]
    toeward = math.hypot(SHAFT_TOE, SHAFT_GRIP)
    # e1 = unit(shaft); e2 = unit(face_normal x shaft); e3 = the normal minus its
    # shaft component, so its toe projection is -shaft.toe*shaft.normal/|e3|.
    assert c["force_club_shaft"] == pytest.approx(SHAFT_TOE, abs=1e-9)
    assert c["force_club_toe_heel"] == pytest.approx(SHAFT_GRIP / toeward, abs=1e-9)
    assert c["force_club_toe_heel"] < 0.0
    assert c["force_club_face"] == pytest.approx(
        -SHAFT_TOE * SHAFT_NORMAL / math.sqrt(1.0 - SHAFT_NORMAL**2), abs=1e-9
    )
    # the shaft column is the hub -> face-centre line, and the face-centre speed
    # of this pure spin is everywhere perpendicular to it
    assert c["velocity_club_shaft"] == pytest.approx(0.0, abs=1e-9)


_CLAIM_GT = re.compile(r"toe_heel > 0`+ is ([A-Za-z]+)-?ward")
_CLAIM_LT = re.compile(r"toe_heel < 0`+ is ([A-Za-z]+)-?ward")
_WARD_SIGN = {"toe": 1.0, "heel": -1.0}


def _published_sign(text: str, where: str) -> float:
    """The polarity a caller's own document publishes, ``+1`` for toeward."""
    match = _CLAIM_GT.search(text)
    assert match, f"{where} does not publish its toe_heel polarity"
    sign = _WARD_SIGN.get(match.group(1).lower())
    assert sign is not None, f"{where} names an unknown toe_heel direction"
    other = _CLAIM_LT.search(text)
    assert other is None or _WARD_SIGN.get(other.group(1).lower()) == -sign, (
        f"{where} contradicts its own toe_heel polarity"
    )
    return sign


def test_published_toe_heel_convention_matches_the_drawn_series() -> None:
    """grip_hub_reference_frames.tex:261 leaves the polarity to the caller.

    So the caller must state one, and it must state the one the engine draws.
    """
    drawn = _lofted_records()[200]["components"]["force_club_toe_heel"]
    measured = 1.0 if drawn > 0.0 else -1.0
    readme = _ROOT / "docs/research/grip_hub_reference_frames/README.md"
    for where, text in (
        ("side_panel_frames.py", spf.__doc__ or ""),
        (str(readme.name), readme.read_text(encoding="utf-8")),
    ):
        assert _published_sign(text, where) == measured, (
            f"{where} publishes the opposite toe_heel polarity to the "
            f"force_club_toe_heel the panel draws ({drawn:+.6f})"
        )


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
