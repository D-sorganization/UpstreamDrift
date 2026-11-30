"""#16082 PR-D2: configurable side-panel charts beside the 3D render.

The compositor consumes the frame-keyed Law-of-Demeter DTO (Lane B) and adds no
physics of its own: every plotted value is read from the DTO's component names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest

from src.tools.native_viewer_export.inset_strip import StripSeries
from src.tools.native_viewer_export.side_panel_compositor import (
    CLUB_FRAME,
    DEFAULT_SERIES,
    ISP_FRAME,
    MAX_SAMPLES,
    SERIES_CATALOG,
    SidePanelCompositor,
    SidePanelConfig,
    compose_side_panel,
    describe_series,
    legend_lines,
    panel_size_for,
    render_panel,
    selectable_series,
    side_panel_series,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

N_FRAMES = 41
#: address and post-impact rows: the ISP is undefined there (Lane B contract)
INVALID_ROWS = frozenset(range(8)) | frozenset(range(37, 41))


@dataclass(frozen=True)
class _Record:
    """One frame of the frame-keyed DTO: time, ISP validity mask, components."""

    time_s: float
    isp_valid: bool
    components: Mapping[str, float | None]


class _Scene:
    """DTO shape on the other side of the seam: a container with ``.frames``."""

    def __init__(self, frames: list[_Record]) -> None:
        self.frames = tuple(frames)


def _components(i: int) -> dict[str, float | None]:
    return {
        "force_isp_in": float(i),
        "force_isp_out": -2.0 * i,
        "force_isp_about": 0.5 * i,
        "force_club_shaft": 3.0 * i,
        "force_club_toe_heel": None,
        "force_club_face": 0.25 * i,
        "torque_isp_about": float(i),
        "torque_club_shaft": 4.0 * i,
        "velocity_isp_out": 60.0 + i,
        "velocity_club_face": -1.0 - i,
        "unlisted_component": 1.0,
    }


def _records(n: int = N_FRAMES) -> list[_Record]:
    return [_Record(i * 0.01, i not in INVALID_ROWS, _components(i)) for i in range(n)]


def _config(**kw) -> SidePanelConfig:
    base: dict = {"series": ("force_isp_in", "force_isp_out", "force_club_shaft")}
    return SidePanelConfig(**{**base, **kw})


def _series(n: int = N_FRAMES, **kw) -> StripSeries:
    out = side_panel_series(_records(n), _config(**kw))
    assert isinstance(out, StripSeries)
    return out


def _curve(series: StripSeries, label: str):
    for panel in series.panels:
        for curve in panel.curves:
            if curve.label == label:
                return curve
    raise AssertionError(f"curve {label!r} not drawn")


# --- selectable catalog --------------------------------------------------------------


def test_catalog_offers_forces_torques_and_kinematics_in_both_frames() -> None:
    ids = selectable_series()
    assert len(ids) == len(set(ids)) == 18
    counts = {ISP_FRAME: 0, CLUB_FRAME: 0}
    for spec in SERIES_CATALOG.values():
        counts[spec.frame] += 1
        assert spec.quantity in ("force", "torque", "velocity")
        assert spec.unit and spec.legend and spec.color.startswith("#")
        assert spec.series_id in ids
    assert counts == {ISP_FRAME: 9, CLUB_FRAME: 9}
    assert set(DEFAULT_SERIES) <= set(ids)


def test_describe_series_is_json_safe_for_the_ui() -> None:
    import json

    rows = describe_series()
    assert len(rows) == 18
    assert set(rows[0]) == {"series_id", "quantity", "frame", "axis", "unit", "legend"}
    assert json.loads(json.dumps(rows))[0]["series_id"] in SERIES_CATALOG


# --- user configuration --------------------------------------------------------------


def test_defaults_compare_one_axis_across_both_frames() -> None:
    config = SidePanelConfig()
    assert config.series == DEFAULT_SERIES
    assert config.side == "right"
    assert 0.1 <= config.width_frac <= 0.6
    assert {SERIES_CATALOG[s].quantity for s in config.series} == {"force"}
    assert {SERIES_CATALOG[s].frame for s in config.series} == {ISP_FRAME, CLUB_FRAME}


def test_config_rejects_selections_it_cannot_draw() -> None:
    with pytest.raises(ValueError, match="unknown series 'force_isp_sideways'"):
        SidePanelConfig(series=("force_isp_sideways",))
    with pytest.raises(ValueError, match="duplicated"):
        SidePanelConfig(series=("force_isp_in", "force_isp_in"))
    with pytest.raises(ValueError, match="at least one"):
        SidePanelConfig(series=())
    with pytest.raises(ValueError, match="series must be a sequence"):
        SidePanelConfig(series="force_isp_in")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="side"):
        SidePanelConfig(series=("force_isp_in",), side="top")
    with pytest.raises(ValueError, match="width_frac"):
        SidePanelConfig(series=("force_isp_in",), width_frac=1.5)
    with pytest.raises(ValueError, match="title"):
        SidePanelConfig(series=("force_isp_in",), title="")


def test_config_round_trips_a_plain_mapping() -> None:
    raw = {
        "series": ["torque_isp_about", "torque_club_shaft"],
        "side": "left",
        "width_frac": 0.5,
        "title": "Hand loads",
    }
    config = SidePanelConfig.from_mapping(raw)
    assert config.series == ("torque_isp_about", "torque_club_shaft")
    assert config.side == "left" and config.title == "Hand loads"
    assert config.to_mapping() == raw
    with pytest.raises(ValueError, match="unknown key"):
        SidePanelConfig.from_mapping({"series": ["force_isp_in"], "nope": 1})
    with pytest.raises(TypeError, match="mapping"):
        SidePanelConfig.from_mapping(["series"])  # type: ignore[arg-type]


# --- DTO consumption -----------------------------------------------------------------


def test_values_pass_through_unrescaled_on_a_strictly_increasing_axis() -> None:
    series = _series()
    np.testing.assert_allclose(series.times_s, np.arange(N_FRAMES) * 0.01)
    assert (np.diff(series.times_s) > 0).all()
    curve = _curve(series, "F in (M-N)")
    live = ~np.isnan(curve.values)
    np.testing.assert_allclose(curve.values[live], np.arange(N_FRAMES)[live], rtol=0)


def test_isp_invalid_rows_are_nan_gaps_and_the_club_frame_is_unaffected() -> None:
    series = _series()
    isp = _curve(series, "F in (M-N)").values
    club = _curve(series, "F shaft (club)").values
    mask = np.array([i in INVALID_ROWS for i in range(N_FRAMES)])
    assert np.isnan(isp[mask]).all() and np.isfinite(isp[~mask]).all()
    assert np.isfinite(club).all()  # the club basis is defined at address too
    # row 0 of F in is a true 0.0 that the mask turns into a gap, never a zero
    assert np.isnan(isp[0]) and not (isp == 0.0).any()


def test_a_component_the_dto_never_reports_is_a_gap_not_a_zero_line() -> None:
    out = side_panel_series(_records(), _config(series=("force_club_toe_heel",)))
    assert isinstance(out, str) and "force_club_toe_heel" in out
    mixed = side_panel_series(
        _records(), _config(series=("force_club_toe_heel", "force_isp_in"))
    )
    assert isinstance(mixed, StripSeries)
    assert [c.label for p in mixed.panels for c in p.curves] == ["F in (M-N)"]


def test_panels_group_selected_series_by_unit_in_selection_order() -> None:
    series = _series(
        series=(
            "velocity_club_face",
            "force_isp_in",
            "torque_isp_about",
            "force_club_face",
        )
    )
    assert [p.ylabel for p in series.panels] == [
        "Speed (m/s)",
        "Force (N)",
        "Torque (N m)",
    ]
    assert [c.label for c in series.panels[1].curves] == [
        "F in (M-N)",
        "F face (club)",
    ]
    assert series.panels[0].curves[0].color != series.panels[1].curves[0].color


def test_the_same_axis_keeps_its_colour_across_panels() -> None:
    series = _series(series=("force_isp_in", "torque_isp_about"))
    about = _curve(series, "M about (M-N)")
    force = _curve(series, "F in (M-N)")
    assert SERIES_CATALOG["torque_isp_about"].color != force.color
    assert about.color == SERIES_CATALOG["torque_isp_about"].color


def test_unavailable_inputs_report_a_reason_instead_of_raising() -> None:
    assert "no frame-keyed" in str(side_panel_series(None, _config()))
    assert "no frame-keyed" in str(side_panel_series([], _config()))
    assert "at least two" in str(side_panel_series(_records(1), _config()))
    empty = [_Record(i * 0.01, False, {}) for i in range(3)]
    assert "no DTO component" in str(side_panel_series(empty, _config()))


def test_the_seam_accepts_a_sequence_a_container_or_a_frame_mapping() -> None:
    as_list = side_panel_series(_records(), _config())
    as_scene = side_panel_series(_Scene(_records()), _config())
    keyed = {r.time_s: r for r in _records()}
    as_map = side_panel_series(keyed, _config())
    for out in (as_scene, as_map):
        assert isinstance(out, StripSeries)
        np.testing.assert_allclose(out.times_s, as_list.times_s)
        assert [c.label for p in out.panels for c in p.curves] == [
            c.label for p in as_list.panels for c in p.curves
        ]
    with pytest.raises(TypeError, match="frame-keyed"):
        side_panel_series(42, _config())


def test_source_frames_are_thinned_to_the_render_cap() -> None:
    series = _series(n=5000)
    assert series.times_s.size <= MAX_SAMPLES
    assert series.times_s[0] == 0.0
    assert series.times_s[-1] == pytest.approx(4999 * 0.01)


# --- rendering ----------------------------------------------------------------------


def test_render_panel_stacks_panels_and_maps_time_to_columns() -> None:
    series = _series(series=("force_isp_in", "torque_club_shaft", "velocity_club_face"))
    panel = render_panel(series, 240, 360)
    assert panel.rgba.shape == (360, 240, 4) and panel.rgba.dtype == np.uint8
    assert (panel.rgba[..., 3] == 255).all()  # drawn beside, not blended over
    assert len(panel.maps) == 3
    tops = [m.y0 for m in panel.maps]
    assert tops == sorted(tops)
    for m in panel.maps:
        assert 0 <= m.x0 < m.x1 <= 240 and m.y0 < m.y1 <= 360
        assert m.t0 == pytest.approx(panel.maps[0].t0)  # one shared playhead
    assert (panel.rgba[..., :3] != panel.rgba[0, 0, :3]).any()


def test_render_panel_rejects_bad_series_and_sizes() -> None:
    series = _series()
    with pytest.raises(TypeError, match="StripSeries"):
        render_panel("series", 240, 360)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="width_px"):
        render_panel(series, 20, 360)
    with pytest.raises(ValueError, match="height_px"):
        render_panel(series, 240, 20)


def test_legend_lines_name_quantity_axis_frame_and_unit() -> None:
    series = _series(series=("force_isp_in", "force_club_face", "torque_isp_about"))
    lines = legend_lines(series)
    assert len(lines) == 4  # one per drawn vector plus the gap note
    assert "F in (M-N)" in lines[0] and "Force (N)" in lines[0]
    assert series.panels[0].curves[0].color in lines[0]
    assert "M about (M-N)" in lines[2] and "Torque (N m)" in lines[2]
    assert lines[3].startswith("gaps:")
    assert "24" in lines[3]  # 12 masked rows on each of the two M-N curves


# --- compositing beside the video ----------------------------------------------------


def test_compose_widens_the_canvas_and_leaves_the_video_untouched() -> None:
    frame = np.full((360, 640, 3), 40, np.uint8)
    panel = render_panel(_series(), 240, 360)
    out = compose_side_panel(frame, panel, 0.5)
    assert out.shape == (360, 640 + 1 + 240, 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(out[:, :640], frame)  # the 3D render is verbatim
    assert (frame == 40).all()  # the caller's array is never modified
    assert (out[:, 641:] != 40).any()


def test_compose_can_place_the_panel_on_the_left() -> None:
    frame = np.full((360, 640, 3), 40, np.uint8)
    panel = render_panel(_series(), 240, 360)
    out = compose_side_panel(frame, panel, 0.5, side="left")
    np.testing.assert_array_equal(out[:, 241:], frame)
    assert (out[:, :240] != 40).any()


def test_the_playhead_moves_with_the_frame_time() -> None:
    frame = np.full((360, 640, 3), 40, np.uint8)
    panel = render_panel(_series(), 240, 360)
    early = compose_side_panel(frame, panel, 0.1)[:, 641:]
    late = compose_side_panel(frame, panel, 0.4)[:, 641:]
    assert (early != late).any()
    clamped = compose_side_panel(frame, panel, 9.0)[:, 641:]
    assert (clamped == late).all()  # beyond the swing the cursor stays at the edge


def test_compose_rejects_input_it_cannot_place() -> None:
    frame = np.full((360, 640, 3), 40, np.uint8)
    panel = render_panel(_series(), 240, 360)
    with pytest.raises(ValueError, match="uint8"):
        compose_side_panel(frame.astype(np.float32), panel, 0.1)
    with pytest.raises(ValueError, match="finite"):
        compose_side_panel(frame, panel, float("nan"))
    with pytest.raises(TypeError, match="RenderedPanel"):
        compose_side_panel(frame, "panel", 0.1)  # type: ignore[arg-type]


def test_panel_size_follows_the_configured_fraction_of_the_video() -> None:
    config = _config(width_frac=0.5)
    width, height = panel_size_for((360, 640), config)
    assert (width, height) == (320, 360)
    assert panel_size_for((120, 160, 3), config) == (160, 120)  # floors apply


# --- per-clip driver ----------------------------------------------------------------


def test_compositor_builds_series_once_and_renders_once_per_size() -> None:
    calls: list[int] = []
    real = side_panel_series

    def counting(dto, config, **kw):
        calls.append(1)
        return real(dto, config, **kw)

    import src.tools.native_viewer_export.side_panel_compositor as mod

    monkey_series = staticmethod(counting)
    mod.side_panel_series = monkey_series  # type: ignore[assignment]
    try:
        comp = SidePanelCompositor(_records(), _config(), impact_time_s=0.3)
        frame = np.full((360, 640, 3), 40, np.uint8)
        first = comp.compose(frame, 0.1)
        again = comp.compose(frame, 0.2)
        assert comp.reason is None and len(calls) == 1
        assert first.shape == again.shape and not np.array_equal(first, again)
        panel = comp._rendered[(360, 640)]
        comp.compose(frame, 0.3)
        assert comp._rendered[(360, 640)] is panel  # rasterised once per size
        other = comp.compose(np.full((200, 320, 3), 40, np.uint8), 0.2)
        assert set(comp._rendered) == {(360, 640), (200, 320)}
        assert other.shape == (200, 320 + 1 + comp._rendered[(200, 320)].width, 3)
    finally:
        mod.side_panel_series = real  # type: ignore[assignment]


def test_compositor_records_selection_and_reports_unavailability() -> None:
    comp = SidePanelCompositor(_records(), _config(), impact_time_s=0.3)
    record = comp.record()
    assert record["kind"] == "side_panel"
    assert record["selected"] == list(_config().series)
    assert record["samples"] == N_FRAMES and record["side"] == "right"
    finite = record["panels"][0]["curves"]["F in (M-N)"]
    assert finite == N_FRAMES - len(INVALID_ROWS)
    assert isinstance(comp.legend, tuple) and comp.legend

    dead = SidePanelCompositor([], _config())
    assert dead.reason and dead.compose(np.zeros((4, 4, 3), np.uint8), 0.0).shape
    assert isinstance(dead.record(), str)
