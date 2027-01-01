"""#15776 WP-4: CoG marker and gravity arrow glyphs with display modes and club toggle."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest

from src.shared.python.force_overlay.cog_glyphs import (
    CogDisplayMode,
    CogGlyphSet,
    CogGlyphSettings,
    CogMarkerGlyph,
    CogMassInclusion,
    build_cog_glyphs,
)
from src.shared.python.force_overlay.contracts import WrenchKind
from src.shared.python.force_overlay.glyphs import ForceGlyphStyle

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).resolve().parents[3] / "schemas" / "cog-glyph-examples.json"
GOLFER = {"golfer_com_m": (0.1, 0.0, 1.0), "golfer_mass_kg": 80.0}
CLUB = {"club_com_m": (0.6, 0.0, 0.4), "club_mass_kg": 0.32}


def _settings(**changes: object) -> CogGlyphSettings:
    return dataclasses.replace(CogGlyphSettings(), **changes)


def _build(mode: CogDisplayMode, inclusion: CogMassInclusion) -> CogGlyphSet:
    return build_cog_glyphs(
        **GOLFER, **CLUB, settings=_settings(mode=mode, inclusion=inclusion)
    )


def test_default_is_symbol_golfer_only() -> None:
    glyphs = build_cog_glyphs(**GOLFER)
    assert glyphs.mode is CogDisplayMode.SYMBOL
    assert glyphs.inclusion is CogMassInclusion.GOLFER_ONLY
    assert glyphs.marker is not None and glyphs.gravity_arrow is None
    assert glyphs.cog_m == GOLFER["golfer_com_m"]
    assert glyphs.mass_total_kg == 80.0 and glyphs.club_mass_kg is None


@pytest.mark.parametrize(
    ("mode", "has_marker", "has_arrow"),
    [
        (CogDisplayMode.OFF, False, False),
        (CogDisplayMode.SYMBOL, True, False),
        (CogDisplayMode.ARROW, False, True),
        (CogDisplayMode.BOTH, True, True),
    ],
)
def test_display_modes_select_glyphs(
    mode: CogDisplayMode, has_marker: bool, has_arrow: bool
) -> None:
    glyphs = _build(mode, CogMassInclusion.GOLFER_ONLY)
    assert (glyphs.marker is not None) is has_marker
    assert (glyphs.gravity_arrow is not None) is has_arrow


def test_club_inclusion_moves_cog_mass_and_arrow_together() -> None:
    alone = _build(CogDisplayMode.BOTH, CogMassInclusion.GOLFER_ONLY)
    both = _build(CogDisplayMode.BOTH, CogMassInclusion.GOLFER_PLUS_CLUB)
    total = 80.0 + 0.32
    expected_x = (80.0 * 0.1 + 0.32 * 0.6) / total
    assert both.mass_total_kg == pytest.approx(total)
    assert both.club_mass_kg == pytest.approx(0.32)
    assert both.cog_m[0] == pytest.approx(expected_x)
    assert both.marker is not None and both.marker.center_m == both.cog_m
    assert both.gravity_arrow is not None and alone.gravity_arrow is not None
    assert both.gravity_arrow.tail_m == both.cog_m
    g = CogGlyphSettings().gravity_m_s2
    assert both.gravity_arrow.magnitude == pytest.approx(total * g)
    assert alone.gravity_arrow.magnitude == pytest.approx(80.0 * g)


def test_gravity_arrow_shares_the_grf_force_scale_and_points_down() -> None:
    style = ForceGlyphStyle(force_scale_m_per_n=1.0 / 2000.0, max_length_m=2.0)
    glyphs = build_cog_glyphs(
        **GOLFER, settings=_settings(mode=CogDisplayMode.ARROW), style=style
    )
    arrow = glyphs.gravity_arrow
    assert arrow is not None and arrow.kind is WrenchKind.GRAVITY
    length = math.dist(arrow.tail_m, arrow.tip_m)
    assert length == pytest.approx(arrow.magnitude * style.force_scale_m_per_n)
    assert arrow.tip_m[2] < arrow.tail_m[2]
    assert glyphs.force_scale_m_per_n == style.force_scale_m_per_n


def test_marker_is_classic_alternating_quadrants_visible_through_mesh() -> None:
    marker = build_cog_glyphs(**GOLFER).marker
    assert marker is not None
    assert len(marker.quadrant_rgba) == 4
    assert marker.quadrant_rgba[0] == marker.quadrant_rgba[2]
    assert marker.quadrant_rgba[1] == marker.quadrant_rgba[3]
    assert marker.quadrant_rgba[0] != marker.quadrant_rgba[1]
    assert marker.camera_facing is True and marker.depth_test is False


def test_round_trip_and_golden_fixture_cover_every_mode_and_inclusion() -> None:
    golden = json.loads(FIXTURE.read_text(encoding="utf-8"))
    built = {
        f"{m.value}|{i.value}": _build(m, i).to_dict()
        for m in CogDisplayMode
        for i in CogMassInclusion
    }
    assert built == golden
    for payload in golden.values():
        assert CogGlyphSet.from_dict(payload).to_dict() == payload


@pytest.mark.parametrize(
    "kwargs",
    [
        {**GOLFER, "golfer_mass_kg": 0.0},
        {**GOLFER, "golfer_mass_kg": math.nan},
        {**GOLFER, "golfer_mass_kg": True},
        {**GOLFER, "golfer_mass_kg": "80"},
        {**GOLFER, "golfer_com_m": (0.0, math.inf, 1.0)},
        {**GOLFER, "golfer_com_m": (0.0, 1.0)},
        {**GOLFER, "golfer_com_m": (True, 0.0, 1.0)},
        {**GOLFER, "club_mass_kg": -0.3, "club_com_m": CLUB["club_com_m"]},
    ],
)
def test_invalid_inputs_raise(kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        build_cog_glyphs(**kwargs)  # type: ignore[arg-type]


def test_club_inclusion_without_club_inputs_fails_closed() -> None:
    settings = _settings(inclusion=CogMassInclusion.GOLFER_PLUS_CLUB)
    with pytest.raises(ValueError, match="club"):
        build_cog_glyphs(**GOLFER, settings=settings)


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "symbol"},
        {"inclusion": "golfer-only"},
        {"marker_screen_radius_px": 0.0},
        {"halo_width_px": -1.0},
        {"gravity_m_s2": math.inf},
        {"gravity_m_s2": True},
        {"quadrant_rgba": ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0))},
        {"halo_rgba": (1.0, 1.0, 1.0, 2.0)},
    ],
)
def test_invalid_settings_raise(change: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        _settings(**change)


@pytest.mark.parametrize(
    ("club_com", "error"),
    [
        ((math.nan, 0.0, 0.0), ValueError),
        ((math.inf, 0.0, 0.0), ValueError),
        ((0.0, 0.0), ValueError),
        ((True, 0.0, 0.0), TypeError),
        ("abc", TypeError),
    ],
    ids=["nan", "inf", "short", "bool", "str"],
)
def test_club_com_is_validated_even_when_golfer_only(
    club_com: object, error: type[Exception]
) -> None:
    """Review 6381934505 #1: club inputs are validated whenever given."""
    with pytest.raises(error):
        build_cog_glyphs(**GOLFER, club_com_m=club_com)  # type: ignore[arg-type]


def _marker_payload(**changes: object) -> dict[str, object]:
    marker = build_cog_glyphs(**GOLFER).marker
    if marker is None:
        raise AssertionError("default settings must emit a marker")
    return {**marker.to_dict(), **changes}


def test_marker_round_trips_through_from_dict() -> None:
    payload = _marker_payload()
    assert CogMarkerGlyph.from_dict(payload).to_dict() == payload


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"halo_width_px": -5.0}, ValueError),
        ({"camera_facing": 1}, TypeError),
        ({"camera_facing": "false"}, TypeError),
        ({"depth_test": 0}, TypeError),
        ({"depth_test": None}, TypeError),
    ],
    ids=["negative-halo", "int-facing", "str-facing", "int-depth", "none-depth"],
)
def test_marker_from_dict_rejects_invalid_fields(
    change: dict[str, object], error: type[Exception]
) -> None:
    """Review 6381934505 #2: from_dict enforces what CogGlyphSettings enforces."""
    with pytest.raises(error):
        CogMarkerGlyph.from_dict(_marker_payload(**change))
