"""Lane B glyph geometry (#18491-#18493, colours of #18489). Synthetic data only."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from src.shared.python.momentum.geometry import glyphs, linear, mesh, style

pytestmark = pytest.mark.unit


def _angular(h=(0.0, 0.0, 10.0), trend=0, held=False):
    axis = tuple(np.asarray(h) / (np.linalg.norm(h) or 1.0))
    return NS(vector=h, axis=axis, trend=trend, axis_held=held)


def _group(h=(0.0, 0.0, 10.0), linear_=(3.0, 0.0, 0.0), rate=0.0, **kw):
    return NS(
        com=(0.0, 0.0, 1.0),
        linear=linear_,
        linear_magnitude_rate=rate,
        angular={m: _angular(h) for m in ("group_com", "system_com")},
        estimated=kw.get("estimated", False),
    )


def _frame():
    names = ("legs", "hips", "torso", "arms", "club")
    return NS(groups={n: _group() for n in names}, whole=_group(), interfaces={})


def test_ring_mesh_lies_on_requested_radius_and_plane() -> None:
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    ring = mesh.ring_mesh((1, 2, 3), axis, 0.5, (1, 0, 0), 0.0, tube=0.05)
    rel = ring.vertices - [1, 2, 3]
    axial = rel @ axis
    radial = np.linalg.norm(rel - np.outer(axial, axis), axis=1)
    assert np.abs(axial).max() == pytest.approx(0.05, abs=1e-9)
    assert radial.min() == pytest.approx(0.45) and radial.max() == pytest.approx(0.55)
    assert ring.faces.max() < len(ring.vertices)


def test_gear_has_teeth_and_phase_turns_about_axis() -> None:
    a = mesh.ring_mesh((0, 0, 0), (0, 0, 1), 1.0, (1, 1, 1), 0.0, teeth=12)
    b = mesh.ring_mesh((0, 0, 0), (0, 0, 1), 1.0, (1, 1, 1), 0.1, teeth=12)
    radii = np.round(np.linalg.norm(a.vertices[:, :2], axis=1), 3)
    assert {1.0, 1.15} <= set(radii)
    assert not np.allclose(a.vertices, b.vertices)


@pytest.mark.parametrize(
    ("axis", "radius"), [((0, 0, 0), 1.0), ((0, 0, 1), 0.0), ((0, 0, 1), -1.0)]
)
def test_ring_mesh_rejects_bad_input(axis, radius) -> None:
    with pytest.raises(ValueError):
        mesh.ring_mesh((0, 0, 0), axis, radius, (1, 1, 1), 0.0)


def test_torus_size_is_strictly_proportional() -> None:
    assert style.ring_radius(10.0, 10.0) == pytest.approx(0.5)
    assert style.ring_radius(5.0, 10.0) == pytest.approx(0.25)
    assert style.tube_radius(0.01) == pytest.approx(0.012)
    with pytest.raises(ValueError):
        style.ring_radius(1.0, 0.0)


def test_group_colors_are_distinct_and_custom_groups_get_one() -> None:
    names = ("legs", "hips", "torso", "arms", "club", "below", "above")
    assert len({style.group_color(n) for n in names[:5]}) == 5
    assert style.group_color("below") != style.group_color("above")
    assert style.group_color("my group") == style.group_color("my group")
    assert style.group_color("torso", "sketch") != style.group_color("torso")


def test_torus_glyph_encodes_trend_by_sweep_and_color() -> None:
    def arrows(trend):
        parts = glyphs.torus_glyph(_angular(trend=trend), 10.0, (0, 0, 0), "legs", 0.0)
        return [p for p in parts if p.role == "arrow"]

    gain, lose = arrows(1), arrows(-1)
    assert gain[0].color == style.TREND_COLORS[1]
    assert lose[0].color == style.TREND_COLORS[-1]
    assert (
        np.ptp(gain[0].vertices, axis=0).max() > np.ptp(lose[0].vertices, axis=0).max()
    )


def test_torus_glyph_flags_fade_estimated_and_undeterminable() -> None:
    parts = glyphs.torus_glyph(
        _angular((0, 0, 0.1), held=True),
        10.0,
        (0, 0, 0),
        "legs",
        0.0,
        look=glyphs.RingLook(estimated=True, determinable=False),
    )
    roles = {p.role for p in parts}
    assert {"ring", "dashed", "hatch"} <= roles
    assert all(p.opacity < 0.5 for p in parts if p.role in ("ring", "axis"))
    assert glyphs.torus_glyph(_angular((0, 0, 0)), 10.0, (0, 0, 0), "legs", 0.0) == []


@pytest.mark.parametrize("kind", ["tornado", "gears"])
def test_stack_orders_groups_and_adds_neutral_whole_ring(kind) -> None:
    layout = glyphs.StackLayout(kind=kind)
    parts = glyphs.stack_glyphs(_frame(), 10.0, (1.0, 0.0, 0.0), layout=layout)
    rings = [p for p in parts if p.role == "ring"]
    heights = [r.vertices[:, 2].mean() for r in rings]
    assert len(rings) == 6 and heights == sorted(heights)
    whole = style.shade(style.group_color("whole"), 1.0)
    assert rings[-1].color == whole
    assert any(p.role == "ribbon" for p in parts)
    with pytest.raises(ValueError):
        glyphs.StackLayout(kind="cube")


def test_linear_arrow_length_direction_and_shade() -> None:
    parts = linear.linear_arrow(_group(rate=5.0), "arms", p_ref=6.0, rate_ref=5.0)
    head = parts[-1]
    assert head.vertices[:, 0].max() == pytest.approx(0.5 * linear.MAX_ARROW)
    assert head.color == pytest.approx(style.TREND_COLORS[1])
    assert linear.linear_arrow(_group(linear_=(0, 0, 0)), "arms", 6.0, 5.0) == []


def test_linear_refs_are_swing_wide_maxima() -> None:
    frames = [_frame(), _frame()]
    frames[1].groups["club"] = _group(linear_=(0.0, 8.0, 0.0), rate=-9.0)
    assert linear.linear_refs(NS(frames=frames)) == (8.0, 9.0)


def test_interface_arrows_keep_combined_loads_combined() -> None:
    frame = _frame()
    frame.interfaces = {
        "hands": NS(
            point=(0, 0, 1),
            force=(100.0, 0, 0),
            moment=(0, 0, 20.0),
            determinable=False,
            estimated=True,
        )
    }
    parts = linear.interface_arrows(frame, force_ref=100.0, moment_ref=20.0)
    assert {"force", "moment", "hatch"} <= {p.role for p in parts}


def test_renders_the_frozen_contract_fixture() -> None:
    contract = pytest.importorskip("src.shared.python.momentum.core")
    payload = contract.synthetic_fixture(count=5)
    frame = payload.frames[2]
    h_ref = payload.h_ref["system_com"]
    assert glyphs.stack_glyphs(frame, h_ref, (0, 0, 0))
    assert linear.linear_refs(payload) == (0.0, 0.0)
    assert linear.interface_arrows(frame, 1.0, h_ref)
