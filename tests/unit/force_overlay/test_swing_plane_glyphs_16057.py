"""Renderer-neutral swing-plane glyphs: FSP quad, ISP disc and ISP ribbon (#16057).

These are the primitives the 3D MuJoCo export draws; the owner rejected
standalone plots, so the geometry must reach the render scene itself.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.force_overlay.glyphs import GlyphSet, LegendSpec
from src.shared.python.force_overlay.swing_plane_glyphs import (
    SwingPlaneLook,
    plane_corners,
    plane_disc,
    plane_quad_segments,
    plane_ribbon,
    swing_plane_glyphs,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

# A plane tilted 30 deg about the world X axis: origin, normal, in-plane axes.
_TILT = math.radians(30.0)
ORIGIN = (0.1, -0.2, 0.5)
NORMAL = (0.0, -math.sin(_TILT), math.cos(_TILT))
IN_X = (1.0, 0.0, 0.0)
IN_Y = (0.0, math.cos(_TILT), math.sin(_TILT))
RGBA = (1.0, 0.53, 0.27, 0.9)


class _Plane:
    """The four attributes a swing-plane record must carry."""

    def __init__(self, origin, normal, in_plane_x, in_plane_y) -> None:
        self.origin_m = tuple(origin)
        self.normal = tuple(normal)
        self.in_plane_x = tuple(in_plane_x)
        self.in_plane_y = tuple(in_plane_y)


PLANE = _Plane(ORIGIN, NORMAL, IN_X, IN_Y)


def _dot(a, b) -> float:
    return float(np.dot(np.asarray(a, float), np.asarray(b, float)))


def _sub(a, b) -> np.ndarray:
    return np.asarray(a, float) - np.asarray(b, float)


def test_the_quad_is_a_closed_ring_of_four_edges() -> None:
    edges = plane_quad_segments(PLANE, RGBA, SwingPlaneLook())
    assert len(edges) == 4
    for edge, following in zip(edges, [*edges[1:], edges[0]], strict=True):
        assert np.allclose(edge.end, following.start, atol=1e-12)


def test_every_quad_corner_lies_in_the_plane_at_the_requested_half_size() -> None:
    look = SwingPlaneLook(quad_half_size_m=0.4)
    corners = [
        np.asarray(e.start, float) for e in plane_quad_segments(PLANE, RGBA, look)
    ]
    origin = np.asarray(ORIGIN, float)
    for corner in corners:
        assert abs(_dot(corner - origin, NORMAL)) == pytest.approx(0.0, abs=1e-12)
        assert np.linalg.norm(_sub(corner, origin)) == pytest.approx(
            0.4 * math.sqrt(2.0), rel=1e-12
        )
    assert len({tuple(np.round(c, 9)) for c in corners}) == 4


def test_the_disc_is_flattened_along_the_plane_normal() -> None:
    look = SwingPlaneLook(disc_radius_m=0.12, disc_thickness_m=0.003)
    disc = plane_disc(PLANE, RGBA, look)
    assert disc.centre == pytest.approx(ORIGIN, abs=1e-12)
    assert disc.radii == pytest.approx((0.12, 0.12, 0.003), rel=1e-12)
    axes = np.asarray(disc.axes, float)
    for column, expected in zip(axes.T, (IN_X, IN_Y, NORMAL), strict=True):
        assert column == pytest.approx(expected, abs=1e-12)
    assert np.linalg.det(axes) == pytest.approx(1.0, abs=1e-9)


def test_the_ribbon_runs_one_rail_per_quad_corner() -> None:
    planes = [
        PLANE,
        _Plane((0.2, -0.2, 0.5), NORMAL, IN_X, IN_Y),
        _Plane((0.3, -0.2, 0.5), NORMAL, IN_X, IN_Y),
    ]
    look = SwingPlaneLook()
    rails = plane_ribbon(planes, RGBA, look)
    assert len(rails) == 4 * (len(planes) - 1)
    corners = [plane_corners(plane, look.quad_half_size_m) for plane in planes]
    for rail, (start, end) in enumerate(zip(corners, corners[1:], strict=False)):
        for corner in range(4):
            link = rails[rail * 4 + corner]
            assert link.start == pytest.approx(start[corner], abs=1e-12)
            assert link.end == pytest.approx(end[corner], abs=1e-12)


def test_a_single_isp_plane_draws_no_rail() -> None:
    assert plane_ribbon([PLANE], RGBA, SwingPlaneLook()) == ()


def test_the_ribbon_stride_thins_a_dense_rollout() -> None:
    planes = [_Plane((0.1 * k, -0.2, 0.5), NORMAL, IN_X, IN_Y) for k in range(1, 7)]
    assert len(plane_ribbon(planes, RGBA, SwingPlaneLook(ribbon_stride=3))) == 4 * 1


def test_a_left_handed_plane_frame_is_not_silently_mirrored() -> None:
    mirrored = _Plane(ORIGIN, NORMAL, IN_Y, IN_X)
    with pytest.raises(ValueError):
        plane_disc(mirrored, RGBA, SwingPlaneLook())


def test_swing_plane_glyphs_join_the_fsp_quad_the_discs_and_the_ribbon() -> None:
    planes = [PLANE, _Plane((0.2, -0.1, 0.4), NORMAL, IN_X, IN_Y)]
    wires, discs = swing_plane_glyphs(PLANE, planes, SwingPlaneLook())
    assert len(discs) == len(planes)
    assert len(wires) == 4 + 4 * (len(planes) - 1)


def test_view_scaling_keeps_and_scales_the_quad() -> None:
    """A host that rescales a glyph set must not silently lose the plane."""
    from src.shared.python.force_overlay.glyphs import scale_for_view

    look = SwingPlaneLook(quad_half_size_m=0.5, line_width_m=0.002)
    set_ = GlyphSet(
        0.0, (), (), LegendSpec(), wires=plane_quad_segments(PLANE, RGBA, look)
    )
    scaled = scale_for_view(set_, 2.0)
    assert len(scaled.wires) == 4
    assert scaled.wires[0].width_m == pytest.approx(0.004)
    corner = np.asarray(scaled.wires[0].start, float)
    assert np.linalg.norm(corner - 2.0 * np.asarray(ORIGIN)) == pytest.approx(
        2.0 * 0.5 * math.sqrt(2.0), rel=1e-9
    )


def test_wires_survive_the_glyph_set_round_trip_and_stay_out_when_empty() -> None:
    look = SwingPlaneLook()
    empty = GlyphSet(0.0, (), (), LegendSpec())
    assert "wires" not in empty.to_dict()
    assert GlyphSet.from_dict(empty.to_dict()).wires == ()
    filled = GlyphSet(
        0.0, (), (), LegendSpec(), wires=plane_quad_segments(PLANE, RGBA, look)
    )
    back = GlyphSet.from_dict(filled.to_dict())
    assert len(back.wires) == 4
    assert back.wires[0].start == pytest.approx(filled.wires[0].start, abs=1e-12)
