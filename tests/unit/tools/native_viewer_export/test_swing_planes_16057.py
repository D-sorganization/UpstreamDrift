"""FSP quad, ISP discs and MacKenzie arrows for the native 3D scene (#16057)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

from src.shared.python.force_overlay.contracts import ForceTorqueFrame
from src.shared.python.force_overlay.glyphs import ForceGlyphStyle
from src.shared.python.spatial_algebra.reference_frames import compute_isp_sequence
from src.tools.native_viewer_export import cli
from src.tools.native_viewer_export.core import OverlayFeed
from src.tools.native_viewer_export.swing_plane_panels import (
    fsp_panel,
    isp_discs,
    mackenzie_arrows,
)

STYLE = ForceGlyphStyle(force_scale_m_per_n=0.001, max_length_m=5.0)
BASE = ["--bundle", "b.npz", "--out", "o", "--swing", "s"]


def _arc(tilt_deg: float = 35.0) -> np.ndarray:
    """A quarter arc of radius 0.5 m in a plane tilted about the world Y axis."""
    ang = np.linspace(0.4, 2.6, 24)
    local = np.column_stack([0.5 * np.cos(ang), 0.5 * np.sin(ang), 0.0 * ang])
    tilt = np.radians(tilt_deg)
    rot = np.array(
        [[np.cos(tilt), 0, np.sin(tilt)], [0, 1, 0], [-np.sin(tilt), 0, np.cos(tilt)]]
    )
    return local @ rot.T + np.array([0.0, 0.0, 1.0])


def test_fsp_panel_sits_on_the_fitted_plane() -> None:
    pts = _arc()
    panel = fsp_panel(pts)
    assert panel.label == "plane:kwon_fsp"
    centre, axes = np.asarray(panel.centre), np.asarray(panel.axes)
    assert centre == pytest.approx(pts.mean(axis=0), abs=1e-9)
    normal = axes[:, 2]
    assert abs(float(normal @ (pts[0] - centre))) < 1e-9
    assert panel.half_extent_m[0] == pytest.approx(
        float(np.max(np.linalg.norm(pts - centre, axis=1))), rel=1e-6
    )


@pytest.mark.parametrize(("dev", "green"), [(0.0, 0.8), (0.05, 0.5), (-0.05, 0.4)])
def test_fsp_panel_colours_by_mean_deviation(dev: float, green: float) -> None:
    panel = fsp_panel(_arc(), mean_deviation_m=dev)
    assert panel.rgba[1] == pytest.approx(green, abs=1e-3)


def test_isp_discs_are_flat_and_follow_the_valid_states() -> None:
    hub = np.array([[0.0, 0.0, 1.0]] * 6)
    head = np.array([[0.0, 0.3, 1.1]] * 6)
    hub_v = np.array([[1.0, 0.0, 0.0]] * 6)
    head_v = np.array([[1.0, 0.2, 0.1]] * 6)
    head_v[2] = [1.0, 0.0, 0.0]  # collinear relative velocity: degenerate
    states = compute_isp_sequence(hub, head, hub_v, head_v)
    series = isp_discs(states, trail=3, stride=1)
    assert not series[2]
    newest = series[3]
    assert len(newest) == 3  # self, k-1 and k+1 valid (index 2 skipped, older taken)
    disc = newest[0]
    assert disc.centre == pytest.approx(tuple(hub[3]))
    assert disc.radii[0] == pytest.approx(disc.radii[1])
    assert disc.radii[2] < 0.01
    assert disc.rgba[3] > newest[1].rgba[3]  # the trail fades away from the current


def test_mackenzie_arrows_decompose_without_residual() -> None:
    s, t, n = (0.6, 0.8, 0.0), (-0.8, 0.6, 0.0), (0.0, 0.0, 1.0)
    net = (10.0, -20.0, 5.0)
    arrows = mackenzie_arrows((0.0, 0.0, 1.0), s, t, n, net, STYLE)
    by = {a.label: a for a in arrows}
    assert set(by) == {
        "plane:mackenzie_net",
        "plane:mackenzie_shaft",
        "plane:mackenzie_tangent",
        "plane:mackenzie_normal",
    }
    vecs = np.array(
        [
            np.subtract(by[k].tip_m, by[k].tail_m)
            for k in (
                "plane:mackenzie_shaft",
                "plane:mackenzie_tangent",
                "plane:mackenzie_normal",
            )
        ]
    )
    assert vecs.sum(axis=0) == pytest.approx(
        np.subtract(by["plane:mackenzie_net"].tip_m, (0.0, 0.0, 1.0)), abs=1e-12
    )
    assert by["plane:mackenzie_net"].magnitude == pytest.approx(
        float(np.linalg.norm(net))
    )


def test_a_zero_component_draws_no_arrow() -> None:
    arrows = mackenzie_arrows(
        (0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), (5.0, 0.0, 0.0), STYLE
    )
    assert not any(a.label.endswith("tangent") for a in arrows)


def test_the_flags_default_off_and_parse() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(BASE)
    assert args.swing_plane_panels is False and args.hand_min_cancellation is False
    on = parser.parse_args([*BASE, "--swing-plane-panels", "--hand-min-cancellation"])
    assert on.swing_plane_panels and on.hand_min_cancellation
    assert not on.swing_planes and not on.swing_plane_3d
    existing = parser.parse_args([*BASE, "--swing-planes", "--swing-plane-3d"])
    assert existing.swing_planes and existing.swing_plane_3d
    assert not existing.swing_plane_panels


def _frame(_index: int):
    return ForceTorqueFrame(0.0, "mujoco", ())


def test_plane_glyphs_join_the_set_and_follow_source_index() -> None:
    panel = fsp_panel(_arc())
    feed = OverlayFeed(_frame, STYLE, plane_glyphs=lambda i: (panel, panel)[: 1 + i])
    assert len(feed.glyphs_at(0).panels) == 1
    assert len(feed.glyphs_at(1).panels) == 2
    follow = feed.following(None, lambda k: 2 * k)
    assert len(follow.glyphs_at(1).panels) == 2
    assert len(feed.held_after(0).glyphs_at(5).panels) == 1


BUNDLE = (
    Path(__file__).resolve().parents[4]
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)


def test_fk_point_velocity_matches_the_recorded_path() -> None:
    """The exact point-Jacobian velocity equals the recorded trajectory's rate (#16057)."""
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.overlay_source import (
        MujocoOverlaySource,
    )

    with np.load(BUNDLE) as d:
        manifest = json.loads(d["manifest"].item())
        spec_bytes = d["spec"].tobytes()
        q, v = d["reference_q"], d["reference_v"]
    names = tuple(manifest["coordinate_order"])
    dt = float(manifest["dt_s"])
    source = MujocoOverlaySource(spec_bytes)
    k = 1200  # early downswing (top 1103, impact 1325 in this bundle)

    def at(i: int) -> tuple[tuple, tuple]:
        coords = dict(zip(names, map(float, q[i]), strict=True))
        rates = dict.fromkeys(names, 0.0)
        return source.grip_site_state(coords, rates)

    _pos, vel = source.grip_site_state(
        dict(zip(names, map(float, q[k]), strict=True)),
        dict(zip(names, map(float, v[k]), strict=True)),
    )
    fd = np.subtract(at(k + 5)[0], at(k - 5)[0]) / (10 * dt)
    assert np.linalg.norm(fd) > 0.2  # the hands are genuinely moving here
    assert np.linalg.norm(np.subtract(vel, fd)) < 0.15
    coords = dict(zip(names, map(float, q[k]), strict=True))
    head = source.frame_poses(coords)["Clubhead"][:3, 3]
    hv = source.site_point_velocity_m_s(
        "Clubhead", head, coords, dict(zip(names, map(float, v[k]), strict=True))
    )
    assert len(hv) == 3 and all(np.isfinite(hv))
