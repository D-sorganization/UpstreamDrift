"""Unit tests for Slice 4 parkland tree-lined fairway scene and showcase presets (#15665)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.playback.camera_perspective import (
    projection_from_viewer_perspective,
)
from src.shared.python.playback.parkland_fairway_scene import (
    HudShowcaseLayout,
    ParklandFairwayConfig,
    ShowcaseCameraPreset,
    TreeCorridorSpec,
    TreePlacement,
    build_parkland_fairway_scene,
    default_showcase_presets,
    fit_camera_to_flight_arc,
)

pytestmark = pytest.mark.unit


def test_build_parkland_fairway_scene_geometry_and_determinism() -> None:
    """Default scene builds deterministic geometry, corridors, markers, and SHA-256."""
    scene_a, scene_b = build_parkland_fairway_scene(), build_parkland_fairway_scene()
    assert scene_a.scene_sha256 == scene_b.scene_sha256
    assert len(scene_a.scene_sha256) == 64

    cfg = scene_a.config
    assert 0.0 < cfg.fairway_width_m < cfg.rough_width_m
    assert scene_a.tee_position_m == (0.0, 0.0, 0.0)
    assert scene_a.pin_position_m == (cfg.fairway_length_m, 0.0, 0.0)

    clearance = cfg.fairway_width_m / 2.0 + cfg.tree_clearance_margin_m
    assert scene_a.left_corridor.inner_lateral_m >= clearance
    assert scene_a.right_corridor.inner_lateral_m >= clearance

    left_y = [t.y_m for t in scene_a.trees if t.side == "left"]
    right_y = [t.y_m for t in scene_a.trees if t.side == "right"]
    assert left_y and right_y
    assert min(left_y) >= clearance and max(right_y) <= -clearance
    markers = tuple(m.distance_label_value for m in scene_a.yardage_markers)
    assert markers == (100.0, 150.0, 200.0, 250.0)


def test_yardage_markers_support_yards_conversion() -> None:
    """Yardage markers convert yards to metres along +X downrange."""
    cfg = ParklandFairwayConfig(fairway_length_m=360.0, distance_unit="yd")
    scene = build_parkland_fairway_scene(cfg)
    vals = [m.distance_label_value for m in scene.yardage_markers]
    assert vals == [100.0, 150.0, 200.0, 250.0]
    assert scene.yardage_markers[0].x_m == pytest.approx(91.44, rel=1e-6)
    assert scene.scene_sha256 != build_parkland_fairway_scene().scene_sha256


def test_showcase_presets_and_hud_layout() -> None:
    """Showcase camera presets and HUD layout expose the three required views."""
    presets = default_showcase_presets()
    assert set(presets) == {"behind_tee", "follow_flight", "green_approach"}
    assert all(isinstance(p, ShowcaseCameraPreset) for p in presets.values())
    assert all(math.isfinite(p.fov_vertical_deg) for p in presets.values())

    hud = HudShowcaseLayout()
    assert hud.viewport_size_px == (1280, 720)
    assert 0.0 <= hud.safe_margin_fraction < 0.45
    assert hud.show_carry_banner and hud.show_apex_badge and hud.show_landing_marker


def test_fit_camera_to_flight_arc_frames_trajectory_inside_bounds() -> None:
    """Fitted camera keeps every trajectory point of a #15497 flight inside the view."""
    x = np.linspace(0.0, 240.0, 40)
    z = 32.0 * np.sin(np.pi * x / 240.0)
    trajectory = np.column_stack([x, np.linspace(0.0, 12.0, 40), z])
    presets, size, margin = default_showcase_presets(), (1280, 720), 0.10
    w, h = size
    lo = np.array([margin * w, margin * h]) - 1e-3
    hi = np.array([(1.0 - margin) * w, (1.0 - margin) * h]) + 1e-3
    for name in ("behind_tee", "follow_flight", "green_approach"):
        cam = fit_camera_to_flight_arc(
            presets[name], trajectory, image_size=size, margin_fraction=margin
        )
        proj = projection_from_viewer_perspective(
            cam.position_m, cam.target_m, cam.up_vector, size, cam.fov_vertical_deg
        )
        assert np.all(proj.camera_points(trajectory)[:, 2] > 0.0)
        px = proj.project(trajectory)
        assert np.all((px >= lo) & (px <= hi))


def test_fail_closed_invalid_dimensions_and_placements() -> None:
    """Reject non-positive fairway width, rough < fairway, corridor intrusion, and NaN."""
    with pytest.raises(ValueError, match="fairway_width_m"):
        ParklandFairwayConfig(fairway_width_m=0.0)
    with pytest.raises(ValueError, match="rough_width_m"):
        ParklandFairwayConfig(fairway_width_m=40.0, rough_width_m=30.0)
    with pytest.raises(ValueError, match="finite"):
        ParklandFairwayConfig(fairway_length_m=float("nan"))

    bad_tree = TreePlacement(120.0, 5.0, 0.0, 12.0, 3.0, "left")
    with pytest.raises(ValueError, match="corridor"):
        build_parkland_fairway_scene(ParklandFairwayConfig(tree_placements=(bad_tree,)))

    bad_corr = TreeCorridorSpec("left", 10.0, 25.0, 20.0, 300.0)
    with pytest.raises(ValueError, match="clearance"):
        build_parkland_fairway_scene(ParklandFairwayConfig(left_corridor=bad_corr))

    bad_traj = np.array([[0.0, 0.0, 0.0], [100.0, float("inf"), 10.0]])
    with pytest.raises(ValueError, match="finite"):
        fit_camera_to_flight_arc(default_showcase_presets()["follow_flight"], bad_traj)
