"""Unit tests for Tiger 2000 facing alignment and broadcast overlay compositor (Refs #16056)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.shadow_tracker import tiger_overlay_render as tor
from src.shared.python.shadow_tracker import tiger_trajectory_fitter as ttf

pytestmark = pytest.mark.unit


def _synthetic_ablation_report() -> ttf.AblationComparisonReport:
    """Build a deterministic 4-frame ablation report for overlay manifest tests."""
    phases = ("address", "backswing", "top", "impact")
    fids = tuple(f"frame-{i}" for i in range(len(phases)))
    rows = tuple(tuple(0.05 * i for _ in range(12)) for i in range(len(phases)))
    obs_a = ttf.FitterObservationInput("A_only", fids, phases, rows)
    obs_b = ttf.FitterObservationInput("B_only", fids, phases, rows)
    return ttf.run_ablation_comparison(obs_a, obs_b, ttf.TigerFitConfig())


def test_tiger_fit_config_ships_a_neutral_facing_offset() -> None:
    """Verify the yaw offset is a calibration input, never a hardcoded half-turn."""
    cfg = ttf.TigerFitConfig()
    assert math.isclose(cfg.facing_yaw_offset_rad, 0.0, abs_tol=1e-12)
    assert cfg.enforce_facing_alignment is True


def test_compute_facing_yaw_correction_detects_180_deg_reversal() -> None:
    """Verify 180-degree reversed model forward normal yields pi-radian yaw correction."""
    corr = tor.compute_facing_yaw_correction_rad(
        model_forward=(-1.0, 0.0, 0.0),
        target_facing=(1.0, 0.0, 0.0),
    )
    assert math.isclose(abs(corr), math.pi, rel_tol=1e-6)


def test_align_golfer_facing_yaw_produces_positive_dot_product() -> None:
    """Verify raw facing is measured before correction and the result faces forward."""
    res_unfixed = tor.align_golfer_facing_yaw(
        model_forward=(-1.0, 0.0, 0.0),
        target_facing=(1.0, 0.0, 0.0),
        yaw_offset_rad=0.0,
    )
    assert res_unfixed.was_reversed is True
    assert res_unfixed.raw_dot < 0.0
    assert res_unfixed.corrected_dot > 0.99
    assert math.isclose(abs(res_unfixed.total_yaw_rad), math.pi, rel_tol=1e-9)

    res_fixed = tor.align_golfer_facing_yaw(
        model_forward=(-1.0, 0.0, 0.0),
        target_facing=(1.0, 0.0, 0.0),
        yaw_offset_rad=math.pi,
    )
    assert res_fixed.was_reversed is True
    assert res_fixed.raw_dot < 0.0
    assert res_fixed.corrected_dot > 0.99


def test_fit_tiger_trajectory_rejects_reversed_facing_when_enforced() -> None:
    """Verify fit_tiger_trajectory fails fast when facing is reversed and enforced."""
    phases = ("address", "backswing", "top", "impact")
    fids = tuple(f"f-{i}" for i in range(len(phases)))
    rows = tuple(tuple(0.0 for _ in range(12)) for _ in range(len(phases)))
    obs = ttf.FitterObservationInput("fused_AB", fids, phases, rows)
    bad_cfg = ttf.TigerFitConfig(
        facing_yaw_offset_rad=0.0, enforce_facing_alignment=True
    )
    with pytest.raises(ValueError, match="reversed"):
        ttf.fit_tiger_trajectory(
            obs,
            bad_cfg,
            model_forward=(-1.0, 0.0, 0.0),
            target_facing=(1.0, 0.0, 0.0),
        )


def test_composite_aligned_broadcast_overlay_preserves_shape_and_blends_body() -> None:
    """Verify compositor preserves dtype/shape and blends model + skeleton onto body region."""
    broadcast = np.full((64, 64, 3), 30, dtype=np.uint8)
    model = np.zeros((64, 64, 3), dtype=np.uint8)
    model[20:44, 24:40] = (0, 200, 100)
    segments = (((32.0, 18.0), (32.0, 46.0)), ((24.0, 28.0), (40.0, 28.0)))
    cfg = tor.OverlayBlendConfig(model_alpha=0.5, skeleton_alpha=0.9)

    out = tor.composite_aligned_broadcast_overlay(
        broadcast, model, skeleton_segments=segments, config=cfg
    )
    assert out.shape == broadcast.shape
    assert out.dtype == np.uint8
    assert np.array_equal(out[0:10, 0:10], broadcast[0:10, 0:10])
    assert not np.array_equal(out[22:42, 26:38], broadcast[22:42, 26:38])
    assert int(out[32, 32, 1]) > int(broadcast[32, 32, 1])


def test_build_aligned_overlay_manifest_includes_facing_and_side_by_side() -> None:
    """Verify aligned overlay manifest includes facing metrics and side-by-side entries."""
    report = _synthetic_ablation_report()
    alignment = tor.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    pose = ttf.rotate_pose_to_facing(
        np.array([[0.4, 0.1, 1.2], [-0.3, 0.2, 1.1]]), alignment
    )
    manifest = tor.build_aligned_overlay_manifest(
        report, facing_alignment=alignment, facing_pose=pose
    )
    assert manifest.schema_version == ttf.SCORECARD_SCHEMA
    assert manifest.facing_dot_after > 0.99
    assert manifest.pose_measured is True
    assert len(manifest.frame_entries) == 4
    assert len(manifest.side_by_side_entries) == 4
    assert len(manifest.manifest_sha256) == 64
