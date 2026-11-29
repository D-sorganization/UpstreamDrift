"""Red-first tests for the #16059 facing-guard review blockers (Refs #16073).

Each test below pins the behaviour the #16059 review measured as broken: the
inverted shipped facing guard, the yaw that never reached the pose, the
acceptance manifest that could not record a failure, and the horizontal pixel
mirror that reversed chirality.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from src.shared.python.shadow_tracker import tiger_overlay_render as tor
from src.shared.python.shadow_tracker import tiger_trajectory_fitter as ttf

pytestmark = pytest.mark.unit

_PHASES = ("address", "backswing", "top", "impact")


def _obs() -> ttf.FitterObservationInput:
    """Build a deterministic 4-frame fused observation bundle."""
    fids = tuple(f"f-{i}" for i in range(len(_PHASES)))
    rows = tuple(tuple(0.02 * i for _ in range(12)) for i in range(len(_PHASES)))
    return ttf.FitterObservationInput("fused_AB", fids, _PHASES, rows)


def _report() -> ttf.AblationComparisonReport:
    """Build a deterministic ablation report for manifest tests."""
    fids = tuple(f"f-{i}" for i in range(len(_PHASES)))
    rows = tuple(tuple(0.05 * i for _ in range(12)) for i in range(len(_PHASES)))
    a = ttf.FitterObservationInput("A_only", fids, _PHASES, rows)
    b = ttf.FitterObservationInput("B_only", fids, _PHASES, rows)
    return ttf.run_ablation_comparison(a, b, ttf.TigerFitConfig())


def test_shipped_defaults_accept_healthy_facing_and_reject_reversed() -> None:
    """Blocker 2: at shipped defaults a healthy facing must pass, reversed must fail."""
    cfg = ttf.TigerFitConfig()
    healthy = ttf.fit_tiger_trajectory(
        _obs(), cfg, model_forward=(1.0, 0.0, 0.0), target_facing=(1.0, 0.0, 0.0)
    )
    assert healthy.facing_yaw_rad == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="reversed"):
        ttf.fit_tiger_trajectory(
            _obs(), cfg, model_forward=(-1.0, 0.0, 0.0), target_facing=(1.0, 0.0, 0.0)
        )


def test_raw_dot_is_measured_before_the_yaw_correction() -> None:
    """Blocker 2: raw_dot must describe the shipped model, not the corrected one."""
    unfixed = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=0.0
    )
    offset = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    assert unfixed.raw_dot == pytest.approx(-1.0)
    assert offset.raw_dot == pytest.approx(-1.0)
    assert offset.was_reversed is True
    assert offset.correction_rad == pytest.approx(0.0, abs=1e-12)
    assert offset.total_yaw_rad == pytest.approx(math.pi, rel=1e-9)
    assert offset.corrected_dot == pytest.approx(1.0, rel=1e-9)


def test_measured_yaw_reaches_the_fitted_pose_output() -> None:
    """Blocker 1: the correction must leave the fit as a usable pose/camera yaw."""
    cfg = ttf.TigerFitConfig(enforce_facing_alignment=False)
    res = ttf.fit_tiger_trajectory(
        _obs(), cfg, model_forward=(-1.0, 0.0, 0.0), target_facing=(1.0, 0.0, 0.0)
    )
    assert res.facing_yaw_rad == pytest.approx(math.pi, rel=1e-9)
    assert res.facing_dot_before == pytest.approx(-1.0)
    assert res.facing_dot_after == pytest.approx(1.0, rel=1e-9)


def test_pose_yaw_is_not_measured_when_facing_vectors_are_absent() -> None:
    """Blocker 1: an unmeasured facing must stay null rather than claim alignment."""
    res = ttf.fit_tiger_trajectory(_obs(), ttf.TigerFitConfig())
    assert res.facing_yaw_rad is None
    assert res.facing_dot_before is None
    assert res.facing_dot_after is None


def test_rotate_model_points_z_is_a_real_three_dimensional_yaw() -> None:
    """Blocker 4: facing is corrected by 3D rotation, keeping the vertical axis."""
    pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    turned = ttf.rotate_model_points_z(pts, math.pi / 2.0)
    np.testing.assert_allclose(
        turned, [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], atol=1e-12
    )
    flipped = ttf.rotate_model_points_z(pts, math.pi)
    handed = np.dot(np.cross(flipped[:, 0], flipped[:, 1]), flipped[:, 2])
    assert handed == pytest.approx(1.0, rel=1e-9)


def test_compositor_has_no_horizontal_mirror_knob() -> None:
    """Blocker 4: pixel mirroring reversed hand order and swing direction."""
    names = {f.name for f in dataclasses.fields(tor.OverlayBlendConfig)}
    assert "flip_model_horizontal" not in names
    with pytest.raises((TypeError, AttributeError)):
        tor.OverlayBlendConfig(flip_model_horizontal=True)


def test_compositor_blends_without_reversing_the_model_side() -> None:
    """Blocker 4: an off-centre model stays on its own side after compositing."""
    broadcast = np.zeros((64, 64, 3), dtype=np.uint8)
    model = np.zeros((64, 64, 3), dtype=np.uint8)
    model[20:44, 8:20] = (0, 200, 100)
    out = tor.composite_aligned_broadcast_overlay(
        broadcast, model, config=tor.OverlayBlendConfig(model_alpha=1.0)
    )
    xs, _ = np.nonzero(np.max(out, axis=2) > 0)
    assert float(np.mean(xs)) < 32.0


def test_manifest_requires_real_measured_facing_vectors() -> None:
    """Blocker 3: no hardcoded facing may stand in for a real measurement."""
    with pytest.raises(TypeError):
        tor.build_aligned_overlay_manifest(_report())


def test_manifest_records_a_failing_alignment_without_raising() -> None:
    """Blocker 3: a reversed render must be recorded, not rejected as unbuildable."""
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=0.0
    )
    man = tor.build_aligned_overlay_manifest(
        _report(), facing_alignment=align, measured_dot_after=-1.0
    )
    assert man.facing_dot_before == pytest.approx(-1.0)
    assert man.facing_dot_after == pytest.approx(-1.0)
    assert man.alignment_passed is False
    assert len(man.manifest_sha256) == 64


def test_manifest_passes_when_the_measured_render_faces_the_target() -> None:
    """Blocker 3: a genuinely aligned render is reported as passing."""
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    man = tor.build_aligned_overlay_manifest(_report(), facing_alignment=align)
    assert man.facing_correction_rad == pytest.approx(math.pi, rel=1e-9)
    assert man.facing_dot_after == pytest.approx(1.0, rel=1e-9)
    assert man.alignment_passed is True
    assert man.frame_entries[0]["facing_dot_after"] == pytest.approx(1.0, rel=1e-9)


def test_manifest_rejects_dot_products_outside_the_unit_range() -> None:
    """Blocker 3: honest recording still refuses non-physical measurements."""
    align = ttf.align_golfer_facing_yaw(
        (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=0.0
    )
    with pytest.raises(ValueError, match="facing_dot_after"):
        tor.build_aligned_overlay_manifest(
            _report(), facing_alignment=align, measured_dot_after=1.5
        )
