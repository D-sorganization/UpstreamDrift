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
    """Build a deterministic 4-frame fused observation bundle.

    Every joint carries its own target value. A bundle whose twelve DOFs share
    one number is symmetric under the lead/trail wrist swap, so the solver can
    return bit-identical grips and their separation is only float-rounding
    noise (this made the geometry guard below pass on Windows and fail as
    exactly 0.0 on the Linux CI shard).
    """
    fids = tuple(f"f-{i}" for i in range(len(_PHASES)))
    rows = tuple(
        tuple(0.02 * i + 0.001 * j for j in range(12)) for i in range(len(_PHASES))
    )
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
    # Columns, not rows: np.nonzero returns (rows, cols) and only the column
    # axis witnesses a horizontal mirror; the model band is left-of-centre.
    _, xs = np.nonzero(np.max(out, axis=2) > 0)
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


def test_manifest_cannot_pass_on_an_unapplied_correction() -> None:
    """Blocker 1: a dot measured only on a vector never reached a pose, so it fails."""
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    with pytest.raises(ValueError, match="pose"):
        tor.build_aligned_overlay_manifest(_report(), facing_alignment=align)


def test_manifest_rejects_dot_products_outside_the_unit_range() -> None:
    """Blocker 3: honest recording still refuses non-physical measurements."""
    align = ttf.align_golfer_facing_yaw(
        (1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=0.0
    )
    with pytest.raises(ValueError, match="facing_dot_after"):
        tor.build_aligned_overlay_manifest(
            _report(), facing_alignment=align, measured_dot_after=1.5
        )


# --- Blocker 1: the measured yaw must reach the pose, not just the report -----


def test_fitted_model_points_expose_the_solved_pose_geometry() -> None:
    """The fit must hand the renderer the real model-space geometry it solved."""
    res = ttf.fit_tiger_trajectory(_obs(), ttf.TigerFitConfig())
    pts = ttf.fitted_model_points(res)
    assert pts.shape == (len(_PHASES), 2, 3)
    assert np.isfinite(pts).all()
    sep = float(np.max(np.linalg.norm(pts[:, 0] - pts[:, 1], axis=1)))
    assert sep > 1e-9


def test_rotate_pose_to_facing_moves_the_geometry_by_the_measured_yaw() -> None:
    """Blocker 1: a half-turn measurement must actually rotate the pose points."""
    pts = np.array([[0.3, 0.1, 1.2], [-0.2, 0.4, 0.9]])
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    pose = ttf.rotate_pose_to_facing(pts, align)
    np.testing.assert_allclose(
        np.asarray(pose.points_xyz),
        [[-0.3, -0.1, 1.2], [0.2, -0.4, 0.9]],
        atol=1e-12,
    )
    assert pose.yaw_rad == pytest.approx(math.pi, rel=1e-9)


def test_rotate_pose_to_facing_re_measures_the_dot_from_rotated_geometry() -> None:
    """Blocker 1+3: the dot describes the yaw actually applied, never the one claimed.

    A renderer that skipped the correction must be caught by the re-measurement.
    """
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=0.0
    )
    assert align.total_yaw_rad == pytest.approx(math.pi, rel=1e-9)
    skipped = ttf.rotate_pose_to_facing(np.array([[1.0, 0.0, 1.1]]), align, yaw_rad=0.0)
    assert skipped.dot_before == pytest.approx(-1.0)
    assert skipped.dot_after == pytest.approx(-1.0)
    assert skipped.aligned is False
    applied = ttf.rotate_pose_to_facing(np.array([[1.0, 0.0, 1.1]]), align)
    assert applied.dot_after == pytest.approx(1.0, rel=1e-9)
    assert applied.aligned is True


def test_rotate_pose_to_facing_keeps_handedness_and_height() -> None:
    """Blocker 4: the pose is rotated, never mirrored — z, distance, chirality survive."""
    pts = np.array([[1.0, 0.0, 0.4], [0.0, 1.0, 1.1], [0.0, 0.0, 1.9]])
    align = ttf.align_golfer_facing_yaw(
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), yaw_offset_rad=0.0
    )
    turned = np.asarray(ttf.rotate_pose_to_facing(pts, align).points_xyz)
    np.testing.assert_allclose(turned[:, 2], pts[:, 2], atol=1e-12)
    zed = np.array([0.0, 0.0, 1.0])
    before = np.dot(np.cross(pts[1] - pts[0], pts[2] - pts[0]), zed)
    now = np.dot(np.cross(turned[1] - turned[0], turned[2] - turned[0]), zed)
    assert before * now > 0.0
    np.testing.assert_allclose(
        np.linalg.norm(turned[1] - turned[0]),
        np.linalg.norm(pts[1] - pts[0]),
        atol=1e-12,
    )


def test_rotation_records_the_vectors_it_was_measured_against() -> None:
    """Design by contract: the measurement record carries its own inputs."""
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    assert align.model_forward == pytest.approx((-1.0, 0.0, 0.0))
    assert align.target_facing == pytest.approx((1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="points"):
        ttf.rotate_pose_to_facing(np.array([[1.0, 2.0]]), align)


def test_fit_tiger_trajectory_returns_the_rotated_pose() -> None:
    """Blocker 1: the fit output must carry geometry the renderer can use directly."""
    cfg = ttf.TigerFitConfig(enforce_facing_alignment=False)
    res = ttf.fit_tiger_trajectory(
        _obs(), cfg, model_forward=(-1.0, 0.0, 0.0), target_facing=(1.0, 0.0, 0.0)
    )
    pose = res.facing_pose
    assert pose is not None
    assert pose.yaw_rad == pytest.approx(math.pi, rel=1e-9)
    assert pose.dot_after == pytest.approx(1.0, rel=1e-9)
    assert pose.aligned is True
    raw = ttf.fitted_model_points(res)
    turned = np.asarray(pose.points_xyz)
    np.testing.assert_allclose(turned[:, :, :2], -raw[:, :, :2], atol=1e-9)
    np.testing.assert_allclose(turned[:, :, 2], raw[:, :, 2], atol=1e-12)
    assert not np.array_equal(turned, raw)


def test_fit_without_facing_measurement_carries_no_pose() -> None:
    """An unmeasured facing must not fabricate a rotated pose."""
    res = ttf.fit_tiger_trajectory(_obs(), ttf.TigerFitConfig())
    assert res.facing_pose is None
    assert res.facing_dot_after is None


def test_scorecard_omits_pose_geometry_so_digests_stay_stable() -> None:
    """The pose is render plumbing, not scorecard evidence."""
    res = ttf.fit_tiger_trajectory(
        _obs(),
        ttf.TigerFitConfig(enforce_facing_alignment=False),
        model_forward=(-1.0, 0.0, 0.0),
        target_facing=(1.0, 0.0, 0.0),
    )
    card = res.to_scorecard_dict()
    assert "facing_pose" not in card
    assert card["facing_yaw_rad"] == pytest.approx(math.pi, rel=1e-9)


def test_manifest_records_a_renderer_that_skipped_the_correction() -> None:
    """Blocker 1: an applied yaw of zero fails, it does not inherit the prescribed pass."""
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    skipped = ttf.rotate_pose_to_facing(np.array([[0.4, 0.1, 1.2]]), align, yaw_rad=0.0)
    man = tor.build_aligned_overlay_manifest(
        _report(), facing_alignment=align, facing_pose=skipped
    )
    assert man.facing_correction_rad == pytest.approx(math.pi, rel=1e-9)
    assert man.facing_yaw_applied_rad == pytest.approx(0.0, abs=1e-12)
    assert man.facing_dot_after == pytest.approx(-1.0)
    assert man.pose_measured is True
    assert man.alignment_passed is False


def test_manifest_certifies_the_rotation_that_reached_the_pose() -> None:
    """Blocker 1+3: the applied yaw is recorded and the dot comes from the pose."""
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    pose = ttf.rotate_pose_to_facing(np.array([[0.4, 0.1, 1.2]]), align)
    man = tor.build_aligned_overlay_manifest(
        _report(), facing_alignment=align, facing_pose=pose
    )
    assert man.facing_correction_rad == pytest.approx(math.pi, rel=1e-9)
    assert man.facing_yaw_applied_rad == pytest.approx(math.pi, rel=1e-9)
    assert man.facing_dot_after == pytest.approx(pose.dot_after, rel=1e-12)
    assert man.pose_measured is True
    assert man.alignment_passed is True
    assert man.frame_entries[0]["facing_dot_after"] == pytest.approx(1.0, rel=1e-9)


def test_manifest_records_a_render_that_still_faces_away() -> None:
    """Blocker 3: a post-render measurement that fails overrides the prescribed pass."""
    align = ttf.align_golfer_facing_yaw(
        (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), yaw_offset_rad=math.pi
    )
    pose = ttf.rotate_pose_to_facing(np.array([[0.4, 0.1, 1.2]]), align)
    man = tor.build_aligned_overlay_manifest(
        _report(), facing_alignment=align, facing_pose=pose, measured_dot_after=-1.0
    )
    assert man.facing_yaw_applied_rad == pytest.approx(math.pi, rel=1e-9)
    assert man.facing_dot_after == pytest.approx(-1.0)
    assert man.alignment_passed is False


# --- Post-merge relay residuals (FIX-NEEDED run-c2449524399d at 97b5d808) -----


def _evidenced_report(
    model_forward: tuple[float, float, float] = (1.0, 0.0, 0.0),
    target_facing: tuple[float, float, float] = (1.0, 0.0, 0.0),
) -> ttf.AblationComparisonReport:
    """A report whose three modes all carry facing evidence for one vector pair.

    Unlike ``_report()`` the fused fit here records ``facing_dot_before``,
    ``facing_yaw_rad`` and ``facing_dot_after``, so the manifest builder must
    check that the alignment it is handed describes that same measurement.
    """
    fids = tuple(f"f-{i}" for i in range(len(_PHASES)))
    rows = tuple(
        tuple(0.02 * i + 0.001 * j for j in range(12)) for i in range(len(_PHASES))
    )
    cfg = ttf.TigerFitConfig()
    fits = tuple(
        ttf.fit_tiger_trajectory(
            ttf.FitterObservationInput(mode, fids, _PHASES, rows),
            cfg,
            model_forward=model_forward,
            target_facing=target_facing,
        )
        for mode in ("A_only", "B_only", "fused_AB")
    )
    return ttf.AblationComparisonReport(cfg.model_id, cfg.config_sha256, *fits)


def test_manifest_rejects_a_fit_record_from_a_different_alignment() -> None:
    """Relay blocker: a reversed alignment may not borrow a healthy fit's pass.

    Reproduction from run-c2449524399d: a reversed ``facing_alignment``
    (raw_dot -1, prescribed yaw pi) combined with a fit whose own measurement
    was healthy and zero-yaw produced raw_dot=-1, applied_yaw=pi,
    pose_measured=True and a passing manifest.
    """
    reversed_align = ttf.align_golfer_facing_yaw((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="different alignment"):
        tor.build_aligned_overlay_manifest(
            _evidenced_report(), facing_alignment=reversed_align
        )


def test_manifest_rejects_a_fit_yaw_from_a_different_offset() -> None:
    """Relay blocker: equal raw dots but different prescribed yaws are two measurements."""
    diag = math.sqrt(0.5)
    report = _evidenced_report((diag, diag, 0.0), (1.0, 0.0, 0.0))
    prescribed = ttf.align_golfer_facing_yaw((1.0, 0.0, 0.0), (diag, diag, 0.0))
    assert prescribed.raw_dot == pytest.approx(report.fused_ab.facing_dot_before)
    assert prescribed.total_yaw_rad == pytest.approx(math.pi / 4.0, rel=1e-9)
    with pytest.raises(ValueError, match="different alignment"):
        tor.build_aligned_overlay_manifest(report, facing_alignment=prescribed)


def test_manifest_rejects_a_pose_measured_against_other_vectors() -> None:
    """Relay blocker: the pose's own raw dot must be the alignment's raw dot."""
    healthy = ttf.align_golfer_facing_yaw((1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    foreign = ttf.align_golfer_facing_yaw((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    pose = ttf.rotate_pose_to_facing(np.array([[0.4, 0.1, 1.2]]), foreign)
    with pytest.raises(ValueError, match="different alignment"):
        tor.build_aligned_overlay_manifest(
            _report(), facing_alignment=healthy, facing_pose=pose
        )


def test_manifest_still_passes_when_fit_and_alignment_share_one_measurement() -> None:
    """Regression: the consistency guards must not reject coherent evidence."""
    same = ttf.align_golfer_facing_yaw((1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    man = tor.build_aligned_overlay_manifest(_evidenced_report(), facing_alignment=same)
    assert man.facing_dot_before == pytest.approx(1.0)
    assert man.facing_dot_after == pytest.approx(1.0)
    assert man.facing_yaw_applied_rad == pytest.approx(0.0, abs=1e-12)
    assert man.alignment_passed is True


def test_shipped_guard_rejects_an_orthogonal_facing() -> None:
    """PASS-review nit: dot == 0 witnesses no forward facing, so enforcing must reject it."""
    with pytest.raises(ValueError, match="reversed"):
        ttf.fit_tiger_trajectory(
            _obs(),
            ttf.TigerFitConfig(),
            model_forward=(0.0, 1.0, 0.0),
            target_facing=(1.0, 0.0, 0.0),
        )
