"""Failing-first offline TDD & DbC tests for skinned grip frame alignment (Refs #15251)."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.execution.skinned_grip_frame_alignment import (
    GripFrameAlignmentError,
    GripFrameAlignmentObservation,
    GripFrameAlignmentPolicy,
    PhysicsParityBundle,
    VisualGeomSpec,
    WristCutPair,
    validate_skinned_grip_frame_alignment,
)

MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "src/shared/python/motion_matching/execution/skinned_grip_frame_alignment.py"
)

pytestmark = pytest.mark.unit


def _make_valid_obs() -> GripFrameAlignmentObservation:
    wrist = WristCutPair(
        forearm_wrist_m=np.array([0.30, 0.05, 0.90], dtype=np.float64),
        skinned_wrist_m=np.array([0.3005, 0.05, 0.90], dtype=np.float64),
        forearm_cut_normal=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        wrist_cut_normal=np.array([0.0, 0.0, -1.0], dtype=np.float64),
    )
    arr = np.ones((4,), dtype=np.float64)
    physics = PhysicsParityBundle(
        baseline_grip_contact={"solref_t": 0.02, "solimp_d": 0.9},
        candidate_grip_contact={"solref_t": 0.02, "solimp_d": 0.9},
        baseline_body_mass_kg=arr.copy(),
        candidate_body_mass_kg=arr.copy(),
        baseline_body_inertia_kgm2=np.ones((4, 3), dtype=np.float64),
        candidate_body_inertia_kgm2=np.ones((4, 3), dtype=np.float64),
        baseline_jnt_range_rad=np.array([[-1.0, 1.0]], dtype=np.float64),
        candidate_jnt_range_rad=np.array([[-1.0, 1.0]], dtype=np.float64),
        baseline_qfrc_inverse=np.zeros((52,), dtype=np.float64),
        candidate_qfrc_inverse=np.zeros((52,), dtype=np.float64),
    )
    return GripFrameAlignmentObservation(
        coordinate_frame="z_up_rh",
        units="SI_meters",
        handedness="right",
        hand_visual_backend="skinned_human",
        nq=52,
        address_square_face_roll_deg=46.0,
        shaft_axis_unit=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        clubface_normal_unit=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        hand_dorsal_axis_unit=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        grasp_rotation=np.eye(3, dtype=np.float64),
        lead_wrist=wrist,
        trail_wrist=wrist,
        visual_geoms=(
            VisualGeomSpec("lead_hand_skin", contype=0, conaffinity=0, mass_kg=0.0),
            VisualGeomSpec("trail_hand_skin", contype=0, conaffinity=0, mass_kg=0.0),
        ),
        physics=physics,
    )


def test_valid_clubface_squared_grip_and_forearm_cut_passes_read_only() -> None:
    obs = _make_valid_obs()
    obs.shaft_axis_unit.flags.writeable = False
    obs.grasp_rotation.flags.writeable = False
    report = validate_skinned_grip_frame_alignment(obs, GripFrameAlignmentPolicy())
    assert report.passed is True
    assert report.failed_checks == ()
    assert report.face_ortho_error_deg <= 1e-9
    assert report.max_wrist_cut_gap_m == pytest.approx(0.0005, abs=1e-12)


def test_rejects_46_deg_clubface_skew_and_non_orthonormal_frame() -> None:
    rad = np.deg2rad(46.0)
    skewed = replace(
        _make_valid_obs(),
        hand_dorsal_axis_unit=np.array(
            [np.cos(rad), np.sin(rad), 0.0], dtype=np.float64
        ),
    )
    rep = validate_skinned_grip_frame_alignment(skewed)
    assert rep.passed is False
    assert "clubface_dorsal_orthogonality" in rep.failed_checks
    assert rep.face_ortho_error_deg == pytest.approx(46.0, abs=1e-6)

    bad_rot = replace(_make_valid_obs(), grasp_rotation=np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(bad_rot)


def test_rejects_57mm_forearm_cut_gap_and_cut_normal_tilt() -> None:
    obs = _make_valid_obs()
    gapped = replace(
        obs.trail_wrist,
        skinned_wrist_m=obs.trail_wrist.forearm_wrist_m + np.array([0.057, 0.0, 0.0]),
    )
    rep_gap = validate_skinned_grip_frame_alignment(replace(obs, trail_wrist=gapped))
    assert rep_gap.passed is False
    assert "forearm_wrist_cut_gap" in rep_gap.failed_checks

    tilt = np.deg2rad(12.0)
    tilted = replace(
        obs.lead_wrist,
        wrist_cut_normal=np.array([np.sin(tilt), 0.0, -np.cos(tilt)], dtype=np.float64),
    )
    rep_tilt = validate_skinned_grip_frame_alignment(replace(obs, lead_wrist=tilted))
    assert rep_tilt.passed is False
    assert "forearm_wrist_cut_normal" in rep_tilt.failed_checks


def test_rejects_visual_geom_mass_collision_and_grip_contact_drift() -> None:
    obs = _make_valid_obs()
    bad_geom = VisualGeomSpec("lead_hand_skin", contype=1, conaffinity=0, mass_kg=0.05)
    rep_geom = validate_skinned_grip_frame_alignment(
        replace(obs, visual_geoms=(bad_geom,))
    )
    assert rep_geom.passed is False
    assert "visual_geom_isolation" in rep_geom.failed_checks

    bad_phys = replace(
        obs.physics, candidate_grip_contact={"solref_t": 0.03, "solimp_d": 0.9}
    )
    rep_phys = validate_skinned_grip_frame_alignment(replace(obs, physics=bad_phys))
    assert rep_phys.passed is False
    assert "grip_contact_physics_invariance" in rep_phys.failed_checks


@pytest.mark.parametrize(
    "mutator",
    [
        lambda o: replace(o, nq=True),
        lambda o: replace(o, address_square_face_roll_deg=True),
        lambda o: replace(o, address_square_face_roll_deg=float("nan")),
        lambda o: replace(o, address_square_face_roll_deg=float("inf")),
        lambda o: replace(o, address_square_face_roll_deg=361.0),
        lambda o: replace(o, coordinate_frame="y_up_rh"),
        lambda o: replace(o, hand_visual_backend="capsule"),
        lambda o: replace(o, shaft_axis_unit=np.array([True, False, False])),
        lambda o: replace(o, clubface_normal_unit=np.array([0.0, np.nan, 0.0])),
        lambda o: replace(o, grasp_rotation="not_an_array"),
    ],
)
def test_rejects_bool_nan_inf_out_of_range_and_wrong_type(mutator) -> None:
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(mutator(_make_valid_obs()))


_HUGE_INT = 10**400


@pytest.mark.parametrize(
    "mutator",
    [
        lambda o: replace(o, address_square_face_roll_deg=_HUGE_INT),
        lambda o: replace(
            o,
            visual_geoms=(
                VisualGeomSpec(
                    "lead_hand_skin", contype=0, conaffinity=0, mass_kg=_HUGE_INT
                ),
            ),
        ),
        lambda o: replace(
            o,
            physics=replace(
                o.physics,
                baseline_grip_contact={"k": _HUGE_INT},
                candidate_grip_contact={"k": _HUGE_INT},
            ),
        ),
        lambda o: replace(
            o,
            physics=replace(
                o.physics,
                baseline_grip_contact={"k": 0.02},
                candidate_grip_contact={"k": _HUGE_INT},
            ),
        ),
    ],
)
def test_oversized_python_int_fails_closed_as_grip_frame_error(mutator) -> None:
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(mutator(_make_valid_obs()))


@pytest.mark.parametrize(
    "tolerance_field",
    [
        "face_ortho_tol_deg",
        "max_wrist_cut_gap_m",
        "max_cut_normal_tilt_deg",
        "physics_atol",
    ],
)
def test_policy_tolerances_fail_closed_on_oversized_python_int(
    tolerance_field: str,
) -> None:
    policy = replace(GripFrameAlignmentPolicy(), **{tolerance_field: _HUGE_INT})
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(_make_valid_obs(), policy)


def test_module_ast_has_no_assert_or_print() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    calls = [
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "print" not in calls
