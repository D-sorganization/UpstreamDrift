"""Failing-first audit tests for skinned grip frame alignment (PR #16933, band2-2941)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_matching.execution.skinned_grip_frame_alignment import (
    GripFrameAlignmentError,
    GripFrameAlignmentPolicy,
    GripFrameAlignmentReport,
    VisualGeomSpec,
    validate_skinned_grip_frame_alignment,
)
from tests.unit.motion_matching.test_skinned_grip_frame_alignment_15251 import (
    _make_valid_obs,
)

pytestmark = pytest.mark.unit


def test_p0_1_rejects_dorsal_parallel_to_shaft() -> None:
    obs = replace(
        _make_valid_obs(),
        shaft_axis_unit=np.array([0.0, 0.0, 1.0]),
        clubface_normal_unit=np.array([1.0, 0.0, 0.0]),
        hand_dorsal_axis_unit=np.array([0.0, 0.0, 1.0]),
    )
    rep = validate_skinned_grip_frame_alignment(obs)
    assert rep.passed is False
    assert "clubface_dorsal_orthogonality" in rep.failed_checks


def test_p0_1_rejects_180deg_flipped_dorsal() -> None:
    obs = replace(
        _make_valid_obs(),
        shaft_axis_unit=np.array([0.0, 0.0, 1.0]),
        clubface_normal_unit=np.array([1.0, 0.0, 0.0]),
        hand_dorsal_axis_unit=np.array([0.0, -1.0, 0.0]),
    )
    rep = validate_skinned_grip_frame_alignment(obs)
    assert rep.passed is False
    assert "clubface_dorsal_orthogonality" in rep.failed_checks


def test_p0_2_rejects_unmirrored_axes_declared_left_handed() -> None:
    obs = replace(
        _make_valid_obs(),
        handedness="left",
        address_square_face_roll_deg=179.0,
        grasp_rotation=np.diag([1.0, -1.0, -1.0]),
    )
    rep = validate_skinned_grip_frame_alignment(obs)
    assert rep.passed is False
    assert "clubface_dorsal_orthogonality" in rep.failed_checks


def test_p0_1_signed_axis_metric_stays_zero_on_valid_right_handed_frame() -> None:
    rep = validate_skinned_grip_frame_alignment(_make_valid_obs())
    assert rep.passed is True
    assert isinstance(rep, GripFrameAlignmentReport)
    assert rep.face_ortho_error_deg <= 1e-9


@pytest.mark.parametrize(
    "mutator",
    [
        lambda o: replace(o, handedness=["right"]),
        lambda o: replace(o, handedness={"right"}),
        lambda o: replace(o, visual_geoms=123),
        lambda o: replace(o, visual_geoms=iter(())),
    ],
)
def test_wrong_type_fields_fail_closed_as_grip_frame_error(mutator) -> None:
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(mutator(_make_valid_obs()))


def test_left_handed_mirrored_frame_passes() -> None:
    # Sagittal mirror M = diag(-1, 1, 1) (det = -1) flips the frame pole,
    # so a properly mirrored left-handed observation must pass at ~0 deg.
    base = _make_valid_obs()
    mirror = np.diag([-1.0, 1.0, 1.0])
    obs = replace(
        base,
        handedness="left",
        shaft_axis_unit=mirror @ base.shaft_axis_unit,
        clubface_normal_unit=mirror @ base.clubface_normal_unit,
        hand_dorsal_axis_unit=mirror @ base.hand_dorsal_axis_unit,
    )
    rep = validate_skinned_grip_frame_alignment(obs)
    assert rep.passed is True
    assert rep.failed_checks == ()
    assert rep.face_ortho_error_deg <= 1e-9


@pytest.mark.parametrize(
    "mutator",
    [
        lambda o: replace(o, handedness=np.array(["right"])),
        lambda o: replace(o, handedness=np.array(["right", "left"])),
        lambda o: replace(o, coordinate_frame=np.array(["z_up_rh"])),
        lambda o: replace(o, units=np.array(["SI_meters"])),
        lambda o: replace(o, hand_visual_backend=np.array(["skinned_human"])),
    ],
)
def test_array_valued_string_fields_fail_closed_as_grip_frame_error(mutator) -> None:
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(mutator(_make_valid_obs()))


@pytest.mark.parametrize(
    "bad_name",
    [None, 123, True, np.array(["lead_hand_skin"]), np.array(["a", "b"])],
)
def test_visual_geom_name_wrong_type_fails_closed(bad_name) -> None:
    obs = replace(
        _make_valid_obs(),
        visual_geoms=(VisualGeomSpec(bad_name, contype=0, conaffinity=0, mass_kg=0.0),),
    )
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(obs)


@pytest.mark.parametrize("bad_key", [1, True, None, 0.5])
def test_grip_contact_non_str_key_fails_closed(bad_key) -> None:
    base = _make_valid_obs()
    obs = replace(
        base,
        physics=replace(
            base.physics,
            baseline_grip_contact={bad_key: 0.02},
            candidate_grip_contact={bad_key: 0.02},
        ),
    )
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(obs)


def test_str_subclass_geom_name_and_contact_key_pass() -> None:
    base = _make_valid_obs()
    obs = replace(
        base,
        visual_geoms=(
            VisualGeomSpec(
                np.str_("lead_hand_skin"), contype=0, conaffinity=0, mass_kg=0.0
            ),
        ),
        physics=replace(
            base.physics,
            baseline_grip_contact={np.str_("k"): 0.02},
            candidate_grip_contact={np.str_("k"): 0.02},
        ),
    )
    rep = validate_skinned_grip_frame_alignment(obs)
    assert rep.passed is True


@pytest.mark.parametrize(
    ("field", "val"),
    [
        ("face_ortho_tol_deg", 180.0),
        ("face_ortho_tol_deg", 5.5),
        ("max_wrist_cut_gap_m", 1e9),
        ("max_wrist_cut_gap_m", 0.011),
        ("max_cut_normal_tilt_deg", 180.0),
        ("max_cut_normal_tilt_deg", 15.5),
        ("physics_atol", 1e9),
        ("physics_atol", 1e-5),
        ("face_ortho_tol_deg", float("nan")),
        ("face_ortho_tol_deg", float("inf")),
        ("face_ortho_tol_deg", True),
        ("face_ortho_tol_deg", -1e-6),
        ("face_ortho_tol_deg", "0.5"),
    ],
)
def test_p1_1_policy_tolerances_reject_widened_or_invalid_bounds(
    field: str, val: object
) -> None:
    policy = replace(GripFrameAlignmentPolicy(), **{field: val})  # type: ignore[arg-type]
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(_make_valid_obs(), policy)


def test_p1_1_policy_tolerance_ceilings_are_inclusive() -> None:
    policy = replace(
        GripFrameAlignmentPolicy(),
        face_ortho_tol_deg=5.0,
        max_wrist_cut_gap_m=0.010,
        max_cut_normal_tilt_deg=15.0,
        physics_atol=1e-6,
    )
    rep = validate_skinned_grip_frame_alignment(_make_valid_obs(), policy)
    assert rep.passed is True


def test_p1_2_physics_parity_rejects_empty_grip_contact() -> None:
    base = _make_valid_obs()
    obs = replace(
        base,
        physics=replace(
            base.physics,
            baseline_grip_contact={},
            candidate_grip_contact={},
        ),
    )
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(obs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("qfrc_inverse", np.zeros((1,), dtype=np.float64)),
        ("qfrc_inverse", np.zeros((51,), dtype=np.float64)),
        ("body_mass_kg", np.array([], dtype=np.float64)),
        ("body_inertia_kgm2", np.zeros((12,), dtype=np.float64)),
        ("jnt_range_rad", np.array([-1.0, 1.0], dtype=np.float64)),
    ],
)
def test_p1_2_physics_parity_rejects_wrong_shape_or_empty_arrays(
    field: str, value: np.ndarray
) -> None:
    base = _make_valid_obs()
    obs = replace(
        base,
        physics=replace(
            base.physics,
            **{f"baseline_{field}": value, f"candidate_{field}": value},  # type: ignore[arg-type]
        ),
    )
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(obs)


def test_p2_1_visual_geom_rejects_empty_name_and_duplicates() -> None:
    obs = _make_valid_obs()
    unnamed = VisualGeomSpec("", contype=0, conaffinity=0, mass_kg=0.0)
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(replace(obs, visual_geoms=(unnamed,)))

    blank = VisualGeomSpec("   ", contype=0, conaffinity=0, mass_kg=0.0)
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(replace(obs, visual_geoms=(blank,)))

    duplicated = VisualGeomSpec("lead_hand_skin", contype=0, conaffinity=0, mass_kg=0.0)
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(
            replace(obs, visual_geoms=(duplicated, duplicated))
        )


@pytest.mark.parametrize(
    "name",
    [
        "capsule",
        "hand_mobility",
        "Lead_Hand_Capsule_Skin",
        "hand_mobility_proxy",
    ],
)
def test_p2_1_visual_geom_rejects_capsuled_hand_geom_names(name: str) -> None:
    obs = replace(
        _make_valid_obs(),
        visual_geoms=(VisualGeomSpec(name, contype=0, conaffinity=0, mass_kg=0.0),),
    )
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(obs)


def test_p2_1_visual_geoms_must_be_an_immutable_tuple() -> None:
    geom = VisualGeomSpec("lead_hand_skin", contype=0, conaffinity=0, mass_kg=0.0)
    with pytest.raises(GripFrameAlignmentError):
        validate_skinned_grip_frame_alignment(
            replace(_make_valid_obs(), visual_geoms=[geom])  # type: ignore[arg-type]
        )


def _make_report(**overrides: object) -> GripFrameAlignmentReport:
    fields: dict[str, object] = {
        "passed": True,
        "failed_checks": (),
        "face_ortho_error_deg": 0.0,
        "max_wrist_cut_gap_m": 0.0,
        "max_cut_normal_tilt_deg": 0.0,
        "max_physics_delta": 0.0,
    }
    fields.update(overrides)
    return GripFrameAlignmentReport(**fields)  # type: ignore[arg-type]


def test_p2_2_report_accepts_consistent_verdicts() -> None:
    passing = _make_report()
    assert passing.passed is True
    assert passing.failed_checks == ()

    failing = _make_report(
        passed=False,
        failed_checks=("clubface_dorsal_orthogonality",),
        face_ortho_error_deg=45.0,
    )
    assert failing.passed is False
    assert failing.failed_checks == ("clubface_dorsal_orthogonality",)


@pytest.mark.parametrize(
    "overrides",
    [
        {"passed": True, "failed_checks": ("clubface_dorsal_orthogonality",)},
        {"passed": False, "failed_checks": ()},
        {
            "passed": False,
            "failed_checks": ("forearm_wrist_cut_gap", "forearm_wrist_cut_gap"),
        },
        {"passed": False, "failed_checks": ("",)},
        {"passed": False, "failed_checks": ("forearm_wrist_cut_gap", 3)},
        {"passed": False, "failed_checks": ["forearm_wrist_cut_gap"]},
        {"passed": "yes"},
        {"passed": 1},
    ],
)
def test_p2_2_report_rejects_inconsistent_verdict(overrides: dict[str, object]) -> None:
    with pytest.raises((ValueError, GripFrameAlignmentError)):
        _make_report(**overrides)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("face_ortho_error_deg", float("nan")),
        ("face_ortho_error_deg", float("inf")),
        ("face_ortho_error_deg", -1e-9),
        ("max_wrist_cut_gap_m", -0.001),
        ("max_cut_normal_tilt_deg", float("nan")),
        ("max_physics_delta", -1.0),
        ("max_wrist_cut_gap_m", "0.0"),
    ],
)
def test_p2_2_report_rejects_non_finite_or_negative_metrics(
    field: str, value: object
) -> None:
    with pytest.raises((ValueError, GripFrameAlignmentError)):
        _make_report(
            passed=False, failed_checks=("forearm_wrist_cut_gap",), **{field: value}
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"passed": False, "failed_checks": ("   ",)},
        {"passed": False, "failed_checks": ("bogus_check",)},
        {"passed": True, "face_ortho_error_deg": 45.0},
        {"passed": True, "max_physics_delta": 1.0},
        {
            "passed": False,
            "failed_checks": ("clubface_dorsal_orthogonality",),
            "face_ortho_error_deg": 0.0,
        },
    ],
)
def test_p2_2_report_rejects_forged_verdict_metrics(
    overrides: dict[str, object],
) -> None:
    with pytest.raises((ValueError, GripFrameAlignmentError)):
        _make_report(**overrides)
