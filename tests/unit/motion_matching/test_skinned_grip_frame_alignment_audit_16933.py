"""Failing-first audit tests for skinned grip frame alignment (PR #16933, band2-2941)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.shared.python.motion_matching.execution.skinned_grip_frame_alignment import (
    GripFrameAlignmentError,
    GripFrameAlignmentReport,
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
