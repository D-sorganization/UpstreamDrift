"""WP-3 multi-view triangulation into derived joints (#16390)."""

from __future__ import annotations

import numpy as np
import pytest

from src.motion_capture.reconstruct import PinholeCamera, look_at
from src.motion_capture.reconstruct.cameras import intrinsics_from_fov
from src.motion_capture.reconstruct.multiview_capture import (
    DERIVED,
    OBSERVED,
    CameraStream,
    validate_multiview_capture,
)
from src.motion_capture.reconstruct.multiview_triangulation import (
    DERIVED_KINEMATICS_SCHEMA,
    DerivedJoints,
    triangulate_multiview,
)

pytestmark = pytest.mark.unit

FPS = 200.0
FRAMES = 5
JOINTS = ("wrist_r", "club_hosel")
CAM_IDS = ("cam0", "cam1", "cam2", "cam3")


def _cameras() -> list[PinholeCamera]:
    k = intrinsics_from_fov(1920, 1200, 70.0)
    target = np.array([0.0, 1.0, 0.0])
    spots = [
        np.array([0.0, 1.2, 4.0]),
        np.array([-4.0, 1.2, 0.0]),
        np.array([2.5, 3.0, 3.0]),
        np.array([0.0, 1.5, -4.0]),
    ]
    return [
        PinholeCamera(cid, k, look_at(p, target), p, (1920, 1200))
        for cid, p in zip(CAM_IDS, spots, strict=True)
    ]


def _capture(frames: int = FRAMES):
    streams = tuple(
        CameraStream(cid, FPS, "global", np.arange(frames) / FPS) for cid in CAM_IDS
    )
    return validate_multiview_capture(streams)


def _truth() -> np.ndarray:
    # (frames, joints, 3)
    base = np.array([[0.25, 0.9, -0.1], [0.5, 0.8, 0.2]])
    return base[None, :, :] + np.arange(FRAMES)[:, None, None] * np.array(
        [[[0.01, 0.0, 0.02], [-0.02, 0.01, 0.0]]]
    )


def _pixels(cams, truth: np.ndarray) -> np.ndarray:
    # (frames, cameras, joints, 2)
    out = np.full((truth.shape[0], len(cams), truth.shape[1], 2), np.nan)
    for f in range(truth.shape[0]):
        for j in range(truth.shape[1]):
            for c, cam in enumerate(cams):
                out[f, c, j] = cam.project(truth[f, j][None, :])[0][0]
    return out


def test_clean_rig_recovers_derived_joints_exactly() -> None:
    cams = _cameras()
    truth = _truth()
    joints = triangulate_multiview(
        _capture(), cams, _pixels(cams, truth), joint_names=JOINTS
    )
    assert isinstance(joints, DerivedJoints)
    assert joints.authority == DERIVED
    assert joints.joint_names == JOINTS
    assert joints.positions_m.shape == (FRAMES, len(JOINTS), 3)
    assert np.allclose(joints.positions_m, truth, atol=1e-6)
    assert joints.ok_mask.all()
    assert joints.coverage == 1.0
    assert np.allclose(joints.times_s, np.arange(FRAMES) / FPS)
    assert (joints.contributing_views == 4).all()


def test_gross_outlier_view_is_rejected_not_averaged() -> None:
    cams = _cameras()
    truth = _truth()
    px = _pixels(cams, truth)
    px[2, 2, 0] += [150.0, -90.0]
    joints = triangulate_multiview(_capture(), cams, px)
    assert np.allclose(joints.positions_m[2, 0], truth[2, 0], atol=1e-6)
    assert joints.contributing_views[2, 0] == 3


def test_missing_detections_fail_closed_to_nan() -> None:
    cams = _cameras()
    truth = _truth()
    px = _pixels(cams, truth)
    px[1, 1:, 1] = np.nan  # only one view sees the hosel in frame 1
    joints = triangulate_multiview(_capture(), cams, px)
    assert not joints.ok_mask[1, 1]
    assert np.isnan(joints.positions_m[1, 1]).all()
    assert joints.ok_mask[1, 0]


def test_rms_gate_refuses_inconsistent_views() -> None:
    cams = _cameras()
    truth = _truth()
    px = _pixels(cams, truth)
    # Move every view inconsistently so no subset agrees tightly.
    px[0, :, 0] += np.array([[40.0, 0.0], [-40.0, 10.0], [0.0, -35.0], [30.0, 30.0]])
    joints = triangulate_multiview(_capture(), cams, px, gate_px=200.0, max_rms_px=1.0)
    assert not joints.ok_mask[0, 0]
    assert np.isnan(joints.positions_m[0, 0]).all()


def test_derived_joints_cannot_be_rebadged_observed() -> None:
    cams = _cameras()
    joints = triangulate_multiview(_capture(), cams, _pixels(cams, _truth()))
    with pytest.raises(Exception, match="derived"):
        joints.__class__(
            capture=joints.capture,
            joint_names=joints.joint_names,
            times_s=joints.times_s,
            positions_m=joints.positions_m,
            rms_px=joints.rms_px,
            contributing_views=joints.contributing_views,
            authority=OBSERVED,
        )


def test_camera_stream_mismatch_is_refused() -> None:
    cams = _cameras()
    bad = [cams[0], cams[1], cams[2]]
    with pytest.raises(Exception, match="camera"):
        triangulate_multiview(_capture(), bad, _pixels(cams, _truth())[:, :3])


@pytest.mark.parametrize(
    "pixels, confidence, match",
    [
        (
            np.full((2, 4, 2, 2), np.nan),
            None,
            "frames",
        ),  # wrong frame count handled below
        (np.zeros((FRAMES, 4, 2, 3)), None, "pixels"),
        (np.zeros((FRAMES, 4, 2, 2)), np.full((FRAMES, 4, 2), 1.5), "confidence"),
    ],
)
def test_shape_and_confidence_preconditions(pixels, confidence, match) -> None:
    cams = _cameras()
    px = _pixels(cams, _truth()) if match == "frames" else pixels
    capture = _capture(frames=3) if match == "frames" else _capture()
    with pytest.raises(Exception, match=match):
        triangulate_multiview(capture, cams, px, confidence=confidence)


def _payload() -> dict[str, object]:
    cams = _cameras()
    truth = _truth()
    px = _pixels(cams, truth)
    px[0, 1:, 0] = np.nan
    joints = triangulate_multiview(_capture(), cams, px, joint_names=JOINTS)
    return joints.derived_kinematics_payload()


def test_derived_kinematics_payload_has_derived_authority_and_no_camera_ids() -> None:
    proj = _payload()
    assert proj["schema"] == DERIVED_KINEMATICS_SCHEMA
    assert proj["authority"] == DERIVED
    assert proj["fps"] == pytest.approx(FPS)
    assert proj["joint_names"] == list(JOINTS)
    assert proj["positions_m"][0][0] is None
    assert proj["positions_m"][0][1] is not None
    assert "cam0" not in str(proj)


def test_payload_key_set_is_pinned() -> None:
    proj = _payload()
    assert set(proj) == {
        "schema",
        "authority",
        "fps",
        "frames",
        "joint_names",
        "times_s",
        "positions_m",
        "contributing_views",
    }


def test_payload_never_claims_the_affinedrift_publication_schema() -> None:
    # Regression for #16676 review: the payload is an UpstreamDrift-side
    # intermediate, not an affinedrift/mocap-publication-projection/v1
    # manifest; the stamped identifier must never drift back to that name.
    proj = _payload()
    assert DERIVED_KINEMATICS_SCHEMA == "upstreamdrift/mocap-derived-kinematics/v1"
    assert proj["schema"] != "markerless_mocap_publication_projection_v1"
    assert proj["schema"] != "affinedrift/mocap-publication-projection/v1"
    assert not hasattr(DerivedJoints, "sanitized_projection")
