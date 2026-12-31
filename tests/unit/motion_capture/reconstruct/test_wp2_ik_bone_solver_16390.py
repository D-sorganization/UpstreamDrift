"""Offline, mock-free tests for the WP-2 keypoint-to-IK bone solver (#16390)."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

# fmt: off
from src.motion_capture.reconstruct.wp2_ik_bone_solver import (
    ADR0059_TRUNK_COUPLING, BoneSegmentConstraint, ConfidenceDomainContractError,
    DegenerateBoneContractError, FitConvergenceError, KeypointIkSolverInput,
    NumericHygieneContractError,
    RestrictedProvenanceError, TopologyShapeContractError, solve_keypoint_ik,
)
# fmt: on

pytestmark = pytest.mark.unit

_JOINT_STR = (
    "pelvis left_hip right_hip spine thorax left_shoulder right_shoulder "
    "left_elbow left_wrist right_elbow right_wrist club_shaft club_hosel"
)
JOINTS = _JOINT_STR.split()
SRC = "rtmpose_coco_wholebody_apache2"
_BASE_STR = (
    "0 0 .95 0 .1 .95 0 -.1 .95 0 0 1.17 0 0 1.4 0 .18 1.4 0 -.18 1.4 "
    ".18 .18 1.16 .34 .08 .98 .18 -.18 1.16 .34 -.08 .98 .61 .08 .62 "
    ".91 .08 .22"
)
BASE = np.array(_BASE_STR.split(), dtype=np.float64).reshape(13, 3)
# fmt: off
BONES = (BoneSegmentConstraint("pelvis_l", "pelvis", "left_hip", 0.10),
         BoneSegmentConstraint("pelvis_r", "pelvis", "right_hip", 0.10),
         BoneSegmentConstraint("lower_spine", "pelvis", "spine", 0.22),
         BoneSegmentConstraint("upper_spine", "spine", "thorax", 0.23),
         BoneSegmentConstraint("clavicle_l", "thorax", "left_shoulder", 0.18),
         BoneSegmentConstraint("clavicle_r", "thorax", "right_shoulder", 0.18),
         BoneSegmentConstraint("upper_arm_l", "left_shoulder", "left_elbow", 0.30),
         BoneSegmentConstraint("forearm_l", "left_elbow", "left_wrist", 0.26),
         BoneSegmentConstraint("upper_arm_r", "right_shoulder", "right_elbow", 0.30),
         BoneSegmentConstraint("forearm_r", "right_elbow", "right_wrist", 0.26),
         BoneSegmentConstraint("grip_to_shaft", "left_wrist", "club_shaft", 0.45),
         BoneSegmentConstraint("shaft_to_hosel", "club_shaft", "club_hosel", 0.50))
# fmt: on


def _synthetic_3d_fixture(frames: int = 3) -> tuple[np.ndarray, np.ndarray]:
    pts = np.repeat(BASE[None, :, :], frames, axis=0)
    conf = np.full((frames, len(JOINTS)), 0.92, dtype=np.float64)
    return pts, conf


K_MAT = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
# World z_up_rh -> camera (x right, y down, z forward), camera looking along +X.
EXTRINSICS = np.array(
    [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.2], [1.0, 0.0, 0.0, 3.0]]
)


def _project(pts: np.ndarray) -> np.ndarray:
    cam = pts @ EXTRINSICS[:, :3].T + EXTRINSICS[:, 3]
    return (cam @ K_MAT.T)[..., :2] / cam[..., 2:3]


def _payload_2d(pts: np.ndarray, conf: np.ndarray) -> KeypointIkSolverInput:
    # fmt: off
    return KeypointIkSolverInput(_project(pts), conf, JOINTS, BONES, K_MAT, SRC,
                                 camera_extrinsics=EXTRINSICS)
    # fmt: on


def test_rigid_bone_length_invariance_3d_and_2d_coupled_trunk() -> None:
    pts, conf = _synthetic_3d_fixture(frames=4)
    pts[1, JOINTS.index("left_wrist"), 0] += 0.09  # +15% detector depth stretch
    pts[2, JOINTS.index("club_hosel"), 2] -= 0.11  # club foreshortening jitter
    # fmt: off
    sol3d = solve_keypoint_ik(KeypointIkSolverInput(pts, conf, JOINTS, BONES, None, SRC))
    # fmt: on
    idx = {name: i for i, name in enumerate(JOINTS)}
    fk = sol3d.fk_positions_m
    for bone in BONES:
        # fmt: off
        seg = fk[:, idx[bone.child_joint]] - fk[:, idx[bone.parent_joint]]
        np.testing.assert_allclose(np.linalg.norm(seg, axis=-1), bone.length_m, atol=1e-9)
        # fmt: on
    assert sol3d.max_bone_drift_m <= 1e-9
    assert sol3d.provenance_badge == "model_scenario"
    quats = np.linalg.norm(sol3d.qpos[:, 3:7], axis=-1)
    np.testing.assert_allclose(quats, 1.0, atol=1e-12)
    # fmt: off
    trunk_q, theta_q = sol3d.qpos[:, 7:13], sol3d.qpos[:, 13:16]
    np.testing.assert_allclose(trunk_q, theta_q @ ADR0059_TRUNK_COUPLING.T, atol=1e-12)
    # fmt: on

    k_mat = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])
    sol2d = solve_keypoint_ik(_payload_2d(pts, conf))
    assert sol2d.max_bone_drift_m <= 1e-9


def test_low_confidence_masking_quarantines_distal_without_origin_pull() -> None:
    pts, conf = _synthetic_3d_fixture(frames=2)
    hosel_i = JOINTS.index("club_hosel")
    pts[1, hosel_i] = np.nan
    conf[1, hosel_i] = 0.10
    payload = KeypointIkSolverInput(pts, conf, JOINTS, BONES, None, SRC)
    sol = solve_keypoint_ik(payload, min_conf=0.25)
    assert bool(sol.active_mask[1, hosel_i]) is False
    assert np.all(np.isfinite(sol.qpos))
    np.testing.assert_allclose(sol.qpos[1, :7], sol.qpos[0, :7], atol=1e-6)


def _mutate(name: str) -> KeypointIkSolverInput:
    pts, conf = _synthetic_3d_fixture(frames=2)
    joints, bones, src = list(JOINTS), list(BONES), "rtmpose_apache2"
    if name == "bool_keypoints":
        pts = np.ones_like(pts, dtype=bool)
    elif name == "np_bool_conf":
        conf = np.ones_like(conf, dtype=np.bool_)
    elif name == "nan_active_coord":
        pts[0, 0, 1] = np.nan
    elif name == "inf_coord":
        pts[0, 3, 2] = np.inf
    elif name == "neg_confidence":
        conf[0, 5] = -0.01
    elif name == "missing_joint":
        joints, pts, conf = joints[:-1], pts[:, :-1, :], conf[:, :-1]
    elif name == "wrong_shape":
        pts = np.zeros((2, len(JOINTS), 4), dtype=np.float64)
    elif name == "zero_bone_len":
        bones = [
            *bones[:-1],
            BoneSegmentConstraint("bad", "club_shaft", "club_hosel", 0.0),
        ]
    elif name == "collapsed_bone_obs":
        pts[0, joints.index("spine")] = pts[0, joints.index("pelvis")]
    else:
        src = "wham_smplx_backbone"
    return KeypointIkSolverInput(pts, conf, joints, bones, None, src)


# fmt: off
@pytest.mark.parametrize("name,expected_exc", [
    ("bool_keypoints", NumericHygieneContractError),
    ("np_bool_conf", NumericHygieneContractError),
    ("nan_active_coord", NumericHygieneContractError),
    ("inf_coord", NumericHygieneContractError),
    ("neg_confidence", ConfidenceDomainContractError),
    ("missing_joint", TopologyShapeContractError),
    ("wrong_shape", TopologyShapeContractError),
    ("zero_bone_len", DegenerateBoneContractError),
    ("collapsed_bone_obs", DegenerateBoneContractError),
    ("banned_smplx", RestrictedProvenanceError),
])
# fmt: on
def test_invalid_inputs_rejected_and_python_optimize_safe(
    name: str, expected_exc: type[Exception]
) -> None:
    with pytest.raises(expected_exc):
        solve_keypoint_ik(_mutate(name))


def test_module_ast_contains_zero_assert_or_print() -> None:
    # tests/conftest.py chdirs every test to tmp_path; resolve from __file__.
    repo_root = Path(__file__).resolve().parents[4]
    mod_path = repo_root / "src/motion_capture/reconstruct/wp2_ik_bone_solver.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    # fmt: off
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == "print"]
    # fmt: on


def _yawed(degrees: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.radians(degrees)
    # fmt: off
    rot = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0],
                    [0.0, 0.0, 1.0]])
    # fmt: on
    pts, conf = _synthetic_3d_fixture(frames=1)
    return pts @ rot.T, conf


@pytest.mark.parametrize("dims", [3, 2])
@pytest.mark.parametrize("degrees", [150.0, 180.0, -135.0])
def test_fk_fits_observations_in_world_frame(degrees: float, dims: int) -> None:
    """Off-axis headings need real optimisation; output stays z_up_rh."""
    pts, conf = _yawed(degrees)
    payload = (
        _payload_2d(pts, conf)
        if dims == 2
        else KeypointIkSolverInput(pts, conf, JOINTS, BONES, None, SRC)
    )
    sol = solve_keypoint_ik(payload)
    error = np.linalg.norm(sol.fk_positions_m - pts, axis=-1)
    assert float(error.max()) < 0.03
    assert sol.weighted_rms_residual < (1.0 if dims == 2 else 0.01)
    np.testing.assert_allclose(sol.qpos[0, :3], pts[0, 0], atol=0.01)


def test_unfittable_pose_raises_instead_of_returning() -> None:
    pts, conf = _synthetic_3d_fixture(frames=2)
    pts[1, JOINTS.index("right_wrist")] += [0.0, 0.0, 1.5]
    with pytest.raises(FitConvergenceError, match="frame 1"):
        solve_keypoint_ik(KeypointIkSolverInput(pts, conf, JOINTS, BONES, None, SRC))


def test_receipt_covers_every_solver_input() -> None:
    pts, conf = _synthetic_3d_fixture(frames=1)
    base = KeypointIkSolverInput(pts, conf, JOINTS, BONES, None, SRC)
    longer = (replace(BONES[0], length_m=0.11), *BONES[1:])
    receipts = [
        solve_keypoint_ik(base).receipt_sha256,
        solve_keypoint_ik(replace(base, bone_constraints=longer)).receipt_sha256,
        solve_keypoint_ik(base, min_conf=0.3).receipt_sha256,
    ]
    flat = _payload_2d(pts, conf)
    # Sub-pixel intrinsic/extrinsic edits: same pixels, different declared camera.
    shifted_k = K_MAT + np.diag([0.5, 0.5, 0.0])
    shifted_ext = EXTRINSICS.copy()
    shifted_ext[1, 3] += 0.001
    receipts += [
        solve_keypoint_ik(flat).receipt_sha256,
        solve_keypoint_ik(
            replace(flat, camera_intrinsics_px=shifted_k)
        ).receipt_sha256,
        solve_keypoint_ik(
            replace(flat, camera_extrinsics=shifted_ext)
        ).receipt_sha256,
    ]
    assert len(set(receipts)) == len(receipts)


@pytest.mark.parametrize(
    "extrinsics", [None, np.eye(4), np.diag([1.0, 1.0, -1.0, 0.0])[:3]]
)
def test_2d_requires_a_proper_world_to_camera_transform(extrinsics) -> None:
    pts, conf = _synthetic_3d_fixture(frames=1)
    payload = replace(_payload_2d(pts, conf), camera_extrinsics=extrinsics)
    with pytest.raises(TopologyShapeContractError):
        solve_keypoint_ik(payload)


def test_pelvis_outside_world_volume_is_a_contract_error() -> None:
    pts, conf = _synthetic_3d_fixture(frames=1)
    payload = KeypointIkSolverInput(pts + 25.0, conf, JOINTS, BONES, None, SRC)
    with pytest.raises(TopologyShapeContractError):
        solve_keypoint_ik(payload)


def test_solve_keypoint_ik_meets_the_function_lines_budget_without_a_waiver() -> None:
    """The seam fits the repo architecture budget unaided.

    The changed-file architecture check measures every function in the file,
    so the seam must stay inside ``max_function_lines`` and carry no expiry
    waiver to reach green.
    """
    from scripts.ci import check_architecture_budget as mod
    from tests.scripts.wave10_quality.test_architecture_budget_dec31_removable import (
        _REPO_ROOT,
        _load_config,
        _rows_for,
    )

    rel = "src/motion_capture/reconstruct/wp2_ik_bone_solver.py"
    config = _load_config()
    assert _rows_for(config, rel, "solve_keypoint_ik", "function-lines") == []
    findings = mod.analyze_python_file(
        _REPO_ROOT / rel,
        max_function_lines=int(config["max_function_lines"]),
        max_parameters=int(config["max_parameters"]),
    )
    assert findings == []
