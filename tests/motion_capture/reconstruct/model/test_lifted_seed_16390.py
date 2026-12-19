"""WP-2 monocular lifted-3D IK seed contract (#16390)."""

from __future__ import annotations

import numpy as np
import pytest

from src.motion_capture.markerless_output_contract import OutputAuthorityError
from src.motion_capture.reconstruct.model.lifted_seed import (
    LiftedSeed,
    LiftedSeedError,
)
from src.motion_capture.reconstruct.skeleton import JOINT_NAMES
from src.motion_capture.weight_provenance import (
    WeightProvenance,
    WeightProvenanceError,
    audit_weight_provenance,
)

pytestmark = pytest.mark.unit

FPS = 60.0
LIFTER_UNITS_PER_M = 0.5  # a monocular lifter has no metric scale
_REST_M = {
    "mid_hip": (0.0, 0.0, 0.0),
    "neck": (0.0, 0.0, 0.55),
    "nose": (0.0, 0.08, 0.75),
    "left_shoulder": (0.18, 0.0, 0.52),
    "left_elbow": (0.20, 0.10, 0.25),
    "left_wrist": (0.18, 0.25, 0.05),
    "right_shoulder": (-0.18, 0.0, 0.52),
    "right_elbow": (-0.20, 0.10, 0.25),
    "right_wrist": (-0.18, 0.25, 0.05),
    "left_hip": (0.10, 0.0, 0.0),
    "left_knee": (0.12, 0.05, -0.45),
    "left_ankle": (0.12, 0.0, -0.88),
    "right_hip": (-0.10, 0.0, 0.0),
    "right_knee": (-0.12, 0.05, -0.45),
    "right_ankle": (-0.12, 0.0, -0.88),
}
_BONES = (
    ("mid_hip", "neck"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


def _rest() -> np.ndarray:
    return np.array([_REST_M[n] for n in JOINT_NAMES], dtype=np.float64)


def _true_m(frames: int = 4) -> np.ndarray:
    out = np.empty((frames, len(JOINT_NAMES), 3))
    for t in range(frames):
        a = 0.2 * t
        rot = np.array(
            [[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0, 0, 1]]
        )
        out[t] = _rest() @ rot.T
    return out


def _bone_lengths_m() -> dict[tuple[str, str], float]:
    rest = _rest()
    idx = {n: i for i, n in enumerate(JOINT_NAMES)}
    return {
        (a, b): float(np.linalg.norm(rest[idx[a]] - rest[idx[b]])) for a, b in _BONES
    }


def _lifter() -> WeightProvenance:
    return audit_weight_provenance(
        name="clean-lifter-synthetic-mujoco",
        url="https://example.org/weights/lifter.bin",
        license="Apache-2.0",
        sha256="a" * 64,
        commercial_use=True,
    )


def _seed(**kw: object) -> LiftedSeed:
    joints = _true_m() * LIFTER_UNITS_PER_M
    args: dict[str, object] = {
        "fps": FPS,
        "joint_names": JOINT_NAMES,
        "joints_rel": joints,
        "confidence": np.full(joints.shape[:2], 0.9),
        "lifter": _lifter(),
    }
    args.update(kw)
    return LiftedSeed(**args)  # type: ignore[arg-type]


def test_nominal_seed_recovers_metric_pose_and_keeps_wp2_badge() -> None:
    seed = _seed()
    scale = seed.metric_scale({**_bone_lengths_m(), ("left_wrist", "club_head"): 0.9})
    if abs(scale - 1.0 / LIFTER_UNITS_PER_M) > 1e-9:
        raise AssertionError(f"metric scale {scale}")
    if not np.allclose(seed.to_metres(_bone_lengths_m()), _true_m(), atol=1e-12):
        raise AssertionError("metric pose not recovered")
    if seed.provenance_tag != "model_scenario" or seed.authoritative:
        raise AssertionError("WP-2 seed must stay model_scenario, non-authoritative")


def test_fit_inputs_follow_model_landmark_order_and_never_invent() -> None:
    conf = np.full((4, len(JOINT_NAMES)), 0.9)
    conf[2, JOINT_NAMES.index("left_wrist")] = 0.0
    seed = _seed(confidence=conf)
    names = ("lw", "pelvis", "club_head")
    obs, w = seed.fit_inputs(
        names, _bone_lengths_m(), {"lw": "left_wrist", "pelvis": "mid_hip"}
    )
    if obs.shape != (4, 3, 3) or w.shape != (4, 3):
        raise AssertionError(f"shapes {obs.shape} {w.shape}")
    if not (np.isnan(obs[:, 2]).all() and (w[:, 2] == 0).all()):
        raise AssertionError("an unmapped landmark must stay NaN with weight 0")
    if not (np.isnan(obs[2, 0]).all() and w[2, 0] == 0):
        raise AssertionError("an unobserved joint must stay NaN with weight 0")
    lw = _true_m()[1, JOINT_NAMES.index("left_wrist")]
    if not np.allclose(obs[1, 0], lw, atol=1e-12) or w[1, 0] != pytest.approx(0.9):
        raise AssertionError("observed joint must map onto its landmark")


@pytest.mark.parametrize(
    ("tag", "authoritative"),
    [("observed", False), ("derived", False), ("model_scenario", True)],
)
def test_rejects_authority_escalation(tag: str, authoritative: bool) -> None:
    with pytest.raises(OutputAuthorityError):
        _seed(provenance_tag=tag, authoritative=authoritative)


def test_rejects_forbidden_or_unaudited_lifter_weights() -> None:
    forged = WeightProvenance(
        name="motionbert-h36m-finetune",
        url="https://example.org/mb.bin",
        license="apache-2.0",
        sha256="b" * 64,
        commercial_use=True,
    )
    with pytest.raises(WeightProvenanceError):
        _seed(lifter=forged)
    with pytest.raises(LiftedSeedError):
        _seed(lifter={"name": "clean"})


def test_rejects_non_root_relative_and_orphaned_frames() -> None:
    shifted = _true_m() * LIFTER_UNITS_PER_M + np.array([0.0, 0.0, 0.3])
    with pytest.raises(LiftedSeedError, match="root-relative"):
        _seed(joints_rel=shifted)
    conf = np.full((4, len(JOINT_NAMES)), 0.9)
    conf[1, JOINT_NAMES.index("mid_hip")] = 0.0
    with pytest.raises(LiftedSeedError, match="root"):
        _seed(confidence=conf)


def test_rejects_non_finite_observed_but_allows_nan_unobserved() -> None:
    joints = _true_m() * LIFTER_UNITS_PER_M
    joints[0, 5, 1] = np.nan
    with pytest.raises(LiftedSeedError, match="finite"):
        _seed(joints_rel=joints)
    conf = np.full((4, len(JOINT_NAMES)), 0.9)
    conf[0, 5] = 0.0
    seed = _seed(joints_rel=joints, confidence=conf)
    if not seed.observed[1, 5] or seed.observed[0, 5]:
        raise AssertionError("observed mask must follow confidence")


@pytest.mark.parametrize(
    "bad",
    [
        {"fps": True},
        {"fps": float("nan")},
        {"fps": -60.0},
        {"joints_rel": np.ones((4, len(JOINT_NAMES), 3), dtype=bool)},
        {"joints_rel": (_true_m() * LIFTER_UNITS_PER_M)[..., :2].copy()},
        {"confidence": np.full((4, len(JOINT_NAMES)), 1.5)},
        {"confidence": np.full((4, len(JOINT_NAMES)), np.nan)},
        {"joint_names": JOINT_NAMES[1:] + ("neck",)},
        {"joint_names": JOINT_NAMES[:-1] + ("neck",)},
        {"joints_rel": (_true_m() * LIFTER_UNITS_PER_M).tolist()},
        {
            "joints_rel": np.zeros((0, len(JOINT_NAMES), 3)),
            "confidence": np.zeros((0, len(JOINT_NAMES))),
        },
        {"confidence": np.full((3, len(JOINT_NAMES)), 0.9)},
        {"joint_names": tuple(n.replace("mid_hip", "pelvis") for n in JOINT_NAMES)},
    ],
)
def test_rejects_malformed_inputs(bad: dict[str, object]) -> None:
    with pytest.raises(LiftedSeedError):
        _seed(**bad)


def test_metric_scale_fails_closed_on_thin_or_inconsistent_bones() -> None:
    seed = _seed()
    bones = _bone_lengths_m()
    with pytest.raises(LiftedSeedError, match="bones"):
        seed.metric_scale(dict(list(bones.items())[:2]))
    skewed = dict(bones)
    for key in list(skewed)[:4]:
        skewed[key] *= 2.0
    with pytest.raises(LiftedSeedError, match="proportions"):
        seed.metric_scale(skewed)
    with pytest.raises(LiftedSeedError, match="reference"):
        seed.metric_scale({**bones, ("mid_hip", "neck"): 0.0})
    with pytest.raises(LiftedSeedError, match="reference"):
        seed.metric_scale({**bones, ("mid_hip", "neck"): True})


def test_seed_copies_inputs_and_is_read_only() -> None:
    joints = _true_m() * LIFTER_UNITS_PER_M
    snap = joints.copy()
    seed = _seed(joints_rel=joints)
    joints[0, 1, 0] = 99.0
    if seed.joints_rel[0, 1, 0] == 99.0 or not np.array_equal(
        snap[0, 1], seed.joints_rel[0, 1]
    ):
        raise AssertionError("seed must copy caller arrays")
    with pytest.raises(ValueError):
        seed.joints_rel[0, 0, 0] = 1.0


def test_unobserved_values_are_discarded_and_degenerate_bones_fail_closed() -> None:
    joints = _true_m() * LIFTER_UNITS_PER_M
    conf = np.full((4, len(JOINT_NAMES)), 0.9)
    wrist = JOINT_NAMES.index("left_wrist")
    joints[3, wrist] = (7.0, 7.0, 7.0)
    conf[3, wrist] = 0.0
    seed = _seed(joints_rel=joints, confidence=conf)
    if not np.isnan(seed.joints_rel[3, wrist]).all():
        raise AssertionError("a value under zero confidence must not survive")
    joints = _true_m() * LIFTER_UNITS_PER_M
    joints[:, JOINT_NAMES.index("left_elbow")] = joints[
        :, JOINT_NAMES.index("left_shoulder")
    ]
    with pytest.raises(LiftedSeedError, match="degenerate"):
        _seed(joints_rel=joints).metric_scale(_bone_lengths_m())
