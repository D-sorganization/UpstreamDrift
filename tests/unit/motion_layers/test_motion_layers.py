"""Motion layers: thorax split, takes, contract and MuJoCo adapter (#18140)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_layers import (
    PRESETS,
    BodyTree,
    Constraint,
    CutError,
    MotionLayerReplay,
    SourceSwing,
    Take,
    clearance_lines,
    preset_take,
    recompose,
    recompose_poses,
    reject_kinematic_replay,
    schedule,
    split_at,
)

pytestmark = pytest.mark.unit

PARENTS = {
    "world": None,
    "pelvis": "world",
    "thorax": "pelvis",
    "head": "thorax",
    "lead_arm": "thorax",
    "club": "lead_arm",
    "trail_arm": "thorax",
}
MJCF = """<mujoco><worldbody><body name="pelvis">
<joint name="px" type="slide" axis="1 0 0"/><joint name="pr" axis="0 0 1"/><geom size=".1"/>
<body name="thorax" pos="0 0 .4"><joint name="sx" axis="1 0 0"/><joint name="sz" axis="0 0 1"/>
<geom size=".1"/>
<body name="head" pos="0 0 .3"><joint name="nk" axis="0 1 0"/><geom size=".1"/></body>
<body name="lead_arm" pos=".2 0 .1"><joint name="ls" axis="0 1 0"/><geom size=".05"/>
<body name="club" pos=".5 0 0"><joint name="lw" axis="0 1 1"/><geom size=".02" pos=".4 0 0"/>
<site name="a" pos=".1 0 0"/></body></body>
<body name="trail_arm" pos="-.2 0 .1"><joint name="rs" axis="0 1 0"/><geom size=".05"/>
<site name="b" pos=".8 0 0"/></body></body></body></worldbody>
<equality>{eq}</equality></mujoco>"""
GRIP = '<weld name="grip" site1="b" site2="a"/>'


def _tree(*constraints: Constraint, **extra: str) -> BodyTree:
    owners = {"px": "pelvis", "sx": "thorax", "nk": "head", "ls": "lead_arm"}
    owners |= {"lw": "club", "rs": "trail_arm"}
    return BodyTree({**PARENTS, **extra}, owners, constraints)


GRIP_WELD = Constraint("grip", "weld", ("club", "trail_arm"))


def test_thorax_split_keeps_the_grip_loop_distal_and_the_head_proximal() -> None:
    split = split_at(_tree(GRIP_WELD), "thorax", keep_proximal=("head",))
    assert split.distal_bodies == {"lead_arm", "club", "trail_arm"}
    assert split.distal_coordinates == {"ls", "lw", "rs"}


@pytest.mark.parametrize(
    ("cut", "constraint"),
    [
        ("lead_arm", GRIP_WELD),  # a cut inside the grip loop
        ("thorax", Constraint("tee", "contact", ("club", "world"))),
        ("pelvis", Constraint("couple", "joint", ("pelvis", "thorax"))),
    ],
)
def test_a_cut_crossed_by_a_constraint_is_rejected(
    cut: str, constraint: Constraint
) -> None:
    with pytest.raises(CutError, match=constraint.name):
        split_at(_tree(constraint), cut)


def test_a_free_club_must_be_carried_and_then_uses_the_pose_route() -> None:
    weld = Constraint("hold", "weld", ("free_club", "lead_arm"))
    tree = _tree(weld, free_club="world")
    with pytest.raises(CutError, match="hold"):
        split_at(tree, "thorax")
    split = split_at(tree, "thorax", carried=("free_club",))
    assert "free_club" in split.distal_bodies
    swing = SourceSwing(np.arange(2.0), np.zeros((2, 6)), tuple(tree.coordinates))
    with pytest.raises(CutError, match="world-frame"):
        recompose(swing, split, 0.0, 1.0)


@pytest.fixture
def rig():  # noqa: ANN201 - optional engine types
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.motion_layer_rig import MujocoRig

    names = ("px", "pr", "sx", "sz", "nk", "ls", "lw", "rs")
    rig = MujocoRig.from_xml(MJCF.format(eq=GRIP), names)
    t = np.linspace(0.0, 1.0, 41)
    q = np.stack([np.sin((i + 1) * t + 0.3 * i) for i in range(8)], axis=1)
    split = split_at(rig.tree(), "thorax", keep_proximal=("head",))
    return rig, SourceSwing(t, q, names), split


def test_identity_recomposition_reproduces_the_source(rig) -> None:
    _, swing, split = rig
    for i in (0, 7, 40):
        t = float(swing.times_s[i])
        np.testing.assert_array_equal(recompose(swing, split, t, t), swing.q[i])


def test_split_clocks_match_the_source_and_the_se3_oracle(rig) -> None:
    fk, swing, split = rig
    tp, td = float(swing.times_s[10]), float(swing.times_s[33])
    pivot, arms = fk.body_poses(swing.at(tp)), fk.body_poses(swing.at(td))
    replay = fk.body_poses(recompose(swing, split, tp, td))
    thorax_p, thorax_r = np.linalg.inv(pivot["thorax"]), np.linalg.inv(replay["thorax"])
    for body in ("pelvis", "thorax", "head"):
        np.testing.assert_allclose(replay[body], pivot[body], atol=1e-12)
    for body in split.distal_bodies:
        np.testing.assert_allclose(
            thorax_r @ replay[body],
            np.linalg.inv(arms["thorax"]) @ arms[body],
            atol=1e-12,
        )
        assert not np.allclose(thorax_p @ replay[body], thorax_p @ pivot[body])
    oracle = recompose_poses(pivot, arms, split)
    world = np.eye(4)
    world[:3, :3] = Rotation.from_rotvec([0.3, -0.8, 1.1]).as_matrix()
    world[:3, 3] = (1.0, -2.0, 0.5)
    moved = recompose_poses(
        {b: world @ g for b, g in pivot.items()},
        {b: world @ g for b, g in arms.items()},
        split,
    )
    for body, pose in replay.items():
        np.testing.assert_allclose(oracle[body], pose, atol=1e-12)
        np.testing.assert_allclose(moved[body], world @ pose, atol=1e-12)
    lengths = [
        np.linalg.norm(p["club"][:3, 3] - p["lead_arm"][:3, 3]) for p in (replay, arms)
    ]
    assert lengths[0] == pytest.approx(lengths[1], abs=1e-12)
    grip = [
        fk.grip_residual_m(q) for q in (recompose(swing, split, tp, td), swing.q[33])
    ]
    assert grip[0] == pytest.approx(grip[1], abs=1e-12)


def test_retimed_rotations_are_continuous(rig) -> None:
    fk, swing, split = rig
    clock = np.linspace(0.2, 0.9, 400)
    poses = [fk.body_poses(recompose(swing, split, 0.2, t))["club"] for t in clock]
    steps = [
        Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
        for a, b in zip(poses, poses[1:], strict=False)
    ]
    assert max(steps) < 0.05


def test_the_adapter_reads_couplings_and_refuses_unknown_constraints() -> None:
    pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.motion_layer_rig import MujocoRig

    couple = '<joint name="spine" joint1="sx" joint2="pr"/>'
    rig = MujocoRig.from_xml(MJCF.format(eq=GRIP + couple), ("px",))
    assert Constraint("spine", "joint", ("thorax", "pelvis")) in rig.tree().constraints
    with pytest.raises(CutError, match="spine"):
        split_at(rig.tree(), "pelvis")


def test_takes_hold_play_and_rewind_as_a_hard_cut() -> None:
    takes = [
        preset_take("arms", 0.4, 0.6, rate=0.1, freeze_s=0.4, hold_start_s=0.2),
        preset_take("pivot", 0.4, 0.6, rate=0.2, freeze_s=0.4, hold_end_s=0.1),
        Take("Both, arms late", (0.4, 0.6), (0.4, 0.5), play_s=1.0),
    ]
    frames = schedule(takes, fps=30)
    first = [f for f in frames if f.take == 0]
    assert {f.pivot_time_s for f in first} == {0.4}
    assert [f.arm_time_s for f in first[:7]] == [0.4] * 7
    assert first[-1].arm_time_s == pytest.approx(0.6)
    assert {f.arm_time_s for f in frames if f.take == 1} == {0.4}
    cuts = [i for i, f in enumerate(frames) if f.hard_cut]
    assert [frames[i].take for i in cuts] == [1, 2]
    assert frames[cuts[0] - 1].arm_time_s == pytest.approx(0.6)
    assert frames[cuts[0]].arm_time_s == 0.4
    with pytest.raises(ValueError, match="backwards"):
        Take("bad", (0.6, 0.4), (0.4, 0.4), play_s=1.0)
    assert "shoulder girdle" in PRESETS["arms"].help_text


def test_clearance_lines_never_claim_clear() -> None:
    unknown = " ".join(clearance_lines(None, None, None))
    assert unknown.count("not checked") == 4
    assert "clear" not in unknown.replace("clearance", "")
    seen = clearance_lines(-0.03, 0.12, 0.007)
    assert "WARNING" in seen[0] and "3.0 cm below" in seen[0]
    assert "12.0 cm" in seen[1]
    assert "WARNING" in seen[2] and "7.0 mm" in seen[2]


def test_replay_round_trip_is_flagged_and_rejected_by_dynamics(rig, tmp_path) -> None:
    from src.shared.python.motion_matching.same_input.bundle import InputBundle

    fk, swing, split = rig
    frames = schedule([preset_take("full", 0.0, 1.0, rate=1.0)], fps=10)
    replay = MotionLayerReplay.build(swing, split, frames, fk.grip_residual_m)
    path = tmp_path / "replay.npz"
    replay.save(path)
    manifest = MotionLayerReplay.load(path).manifest()
    assert manifest["schema"] == "motion-layers/v1"
    assert manifest["kinematic_replay"] is True
    assert manifest["layers"]["distal"] == sorted(split.distal_bodies)
    with pytest.raises(ValueError, match="[Kk]inematic replay"):
        InputBundle.load(path)
    with pytest.raises(ValueError, match="[Kk]inematic replay"):
        reject_kinematic_replay(manifest)
    zeros = np.zeros((1, 1))
    with pytest.raises(ValueError, match="[Kk]inematic replay"):
        InputBundle(
            b'{"coordinate_order": ["x"]}', ("x",), 0.1, zeros[0], zeros[0], zeros,
            np.zeros((2, 1)), np.zeros((2, 1)), "mujoco", manifest,
        )  # fmt: skip
