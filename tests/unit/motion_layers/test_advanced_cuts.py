"""Synthetic closure, translation and residual checks for Motion Layers (#18142)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from src.shared.python import motion_layers as ml

pytestmark = pytest.mark.unit

PARENTS = {
    "world": None,
    "pelvis": "world",
    "foot": "pelvis",
    "lumbar": "pelvis",
    "chest": "lumbar",
    "head": "chest",
    "left": "chest",
    "forearm": "left",
    "club": "forearm",
    "right": "chest",
    "lower": "right",
    "hand": "lower",
}
# Deliberately different from the tree order and from XYZ.
OWNERS = {
    "LSInputX": "left",
    "TranslationInputZ": "pelvis",
    "lumbar_flexion": "lumbar",
    "thoracic_flexion": "chest",
    "NeckInputX": "head",
    "LEInput": "forearm",
    "LWInputX": "club",
    "RSInputX": "right",
    "REInput": "lower",
    "RWInputX": "hand",
    "TranslationInputX": "pelvis",
    "TranslationInputY": "pelvis",
}
GRIP = ml.Constraint("native_grip", "weld", ("hand", "club"))
COUPLINGS = tuple(
    ml.Constraint(f"coupling_thoracic_{axis}", "joint", ("chest", "lumbar"))
    for axis in ("flexion", "lateral_bending", "axial_rotation")
)
TREE = ml.BodyTree(PARENTS, OWNERS, (GRIP, *COUPLINGS))
SWING = ml.SourceSwing(
    np.array([0.0, 1.0]),
    np.array(
        [
            np.zeros(len(OWNERS)),
            [0.1, 0.2, 0.3, 0.3, 0.5, 0.6, 0.7, 0.1, 0.6, 0.7, 1.1, 1.2],
        ]
    ),
    tuple(OWNERS),
)
FRAMES = ml.schedule([ml.preset_take("arms", 0, 1, rate=1, freeze_s=0)], fps=2)


class Rig:
    """Minimal deterministic FK and site gap, independent of any physics engine."""

    coordinate_order = tuple(OWNERS)

    def __init__(self, tree: ml.BodyTree = TREE) -> None:
        self.topology = tree

    def tree(self) -> ml.BodyTree:
        return self.topology

    def grip_residual_m(self, q: np.ndarray) -> float:
        return float(abs(q[[0, 5, 6]].sum() - q[7:10].sum()) * 0.02)

    def body_poses(self, q: np.ndarray) -> dict[str, np.ndarray]:
        poses = {name: np.eye(4) for name in PARENTS}
        turn = q[3]
        c, s = np.cos(turn), np.sin(turn)
        for name, pose in poses.items():
            if name != "world":
                pose[:3, 3] = q[[10, 11, 1]]
            if name not in ("world", "pelvis", "foot", "lumbar"):
                pose[:2, :2] = [[c, -s], [s, c]]
                pose[:3, 3] += [0.3, q[2], 0.5]
        return poses


def test_all_three_lumbar_couplings_are_reported_together() -> None:
    with pytest.raises(ml.CutError) as exc:
        ml.split_at(TREE, "lumbar")
    assert exc.value.crossings == COUPLINGS
    for link in COUPLINGS:
        assert link.name in str(exc.value)
    with pytest.raises(ml.CutError, match="coupling_thoracic_axial_rotation"):
        ml.MotionLayerReplay.build_golfer(SWING, FRAMES, Rig(), cut="lumbar")


def test_clean_lumbar_cut_moves_head_and_chest_but_keeps_legs_proximal() -> None:
    rig = Rig(replace(TREE, constraints=(GRIP,)))
    replay = ml.MotionLayerReplay.build_golfer(SWING, FRAMES, rig, cut="lumbar")
    assert set(replay.layers["distal"]) == set(PARENTS) - {
        "world",
        "foot",
        "pelvis",
        "lumbar",
    }
    assert replay.arrays["q"][-1, 2] == 0
    assert replay.arrays["q"][-1, 3] == SWING.q[-1, 3]


@pytest.mark.parametrize(
    ("cut", "distal"),
    [
        ("left_shoulder", {"left", "forearm", "club"}),
        ("left_elbow", {"forearm", "club"}),
        ("left_wrist", {"club"}),
        ("right_shoulder", {"right", "lower", "hand"}),
        ("right_elbow", {"lower", "hand"}),
        ("right_wrist", {"hand"}),
    ],
)
def test_each_arm_cut_requires_explicit_grip_release(cut, distal, tmp_path) -> None:
    with pytest.raises(ml.CutError, match="native_grip"):
        ml.MotionLayerReplay.build_golfer(SWING, FRAMES, Rig(), cut=cut)
    replay = ml.MotionLayerReplay.build_golfer(
        SWING, FRAMES, Rig(), cut=cut, release_grip=True
    )
    path = tmp_path / "released.npz"
    replay.save(path)
    loaded = ml.MotionLayerReplay.load(path)
    assert set(loaded.layers["distal"]) == distal
    assert loaded.layers["cut"] == cut
    assert loaded.layers["grip"] == "grip released"
    assert loaded.arrays["grip_residual_m"][-1] > ml.GRIP_LIMIT_M
    assert loaded.layers["released_constraint"] == {
        "name": "native_grip",
        "kind": "weld",
        "bodies": ["hand", "club"],
    }
    for index, row in enumerate(loaded.arrays["q"]):
        expected = [
            SWING.at(index / 2)[i] if b in distal else 0
            for i, b in enumerate(OWNERS.values())
        ]
        np.testing.assert_allclose(row, expected)
        gap = Rig().grip_residual_m(row)
        assert loaded.arrays["grip_residual_m"][index] == pytest.approx(gap)
        line = loaded.grip_line(index)
        assert "grip released" in line and "native_grip" in line
        assert f"{gap * 1000:.1f} mm" in line and "IK not run" in line
    with pytest.raises(ValueError, match="Kinematic replay"):
        ml.reject_kinematic_replay(loaded.manifest())


@pytest.mark.parametrize("kind", ["weld", "joint", "contact", "connect"])
def test_release_does_not_waive_another_crossing(kind: str) -> None:
    other = ml.Constraint("other", kind, ("club", "world"))
    rig = Rig(replace(TREE, constraints=(GRIP, other)))
    with pytest.raises(ml.CutError, match="other"):
        ml.MotionLayerReplay.build_golfer(
            SWING, FRAMES, rig, cut="left_wrist", release_grip=True
        )


@pytest.mark.parametrize(
    "links",
    [
        (),
        (GRIP, GRIP),
        (replace(GRIP, kind="joint"),),
        (replace(GRIP, bodies=("club", "foot")),),
    ],
)
def test_release_requires_one_identified_crossing_grip_weld(links) -> None:
    rig = Rig(replace(TREE, constraints=links))
    with pytest.raises(ml.CutError, match="native_grip"):
        ml.MotionLayerReplay.build_golfer(
            SWING, FRAMES, rig, cut="left_wrist", release_grip=True
        )


@pytest.mark.parametrize("cut", ["knee", "thorax", "lumbar"])
def test_unsupported_or_unrelated_release_is_refused(cut: str) -> None:
    with pytest.raises(ml.CutError):
        ml.MotionLayerReplay.build_golfer(
            SWING, FRAMES, Rig(), cut=cut, release_grip=True
        )


def test_hold_declared_point_preserves_turn_and_relative_poses(tmp_path) -> None:
    pytest.importorskip("matplotlib")  # pose_interchange imports plot diagnostics
    frames = ml.schedule([ml.preset_take("pivot", 0, 1, rate=1, freeze_s=0)], fps=2)
    origin = (0.12, -0.08, 0.03)
    hold = ml.ThoraxHold(freeze_s=0.25, origin_local_m=origin)
    target = Rig().body_poses(SWING.at(0.25))["chest"] @ [*origin, 1]
    source = SWING.q.copy()
    replay = ml.MotionLayerReplay.build_golfer(
        SWING, frames, Rig(), cut="thorax", hold=hold
    )
    path = tmp_path / "held.npz"
    replay.save(path)
    held = ml.MotionLayerReplay.load(path)
    assert held.layers["thorax_hold"]["origin_local_m"] == list(origin)
    assert held.layers["thorax_hold"]["freeze_s"] == 0.25
    np.testing.assert_allclose(held.layers["thorax_hold"]["target_world_m"], target[:3])
    assert "head" not in held.layers["distal"]
    split = ml.split_at(TREE, "chest", keep_proximal=("head",))
    for frame, row in zip(frames, held.arrays["q"], strict=True):
        raw = ml.recompose(SWING, split, frame.pivot_time_s, frame.arm_time_s)
        before, after = Rig().body_poses(raw), Rig().body_poses(row)
        np.testing.assert_allclose(after["chest"] @ [*origin, 1], target, atol=1e-12)
        delta = (target - before["chest"] @ [*origin, 1])[:3]
        for name, pose in after.items():
            np.testing.assert_array_equal(pose[:3, :3], before[name][:3, :3])
            shift = 0 if name == "world" else delta
            np.testing.assert_allclose(
                pose[:3, 3], before[name][:3, 3] + shift, atol=1e-12
            )
        np.testing.assert_array_equal(row[[0, *range(2, 10)]], raw[[0, *range(2, 10)]])
    np.testing.assert_array_equal(SWING.q, source)


@pytest.mark.parametrize("kind", ["weld", "contact"])
def test_hold_cannot_drag_a_world_attachment(kind: str) -> None:
    planted = ml.Constraint("planted", kind, ("foot", "world"))
    rig = Rig(replace(TREE, constraints=(*TREE.constraints, planted)))
    with pytest.raises(ml.CutError, match="planted"):
        ml.MotionLayerReplay.build_golfer(
            SWING,
            FRAMES,
            rig,
            cut="thorax",
            hold=ml.ThoraxHold(freeze_s=0.0, origin_local_m=(0, 0, 0)),
        )


@pytest.mark.parametrize(
    "origin", [(0, 0), (0, np.nan, 0), (0, np.inf, 0), (0, True, 0), (10**400, 0, 0)]
)
def test_invalid_thorax_origin_fails_closed(origin) -> None:
    with pytest.raises(ValueError, match="origin"):
        ml.ThoraxHold(freeze_s=0, origin_local_m=origin)


def test_invalid_release_and_unknown_cut_never_fall_back_to_thorax() -> None:
    with pytest.raises(ml.CutError, match="knee"):
        ml.MotionLayerReplay.build_golfer(SWING, FRAMES, Rig(), cut="knee")
    with pytest.raises(TypeError, match="release_grip"):
        ml.MotionLayerReplay.build_golfer(
            SWING,
            FRAMES,
            Rig(),
            cut="left_wrist",
            release_grip="false",  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("gap", [-0.001, np.inf, np.nan, False])
def test_invalid_gap_is_never_reported_as_closed(gap: float) -> None:
    class BadRig(Rig):
        def grip_residual_m(self, q: np.ndarray) -> float:
            return gap

    with pytest.raises(ValueError, match="grip_residual_m"):
        ml.MotionLayerReplay.build_golfer(
            SWING, FRAMES, BadRig(), cut="right_elbow", release_grip=True
        )


def test_hold_fails_if_fk_does_not_apply_a_common_translation() -> None:
    pytest.importorskip("matplotlib")  # pose_interchange imports plot diagnostics

    class BadRig(Rig):
        def body_poses(self, q: np.ndarray) -> dict[str, np.ndarray]:
            poses = super().body_poses(q)
            poses["foot"][:3, 3] = 0
            return poses

    with pytest.raises(ml.CutError, match="translation"):
        ml.MotionLayerReplay.build_golfer(
            SWING,
            FRAMES,
            BadRig(),
            cut="thorax",
            hold=ml.ThoraxHold(freeze_s=1, origin_local_m=(0, 0, 0)),
        )


def test_native_grip_is_measured_from_kinematics_even_after_another_weld(
    monkeypatch,
) -> None:
    mujoco = pytest.importorskip("mujoco")
    from src.engines.physics_engines.mujoco.python.motion_layer_rig import MujocoRig

    xml = """<mujoco><worldbody>
    <body name="club"><joint name="LWInputX" type="slide" axis="1 0 0"/>
    <geom size=".1"/><site name="club_grip"/></body>
    <body name="hand"><joint name="RWInputX" type="slide" axis="1 0 0"/>
    <geom size=".1"/><site name="hand_grip"/></body>
    <site name="other2" pos="0 0 .2"/>
    </worldbody><equality>
    <weld name="unrelated" site1="hand_grip" site2="other2"/>
    <weld name="native_grip" site1="club_grip" site2="hand_grip"/>
    </equality></mujoco>"""
    order = ("RWInputX", "LWInputX")
    rig = MujocoRig.from_xml(xml, order)

    def no_dynamics(*args):
        pytest.fail("motion layers must not run dynamics to measure the site gap")

    monkeypatch.setattr(mujoco, "mj_forward", no_dynamics)
    swing = ml.SourceSwing(np.arange(2.0), np.array([[0, 0], [1, 0.012]]), order)
    replay = ml.MotionLayerReplay.build_golfer(
        swing, FRAMES, rig, cut="left_wrist", release_grip=True
    )
    np.testing.assert_allclose(replay.arrays["grip_residual_m"], [0, 0.006, 0.012])
    assert replay.manifest()["diagnostics"]["grip_flagged_frames"] == [1, 2]


def test_named_cuts_reject_wrong_side_or_ambiguous_source_order() -> None:
    crossed = Rig(replace(TREE, coordinates={**OWNERS, "LSInputX": "right"}))
    with pytest.raises(ml.CutError, match="wrist"):
        ml.MotionLayerReplay.build_golfer(
            SWING, FRAMES, crossed, cut="left_shoulder", release_grip=True
        )
    wrong = replace(SWING, coordinate_order=tuple(reversed(SWING.coordinate_order)))
    with pytest.raises(ml.CutError, match="coordinate"):
        ml.MotionLayerReplay.build_golfer(wrong, FRAMES, Rig(), cut="thorax")


@pytest.mark.parametrize("cut", ["thorax", "lumbar"])
def test_named_replay_cannot_use_an_unrelated_weld_as_the_grip(cut: str) -> None:
    shoe = ml.Constraint("shoe", "weld", ("pelvis", "foot"))
    with pytest.raises(ml.CutError, match="native_grip"):
        ml.MotionLayerReplay.build_golfer(
            SWING, FRAMES, Rig(replace(TREE, constraints=(shoe,))), cut=cut
        )


@pytest.mark.parametrize(
    "damage", ["missing", "same_body", "wrong_cut", "invalid_body", "invalid_distal"]
)
def test_arm_replay_cannot_lose_its_release_on_load(tmp_path, damage: str) -> None:
    import json

    replay = ml.MotionLayerReplay.build_golfer(
        SWING, FRAMES, Rig(), cut="right_wrist", release_grip=True
    )
    manifest = replay.manifest()
    layers = manifest["layers"]
    if damage == "missing":
        del layers["released_constraint"]
    elif damage == "same_body":
        layers["released_constraint"]["bodies"] = ["hand", "hand"]
    elif damage == "invalid_body":
        layers["released_constraint"]["bodies"] = ["hand", None]
    elif damage == "invalid_distal":
        layers["distal"] = "hand"
    else:
        layers["cut"] = "lumbar"
    assert replay.layers["released_constraint"]["bodies"] == ["hand", "club"]
    path = tmp_path / "broken.npz"
    np.savez_compressed(
        path, allow_pickle=False, manifest=json.dumps(manifest), **replay.arrays
    )
    with pytest.raises(ValueError, match="release"):
        ml.MotionLayerReplay.load(path)


def test_hold_cannot_bypass_a_joint_constraint_on_the_root() -> None:
    fixed = ml.Constraint("locked_x", "joint", ("pelvis", "pelvis"))
    rig = Rig(replace(TREE, constraints=(*TREE.constraints, fixed)))
    with pytest.raises(ml.CutError, match="locked_x"):
        ml.MotionLayerReplay.build_golfer(
            SWING,
            FRAMES,
            rig,
            cut="thorax",
            hold=ml.ThoraxHold(freeze_s=1, origin_local_m=(0, 0, 0)),
        )


def test_hold_refuses_other_cuts_and_invalid_freeze_times() -> None:
    with pytest.raises(ValueError, match="freeze_s"):
        ml.ThoraxHold(freeze_s=np.nan, origin_local_m=(0, 0, 0))
    hold = ml.ThoraxHold(freeze_s=1.1, origin_local_m=(0, 0, 0))
    with pytest.raises(ValueError, match="outside"):
        ml.MotionLayerReplay.build_golfer(SWING, FRAMES, Rig(), cut="thorax", hold=hold)
    with pytest.raises(ml.CutError, match="thorax"):
        ml.MotionLayerReplay.build_golfer(
            SWING, FRAMES, Rig(), cut="right_wrist", release_grip=True, hold=hold
        )


def test_named_thorax_preserves_default_replay_and_warning() -> None:
    split = ml.split_at(TREE, "chest", keep_proximal=("head",))
    old = ml.MotionLayerReplay.build(SWING, split, FRAMES, Rig().grip_residual_m)
    new = ml.MotionLayerReplay.build_golfer(SWING, FRAMES, Rig(), cut="thorax")
    for key, value in old.arrays.items():
        np.testing.assert_array_equal(new.arrays[key], value)
    assert new.grip_line(0) == ml.clearance_lines(None, None, 0.0)[2]
    assert "released_constraint" not in new.layers


@pytest.mark.parametrize(
    ("cut", "owners", "message"),
    [
        ("thorax", {"NeckInputX": "foot"}, "head"),
        ("lumbar", {"lumbar_flexion": "pelvis"}, "lumbar"),
        ("left_elbow", {"LEInput": "world"}, "root"),
        ("thorax", {"TranslationInputY": "foot"}, "translation"),
        ("thorax", {f"TranslationInput{a}": "lumbar" for a in "XYZ"}, "root"),
    ],
)
def test_named_replay_requires_the_declared_topology(cut, owners, message) -> None:
    rig = Rig(replace(TREE, coordinates={**OWNERS, **owners}))
    with pytest.raises(ml.CutError, match=message):
        ml.MotionLayerReplay.build_golfer(
            SWING,
            FRAMES,
            rig,
            cut=cut,
            hold=ml.ThoraxHold(0, (0, 0, 0)) if cut == "thorax" else None,
        )


@pytest.mark.parametrize("time", [False, 10**400, np.array([0.1])])
def test_invalid_freeze_scalar(time) -> None:
    with pytest.raises(ValueError, match="freeze_s"):
        ml.ThoraxHold(time, (0, 0, 0))


def test_hold_rejects_unrepresentable_world_point() -> None:
    pytest.importorskip("matplotlib")  # pose_interchange imports plot diagnostics
    largest = np.finfo(float).max
    hold = ml.ThoraxHold(1, (largest, largest, 0))
    with pytest.raises(ml.CutError, match="finite"):
        ml.MotionLayerReplay.build_golfer(SWING, FRAMES, Rig(), cut="thorax", hold=hold)
