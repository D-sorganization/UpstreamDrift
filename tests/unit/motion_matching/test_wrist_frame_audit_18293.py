"""Wrist and forearm frame audit across the matching routes (#18293).

Known poses are set on the compiled model and read back through the grip fit
and the anatomical read-out. Two further groups pin what the audit found: why
fits have reported impossible wrist extension, and which models carry forearm
roll on a wrist axis. ``docs/motion_pipeline/wrist_frame_map.md`` is the map.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.anatomical_angles import full_body_v1 as fb
from src.shared.python.anatomical_angles.wrist import reconstruct_wrist_rotation
from src.shared.python.motion_matching import grip_fit
from src.shared.python.motion_matching.range_of_motion import (
    HUMAN_RANGES_DEG,
    violations,
)

mujoco = pytest.importorskip("mujoco")

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "docs/development/full_body_models"
NATIVE = (
    ROOT / "docs/development/simscape_tour_matching/native_evidence"
    "/native_geometry_spec_9967.json"
)
SPECS = ("full_body_spec_anthro_driver", "full_body_spec_anthro_iron7")
ROUND_TRIP_DEG = 1.0
#: (forearm roll, wrist X, wrist Y) coordinate values in degrees.
POSES_DEG = (
    (0.0, 0.0, 0.0),
    (60.0, 0.0, 0.0),
    (0.0, 25.0, 0.0),
    (0.0, 0.0, 50.0),
    (-70.0, 30.0, -45.0),
    (45.0, -35.0, 60.0),
)


@cache
def _load(name: str) -> tuple[dict[str, Any], Any]:
    """The spec document and its compiled kinematics."""
    from src.engines.physics_engines.mujoco.python.full_body_ik import (
        FullBodyMarkerKinematics,
    )
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )

    raw = (MODELS / f"{name}.json").read_bytes()
    document = json.loads(raw)
    markers = {
        label: (a["body"], a["offset_m"])
        for label, a in document["marker_attachments"].items()
        if a.get("offset_m") is not None and np.isfinite(a["offset_m"]).all()
    }
    return document, FullBodyMarkerKinematics(NativeMujocoFullBodyModel(raw), markers)


def _coordinates(side: str) -> tuple[str, str, str]:
    chain = fb.side_chain(side)
    return chain.forearm_axial, chain.wrist_x, chain.wrist_y


def _rotations(kinematics: Any, q_deg: dict[str, float]) -> dict[str, np.ndarray]:
    """World rotation of every jointed body, by full and by short name.

    ``body_poses`` returns the spec's body frames. The compiled MuJoCo bodies
    sit in the joint follower frame instead, so their raw ``xmat`` differs by
    the constant ``child_to_follower`` rotation.
    """
    adapter = kinematics.adapter
    q = [np.radians(q_deg.get(name, 0.0)) for name in adapter.coordinate_order]
    poses = kinematics.body_poses(np.array(q), list(adapter.body_frames))
    out = {name: rotation for name, (rotation, _) in poses.items()}
    return {n.rsplit("/", 1)[-1]: r for n, r in out.items()} | out


def _joint(document: dict[str, Any], coordinate: str) -> dict[str, Any]:
    """The document joint that owns ``coordinate``."""
    return next(
        j
        for j in document["joints"]
        if coordinate in {p.get("coordinate") for p in j["primitives"]}
    )


def _relative(name: str, side: str) -> tuple[np.ndarray, np.ndarray]:
    """Proximal forearm to wrist follower rotations of every pose, and the base."""
    document, model = _load(name)
    joint = _joint(document, f"{side}WInputX")
    follower = np.asarray(joint["child_to_follower"], float)[:3, :3]
    proximal = _joint(document, f"{side}FInput")["parent"]
    stack = []
    for pose in POSES_DEG:
        r = _rotations(model, dict(zip(_coordinates(side), pose, strict=True)))
        stack.append(r[proximal].T @ r[joint["child"]] @ follower)
    return np.stack(stack), np.asarray(joint["parent_to_base"], float)[:3, :3]


# --- known poses round-trip ---------------------------------------------------


@pytest.mark.parametrize("side", ["L", "R"])
@pytest.mark.parametrize("name", SPECS)
def test_grip_fit_reads_back_the_model_coordinates(name: str, side: str) -> None:
    relative, base = _relative(name, side)
    angles = np.degrees(grip_fit.wrist_angles(relative, base))
    np.testing.assert_allclose(angles, POSES_DEG, atol=ROUND_TRIP_DEG)
    rebuilt = grip_fit.wrist_rotation(np.radians(POSES_DEG), base)
    np.testing.assert_allclose(rebuilt, relative, atol=1e-6)


def test_a_wrist_base_with_any_other_forearm_axis_is_still_rejected() -> None:
    with pytest.raises(ValueError, match="forearm axis"):
        grip_fit.wrist_angles(np.eye(3)[None], np.eye(3))


@pytest.mark.parametrize("side", ["L", "R"])
def test_readout_senses_are_the_negated_coordinates_on_both_sides(side: str) -> None:
    """Positive coordinates are supination, radial deviation and extension."""
    _, model = _load(SPECS[0])
    neutral = _rotations(model, {})
    calibration = fb.calibrate_neutral(
        side, neutral, pelvis_rotation=neutral["LowerTorso"]
    )
    for pose in POSES_DEG:
        q = dict(zip(_coordinates(side), pose, strict=True))
        posed = {k: v[None] for k, v in _rotations(model, q).items()}
        out = fb.full_body_v1_wrist_forearm(calibration, posed, receipt_path="r.json")
        assert out.forearm.pronation_deg[0] == pytest.approx(-pose[0], abs=1e-6)
        if 0.0 in pose[1:]:  # one wrist axis at a time: no order dependence
            assert out.wrist.ulnar_deviation_deg[0] == pytest.approx(-pose[1], abs=1e-6)
            assert out.wrist.flexion_deg[0] == pytest.approx(-pose[2], abs=1e-6)
        radius = calibration.frame(
            posed[calibration.chain.forearm_body], calibration.forearm_wrist, "radius"
        ).rotation_world
        hand = calibration.frame(
            posed[calibration.chain.hand], calibration.hand_wrist, "hand"
        ).rotation_world
        np.testing.assert_allclose(
            reconstruct_wrist_rotation(out.wrist),
            np.swapaxes(radius, 1, 2) @ hand,
            atol=1e-9,
        )


# --- why fits report impossible wrist extension -------------------------------


def _human_swing(side: str) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """A smooth in-range (roll, X, Y) series in degrees, and its ranges."""
    t = np.linspace(0.0, 1.0, 40)
    swing = np.stack(
        [60 * np.sin(np.pi * t), 18 * np.cos(2 * np.pi * t), 45 * np.sin(5 * t)], axis=1
    )
    ranges = [HUMAN_RANGES_DEG[name] for name in _coordinates(side)]
    assert grip_fit.excess_deg(swing, ranges).max() == 0.0
    return swing, ranges


@pytest.mark.parametrize("side", ["L", "R"])
def test_a_wrong_grip_constant_alone_reads_as_impossible_extension(side: str) -> None:
    """The hand orientation is right in every frame; only the constant is not."""
    _, base = _relative(SPECS[0], side)
    swing, ranges = _human_swing(side)
    truth = grip_fit.wrist_rotation(np.radians(swing), base)
    observed = truth @ grip_fit.grip_rotation([20.0, -35.0, 60.0])

    fit = grip_fit.fit_grip_rotation(observed, base, ranges, grid_step_deg=30.0)

    extension = fit.angles_before_deg[:, 2]
    assert extension.max() > ranges[2][1] + 15.0
    assert max(fit.max_excess_after_deg) < 1.0


def test_the_far_euler_branch_reads_as_impossible_extension() -> None:
    """``(p + 180, 180 - x, y + 180)`` is the same hand pose as ``(p, x, y)``."""
    _, base = _relative(SPECS[0], "L")
    near = np.array([[10.0, 20.0, 30.0]])
    far = np.array([[190.0, 160.0, 210.0]])
    same = [grip_fit.wrist_rotation(np.radians(q), base) for q in (near, far)]
    np.testing.assert_allclose(same[0], same[1], atol=1e-12)
    names = _coordinates("L")
    assert violations(np.radians(near), names) == {}
    assert set(violations(np.radians(far), names)) == set(names)
    # Decomposing the rotation, not trusting the stored coordinates, removes it.
    np.testing.assert_allclose(
        np.degrees(grip_fit.wrist_angles(same[1], base)), near, atol=1e-9
    )


# --- which wrist axes carry forearm roll --------------------------------------


def _document_roll_axes(document: dict[str, Any]) -> set[str]:
    """Wrist coordinates whose zero-pose axis is the forearm axis (link z)."""
    found = set()
    for side in ("L", "R"):
        joint = _joint(document, f"{side}WInputX")
        base = np.asarray(joint["parent_to_base"], float)[:3, :3]
        for primitive in joint["primitives"]:
            axis = base[:, "xyz".index(primitive["primitive"][-1])]
            if abs(axis[2]) > 0.99:
                found.add(primitive["coordinate"])
    return found


def _mjcf_roll_axes(xml: str) -> set[str]:
    """Wrist hinges parallel to the forearm link they hang from."""
    model = mujoco.MjModel.from_xml_string(xml)
    found = set()
    for j in range(model.njnt):
        name = model.joint(j).name
        if not name.startswith(("left_wrist", "right_wrist")):
            continue
        link = model.body_pos[model.jnt_bodyid[j]]
        if abs(model.jnt_axis[j] @ link) / np.linalg.norm(link) > 0.99:
            found.add(name)
    return found


def _markerless_roll_axes() -> set[str]:
    """Wrist DOFs of the reconstruction golfer that turn about the forearm."""
    from src.motion_capture.reconstruct.model.golfer import golfer_model

    model = golfer_model()
    zero = np.zeros((1, model.n_dof))
    positions, frames = (a[0] for a in model.forward_frames(zero))
    found = set()
    for column, name in enumerate(model.dof_names):
        joint = name.split(".")[0]
        if not joint.endswith("_wrist"):
            continue
        i = model.index[joint]
        link = positions[i] - positions[model.index[joint.replace("wrist", "elbow")]]
        q = zero.copy()
        q[0, column] = 0.1
        turn = Rotation.from_matrix(model.frames(q)[0, i] @ frames[i].T).as_rotvec()
        if abs(turn @ link) / (0.1 * np.linalg.norm(link)) > 0.99:
            found.add(name)
    return found


def test_current_golfer_keeps_roll_on_the_forearm() -> None:
    for name in SPECS:
        assert _document_roll_axes(_load(name)[0]) == set()


def test_known_models_with_forearm_roll_on_a_wrist_axis() -> None:
    """Pins the audit: a change here must update the map (#18293).

    These models have no anatomical deviation (or flexion) on that axis, so
    their wrist channels must not be compared with the current golfer's.
    """
    from src.engines.physics_engines.mujoco import golf_swing_models_xml as legacy

    native = json.loads(NATIVE.read_text(encoding="utf-8"))
    assert _document_roll_axes(native) == {"LWInputY", "RWInputY"}
    assert _markerless_roll_axes() == {"left_wrist.rz", "right_wrist.rz"}
    assert _mjcf_roll_axes(legacy.ADVANCED_BIOMECHANICAL_GOLF_SWING_XML) == {
        "left_wrist_deviation",
        "right_wrist_deviation",
    }
    assert _mjcf_roll_axes(legacy.UPPER_BODY_GOLF_SWING_XML) == set()
    assert _mjcf_roll_axes(legacy.FULL_BODY_GOLF_SWING_XML) == set()


def test_markerless_landmarks_do_not_observe_the_wrist_angles() -> None:
    """No landmark lies beyond the wrist: these channels are prior-dominated."""
    from src.motion_capture.reconstruct.model.golfer import golfer_model

    model = golfer_model()
    q = np.random.default_rng(0).uniform(-0.5, 0.5, (3, model.n_dof))
    jacobian = model.jacobian(q)
    columns = [i for i, n in enumerate(model.dof_names) if "_wrist." in n]
    assert len(columns) == 4
    assert np.abs(jacobian[:, :, columns]).max() < 1e-9


@pytest.mark.parametrize("side", ["L", "R"])
def test_swing_readout_refuses_roll_at_either_wrist(side: str) -> None:
    from src.shared.python.anatomical_angles.swing_wrist_readout import (
        swing_wrist_readout,
    )

    document, _ = _load(SPECS[0])
    spec = json.loads(json.dumps(document))
    native = json.loads(NATIVE.read_text(encoding="utf-8"))
    axis = f"{side}WInputX"
    _joint(spec, axis)["primitives"] = _joint(native, axis)["primitives"]
    with pytest.raises(ValueError, match=f"{side}WInputY.*forearm roll"):
        swing_wrist_readout(spec, np.zeros((1, len(spec["coordinate_order"]))))


@pytest.mark.parametrize("name", SPECS)
def test_compiled_bilateral_contract_and_bundle_fk(name: str) -> None:
    from src.shared.python.anatomical_angles.swing_wrist_readout import (
        swing_wrist_readout,
    )

    spec, model = _load(name)
    steps = np.vstack((np.zeros(4), 30 * np.eye(4), -30 * np.eye(4)))
    poses = [
        {
            side + key: value
            for side in "LR"
            for key, value in zip(
                ("EInput", "FInput", "WInputX", "WInputY"), step, strict=True
            )
        }
        for step in steps
    ]
    frames = [_rotations(model, pose) for pose in poses]
    q = np.deg2rad(
        [[pose.get(k, 0) for k in spec["coordinate_order"]] for pose in poses]
    )
    readout = swing_wrist_readout(spec, q)
    for arm in (readout.lead, readout.trail):
        cal = fb.calibrate_neutral(
            arm.side, frames[0], pelvis_rotation=frames[0]["LowerTorso"]
        )
        result = fb.full_body_v1_wrist_forearm(
            cal,
            {k: np.stack([frame[k] for frame in frames]) for k in frames[0]},
            receipt_path="synthetic",
        )
        actual = np.column_stack(
            (
                np.rad2deg(result.forearm.flexion_rad),
                result.forearm.pronation_deg,
                result.wrist.ulnar_deviation_deg,
                result.wrist.flexion_deg,
            )
        )
        np.testing.assert_allclose(actual, -steps, atol=0.5)
        np.testing.assert_allclose(result.wrist.axial_rotation_deg, 0, atol=0.5)
        np.testing.assert_allclose(
            actual[:, 1:],
            np.column_stack((arm.pronation_deg, arm.ulnar_deg, arm.flexion_deg)),
            atol=1e-6,
        )
