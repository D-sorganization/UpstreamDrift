"""GolfPose IK fitting (PR 2 of #16430): contract-to-retarget bridge tests.

Ground truth comes from the fixture model's own kinematics on a known
coupled-trunk trajectory, expressed as a ``golfpose_v1`` sequence in SI
metres on the Z-up frame, so the adapter inside the fit is the identity map
and any RMSE above solver tolerance is the fit's own error.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

from src.shared.python.motion_datasets.canonical import (
    LengthUnit,
    NativeFrameId,
    SwingEventsV1,
)
from src.shared.python.motion_datasets.golfpose_contract import (
    GOLFPOSE_KEYPOINTS,
    GolfPoseContractError,
    GolfPoseFrameV1,
    GolfPoseKeypointError,
    GolfPoseSequenceV1,
)
from src.shared.python.motion_datasets.golfpose_fit import (
    GolfPoseFitResult,
    fit_golfpose_sequence,
)
from src.shared.python.motion_datasets.retarget import default_trunk_coupling

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_AXES = {"flexion": "0 1 0", "lateral_bending": "1 0 0", "axial_rotation": "0 0 1"}
_SITES = (
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
    "nose",
    "left_wrist",
    "right_wrist",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "club_grip",
    "club_head",
)
SITE_MAP = {name: name for name in _SITES}
FRAMES = 30


def _joints(p: str) -> str:
    return "".join(f'<joint name="{p}_{s}" axis="{a}"/>' for s, a in _AXES.items())


FIXTURE_MJCF = f"""
<mujoco model="golfpose_fit_fixture">
  <worldbody>
    <body name="pelvis" pos="0 0 0.95">
      <freejoint name="root"/>
      <geom size="0.08"/>
      <site name="left_hip" pos="0 0.10 0"/><site name="right_hip" pos="0 -0.10 0"/>
      <body name="l_leg" pos="0 0.10 0">
        <joint name="l_hip_flex" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.03"/>
        <site name="left_knee" pos="0 0 -0.4"/>
        <body name="l_shank" pos="0 0 -0.4">
          <joint name="l_knee_flex" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.03"/>
          <site name="left_ankle" pos="0 0 -0.4"/>
        </body>
      </body>
      <body name="r_leg" pos="0 -0.10 0">
        <joint name="r_hip_flex" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.03"/>
        <site name="right_knee" pos="0 0 -0.4"/>
        <body name="r_shank" pos="0 0 -0.4">
          <joint name="r_knee_flex" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.03"/>
          <site name="right_ankle" pos="0 0 -0.4"/>
        </body>
      </body>
      <body name="lumbar" pos="0 0 0.10">
        {_joints("lumbar")}<geom size="0.05"/>
        <body name="thorax" pos="0 0 0.20">
          {_joints("thoracic")}<geom size="0.10"/>
          <site name="left_shoulder" pos="0 0.18 0.25"/>
          <site name="right_shoulder" pos="0 -0.18 0.25"/>
          <site name="nose" pos="0.05 0 0.45"/>
          <site name="club_grip" pos="0.30 0 -0.10"/>
          <site name="club_head" pos="0.55 0 -0.45"/>
          <body name="l_arm" pos="0 0.18 0.25">
            <joint name="l_shoulder_flex" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
            <site name="left_wrist" pos="0 0 -0.5"/>
          </body>
          <body name="r_arm" pos="0 -0.18 0.25">
            <joint name="r_shoulder_flex" axis="0 1 0"/>
            <joint name="r_shoulder_abd" axis="1 0 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
            <site name="right_wrist" pos="0 0 -0.5"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(FIXTURE_MJCF)


def _qadr(model: mujoco.MjModel, joint: str) -> int:
    return int(model.joint(joint).qposadr[0])


def _true_qpos(model: mujoco.MjModel) -> np.ndarray:
    phase = np.linspace(0.0, 1.0, FRAMES)
    qpos = np.tile(model.qpos0, (FRAMES, 1))
    qpos[:, :3] = [0.2, -0.1, 0.95] + phase[:, None] * [0.05, 0.02, -0.03]
    yaw = 0.3 + 0.6 * phase
    qpos[:, 3], qpos[:, 6] = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
    lumbar = {"flexion": 0.25, "lateral_bending": -0.08, "axial_rotation": 0.10}
    for stem, ratio in default_trunk_coupling().items():
        qpos[:, _qadr(model, f"lumbar_{stem}")] = lumbar[stem] * phase
        qpos[:, _qadr(model, f"thoracic_{stem}")] = ratio * lumbar[stem] * phase
    qpos[:, _qadr(model, "r_shoulder_flex")] = -1.2 * phase
    qpos[:, _qadr(model, "l_shoulder_flex")] = -1.0 * phase
    return qpos


def _site_positions(model: mujoco.MjModel, qpos: np.ndarray) -> dict[str, np.ndarray]:
    data = mujoco.MjData(model)
    out = {name: np.empty((FRAMES, 3)) for name in _SITES}
    ids = {name: model.site(name).id for name in _SITES}
    for frame, row in enumerate(qpos):
        data.qpos[:] = row
        mujoco.mj_kinematics(model, data)
        for name, site_id in ids.items():
            out[name][frame] = data.site_xpos[site_id]
    return out


def _sequence(
    model: mujoco.MjModel, *, low_confidence: tuple[str, ...] = ()
) -> GolfPoseSequenceV1:
    positions = _site_positions(model, _true_qpos(model))
    nose = positions["nose"]
    filler = {
        "left_eye": nose + [0.02, 0.03, 0.01],
        "right_eye": nose + [0.02, -0.03, 0.01],
        "left_ear": nose + [-0.01, 0.08, 0.0],
        "right_ear": nose + [-0.01, -0.08, 0.0],
        "left_elbow": (positions["left_shoulder"] + positions["left_wrist"]) / 2,
        "right_elbow": (positions["right_shoulder"] + positions["right_wrist"]) / 2,
        "left_hand": positions["left_wrist"],
        "right_hand": positions["right_wrist"],
        "club_shaft": (positions["club_grip"] + positions["club_head"]) / 2,
    }
    by_name = {**positions, **filler}
    stacked = np.stack([by_name[name] for name in GOLFPOSE_KEYPOINTS], axis=1)
    confidence = np.full((FRAMES, len(GOLFPOSE_KEYPOINTS)), 0.95)
    for name in low_confidence:
        confidence[:, GOLFPOSE_KEYPOINTS.index(name)] = 0.0
    frames = tuple(
        GolfPoseFrameV1(
            frame_index=i,
            time_s=i / 100.0,
            positions=stacked[i],
            confidence=confidence[i],
        )
        for i in range(FRAMES)
    )
    return GolfPoseSequenceV1(
        subject_id="synthetic_subject",
        swing_id="synthetic_swing",
        frames=frames,
        events=SwingEventsV1(address_s=0.0, top_s=0.1, impact_s=0.2, finish_s=0.29),
        native_frame=NativeFrameId.Z_UP_RH,
        native_length_unit=LengthUnit.METRE,
    )


def test_clean_golfpose_sequence_fits_to_sub_millimetre(model) -> None:
    result = fit_golfpose_sequence(model, _sequence(model), SITE_MAP)
    assert isinstance(result, GolfPoseFitResult)
    assert result.excluded_keypoints == ()
    assert result.retarget.keypoint_names == tuple(SITE_MAP)
    assert result.retarget.overall_rmse_m < 1e-4
    assert result.dataset_id == "nycu_golfpose:synthetic_subject/synthetic_swing"


def test_low_confidence_keypoint_is_excluded_and_reported(model) -> None:
    result = fit_golfpose_sequence(
        model,
        _sequence(model, low_confidence=("left_wrist",)),
        SITE_MAP,
        min_mean_confidence=0.5,
    )
    assert result.excluded_keypoints == ("left_wrist",)
    assert "left_wrist" not in result.retarget.keypoint_names
    assert result.retarget.overall_rmse_m < 1e-4


def test_unknown_site_map_keypoint_fails_closed(model) -> None:
    bad = {**SITE_MAP, "left_toe": "left_ankle"}
    with pytest.raises(GolfPoseKeypointError, match="left_toe"):
        fit_golfpose_sequence(model, _sequence(model), bad)


def test_duplicate_site_assignment_fails_closed(model) -> None:
    bad = {**SITE_MAP, "left_elbow": "left_wrist"}
    with pytest.raises(GolfPoseKeypointError, match="left_wrist"):
        fit_golfpose_sequence(model, _sequence(model), bad)


def test_excluding_below_minimum_keypoints_fails_closed(model) -> None:
    keep = ("left_hip", "right_hip")
    site_map = {name: SITE_MAP[name] for name in keep}
    with pytest.raises(GolfPoseContractError, match="at least 3"):
        fit_golfpose_sequence(
            model,
            _sequence(model, low_confidence=tuple(keep)),
            site_map,
            min_mean_confidence=0.5,
        )


def test_invalid_confidence_threshold_fails_closed(model) -> None:
    with pytest.raises(
        (GolfPoseContractError, ValueError), match="min_mean_confidence"
    ):
        fit_golfpose_sequence(
            model, _sequence(model), SITE_MAP, min_mean_confidence=1.5
        )


def test_render_keyframes_script_public_functions_have_docstrings() -> None:
    """The code-quality gate requires docstrings on public functions."""
    script_path = (
        Path(__file__).resolve().parents[4] / "scripts" / "render_golfpose_keyframes.py"
    )
    spec = importlib.util.spec_from_file_location(
        "render_golfpose_keyframes", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.render_keyframes.__doc__
    assert module.main.__doc__
