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
    CLUB_KEYPOINTS_5,
    GOLFPOSE_KEYPOINTS,
    GolfPoseContractError,
    GolfPoseFrameError,
    GolfPoseFrameV1,
    GolfPoseKeypointError,
    GolfPoseSequenceV1,
)
from src.shared.python.motion_datasets.golfpose_fit import (
    DEFAULT_GOLFPOSE_CLUB_HAND_SITE_MAP,
    FrameWeightOptions,
    GolfPoseFitResult,
    compute_frame_confidence_weights,
    fit_golfpose_sequence,
    validate_golfpose_site_map,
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
          <site name="club_shaft" pos="0.42 0 -0.27"/>
          <site name="club_head" pos="0.55 0 -0.45"/>
          <site name="left_hand" pos="0.28 0.02 -0.08"/>
          <site name="right_hand" pos="0.32 -0.02 -0.12"/>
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
    model: mujoco.MjModel,
    *,
    low_confidence: tuple[str, ...] = (),
    frame_occlusions: tuple[tuple[int, str], ...] = (),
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
    for frame_index, name in frame_occlusions:
        confidence[frame_index, GOLFPOSE_KEYPOINTS.index(name)] = 0.05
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


def test_local_occlusion_downweights_frame_without_dropping_keypoint() -> None:
    confidence = np.full((6, len(GOLFPOSE_KEYPOINTS)), 0.95, dtype=np.float64)
    club_shaft_idx = GOLFPOSE_KEYPOINTS.index("club_shaft")
    confidence[2, club_shaft_idx] = 0.05
    weights = compute_frame_confidence_weights(
        confidence, min_frame_confidence=0.25, confidence_power=2.0
    )
    assert weights.shape == (6, len(GOLFPOSE_KEYPOINTS))
    assert weights[2, club_shaft_idx] == 0.0
    assert np.isclose(weights[0, club_shaft_idx], 0.95**2)


def test_all_zero_frame_fails_closed_with_frame_error() -> None:
    confidence = np.full((4, len(GOLFPOSE_KEYPOINTS)), 0.8, dtype=np.float64)
    confidence[1, :] = 0.0
    with pytest.raises(GolfPoseFrameError):
        compute_frame_confidence_weights(confidence, min_frame_confidence=0.25)


def test_rejects_bool_threshold_and_nan_confidence() -> None:
    confidence = np.full((4, len(GOLFPOSE_KEYPOINTS)), 0.8, dtype=np.float64)
    with pytest.raises(GolfPoseContractError):
        compute_frame_confidence_weights(confidence, min_frame_confidence=True)  # type: ignore[arg-type]
    with pytest.raises(GolfPoseContractError):
        compute_frame_confidence_weights(confidence, confidence_power=False)  # type: ignore[arg-type]
    confidence[0, 0] = np.nan
    with pytest.raises(GolfPoseContractError):
        compute_frame_confidence_weights(confidence)


def test_rejects_out_of_range_confidence_and_frame_count_mismatch() -> None:
    confidence = np.full((4, len(GOLFPOSE_KEYPOINTS)), 1.2, dtype=np.float64)
    with pytest.raises(GolfPoseContractError):
        compute_frame_confidence_weights(confidence)
    bad_conf = np.ones((3, len(GOLFPOSE_KEYPOINTS)), dtype=np.float64)
    with pytest.raises(GolfPoseFrameError):
        compute_frame_confidence_weights(bad_conf, expected_frames=4)


def test_rejects_inf_and_bool_array_confidence() -> None:
    confidence = np.full((4, len(GOLFPOSE_KEYPOINTS)), 0.8, dtype=np.float64)
    confidence[0, 0] = np.inf
    with pytest.raises(GolfPoseContractError):
        compute_frame_confidence_weights(confidence)
    with pytest.raises(GolfPoseContractError):
        compute_frame_confidence_weights(np.ones((2, 3), dtype=bool))


@pytest.mark.parametrize(
    "confidence",
    [
        [[True, 0.5], [0.9, 0.8]],
        ((0.9, 0.5), (0.9, False)),
        [[np.True_, 0.5], [0.9, 0.8]],
        [np.array([True, True]), np.array([0.9, 0.8])],
        [["0.9", 0.5], [0.9, 0.8]],
        np.array([[True, 0.5], [0.9, 0.8]], dtype=object),
    ],
    ids=["list", "tuple", "np-bool", "mixed-rows", "string", "object-array"],
)
def test_rejects_bool_or_string_element_in_mixed_confidence(confidence) -> None:
    """``np.asarray`` promotes a mixed-in bool to 1.0, hiding it from the dtype."""
    with pytest.raises(GolfPoseContractError, match="confidence"):
        compute_frame_confidence_weights(confidence)


def test_numeric_list_confidence_is_still_accepted() -> None:
    weights = compute_frame_confidence_weights([[1, 0.5], [0.9, 0.8]])
    np.testing.assert_array_equal(weights, [[1.0, 0.5], [0.9, 0.8]])


def test_ragged_confidence_raises_contract_error() -> None:
    with pytest.raises(GolfPoseContractError, match="confidence"):
        compute_frame_confidence_weights([[0.9, 0.5], [0.9]])


def test_cyclic_site_map_raises_contract_error_not_recursion() -> None:
    cyclic: dict = {"club_shaft": "site_shaft"}
    cyclic["self"] = cyclic
    with pytest.raises(GolfPoseContractError):
        validate_golfpose_site_map(object(), cyclic, required_keypoints=("club_shaft",))


def test_missing_club_site_raises_keypoint_error() -> None:
    partial_map = {
        k: v
        for k, v in DEFAULT_GOLFPOSE_CLUB_HAND_SITE_MAP.items()
        if k != "club_shaft"
    }
    with pytest.raises(GolfPoseKeypointError):
        validate_golfpose_site_map(
            object(), partial_map, required_keypoints=CLUB_KEYPOINTS_5
        )


def test_default_club_hand_site_map_covers_club_keypoints(model) -> None:
    assert tuple(DEFAULT_GOLFPOSE_CLUB_HAND_SITE_MAP) == CLUB_KEYPOINTS_5
    validate_golfpose_site_map(model, DEFAULT_GOLFPOSE_CLUB_HAND_SITE_MAP)


def test_missing_model_site_raises_keypoint_error(model) -> None:
    bad = dict(DEFAULT_GOLFPOSE_CLUB_HAND_SITE_MAP, club_shaft="no_such_site")
    with pytest.raises(GolfPoseKeypointError, match="no_such_site"):
        validate_golfpose_site_map(model, bad, required_keypoints=CLUB_KEYPOINTS_5)


@pytest.mark.parametrize("site", ["no_such_site", "left_ankle"])
def test_validator_rejects_unknown_keypoint(model, site) -> None:
    bad = {**DEFAULT_GOLFPOSE_CLUB_HAND_SITE_MAP, "left_toe": site}
    with pytest.raises(GolfPoseKeypointError, match="left_toe"):
        validate_golfpose_site_map(model, bad)


def test_validator_rejects_duplicate_site(model) -> None:
    bad = {**DEFAULT_GOLFPOSE_CLUB_HAND_SITE_MAP, "club_shaft": "club_head"}
    with pytest.raises(GolfPoseKeypointError, match="club_head"):
        validate_golfpose_site_map(model, bad)


def test_fit_runs_site_map_validator(model) -> None:
    """The fit path shares the validator, so both reject the same maps."""
    bad = {**SITE_MAP, "club_head": "no_such_site"}
    with pytest.raises(GolfPoseKeypointError, match="no_such_site"):
        fit_golfpose_sequence(model, _sequence(model), bad)
    with pytest.raises(GolfPoseKeypointError, match="strings"):
        fit_golfpose_sequence(model, _sequence(model), {**SITE_MAP, 7: "left_hand"})


def test_fit_weights_follow_permuted_site_map_order(model) -> None:
    """A map in non-GolfPose order keeps each weight on its own keypoint."""
    seq = _sequence(model, frame_occlusions=((2, "nose"),))
    permuted = dict(reversed(SITE_MAP.items()))
    result = fit_golfpose_sequence(model, seq, permuted, min_frame_confidence=0.25)
    names = result.retarget.keypoint_names
    assert names == tuple(permuted)
    zero = np.argwhere(result.retarget.weights == 0.0).tolist()
    assert zero == [[2, names.index("nose")]]


def test_fit_downweights_local_occlusion_without_excluding_keypoint(model) -> None:
    seq = _sequence(model, frame_occlusions=((2, "club_head"),))
    result = fit_golfpose_sequence(model, seq, SITE_MAP, min_frame_confidence=0.25)
    assert result.excluded_keypoints == ()
    assert "club_head" in result.retarget.keypoint_names
    col = result.retarget.keypoint_names.index("club_head")
    assert result.retarget.weights[2, col] == 0.0
    assert result.retarget.weights[0, col] > 0.0


def test_frame_weight_options_validates_contract_edges() -> None:
    opts = FrameWeightOptions(
        min_frame_confidence=0.25,
        confidence_power=2.0,
        fail_on_empty_frame=True,
        strict_frame_floor=True,
    )
    assert opts.min_frame_confidence == 0.25
    assert opts.confidence_power == 2.0
    assert opts.fail_on_empty_frame is True
    assert opts.strict_frame_floor is True

    for bad_kwargs in (
        {"min_frame_confidence": True},
        {"min_frame_confidence": float("nan")},
        {"min_frame_confidence": float("inf")},
        {"min_frame_confidence": -0.1},
        {"min_frame_confidence": 1.1},
        {"min_frame_confidence": "0.5"},
        {"confidence_power": False},
        {"confidence_power": 0.0},
        {"confidence_power": float("nan")},
        {"confidence_power": float("inf")},
        {"fail_on_empty_frame": 1},
        {"strict_frame_floor": "yes"},
    ):
        with pytest.raises(GolfPoseContractError):
            FrameWeightOptions(**bad_kwargs)  # type: ignore[arg-type]


def test_fit_accepts_weight_options_and_rejects_conflict_or_bad_type(model) -> None:
    seq = _sequence(model, frame_occlusions=((2, "club_head"),))
    opts = FrameWeightOptions(min_frame_confidence=0.25, confidence_power=2.0)
    result = fit_golfpose_sequence(model, seq, SITE_MAP, weight_options=opts)
    col = result.retarget.keypoint_names.index("club_head")
    assert result.retarget.weights[2, col] == 0.0
    assert np.isclose(result.retarget.weights[0, col], 0.95**2)

    with pytest.raises(GolfPoseContractError, match="not both"):
        fit_golfpose_sequence(
            model,
            seq,
            SITE_MAP,
            min_frame_confidence=0.25,
            weight_options=opts,
        )
    with pytest.raises(GolfPoseContractError, match="weight_options"):
        fit_golfpose_sequence(
            model,
            seq,
            SITE_MAP,
            weight_options={"min_frame_confidence": 0.25},  # type: ignore[arg-type]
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
