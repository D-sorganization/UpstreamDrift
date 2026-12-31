"""Synthetic RMSE contract tests for the two-stage MuJoCo retargeter (#16463).

Swings come from the fixture model's own kinematics on a known ADR-0059
coupled-trunk trajectory, shrunk by a known factor for stage 1 to recover.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_datasets.canonical import (
    CanonicalSwingTrajectory,
    KeypointStreamV1,
    SwingEventsV1,
)
from src.shared.python.motion_datasets.retarget import (
    RetargetResult,
    RetargetOptions,
    default_trunk_coupling,
    retarget_two_stage,
)
from src.shared.python.motion_matching.dtw_comparison import compare_motion_matched
from tests.shared.python.motion_datasets.builders import provenance

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_AXES = {"flexion": "0 1 0", "lateral_bending": "1 0 0", "axial_rotation": "0 0 1"}


def _joints(p: str) -> str:
    return "".join(f'<joint name="{p}_{s}" axis="{a}"/>' for s, a in _AXES.items())


FIXTURE_MJCF = f"""
<mujoco model="retarget_fixture">
  <worldbody>
    <body name="pelvis" pos="0 0 0.95">
      <freejoint name="root"/>
      <geom size="0.08"/><site name="sacrum" pos="-0.08 0 0.03"/>
      <site name="l_hip" pos="0 0.10 0"/><site name="r_hip" pos="0 -0.10 0"/>
      <body name="lumbar" pos="0 0 0.10">
        {_joints("lumbar")}<geom size="0.05"/>
        <body name="thorax" pos="0 0 0.20">
          {_joints("thoracic")}<geom size="0.10"/>
          <site name="l_shoulder" pos="0 0.18 0.25"/><site name="sternum" pos="0.09 0 0.15"/>
          <site name="r_shoulder" pos="0 -0.18 0.25"/>
          <body name="r_arm" pos="0 -0.18 0.25">
            <joint name="r_shoulder_flex" axis="0 1 0"/>
            <joint name="r_shoulder_abd" axis="1 0 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.03"/>
            <site name="r_hand" pos="0 0 -0.55"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
NO_TRUNK_MJCF = FIXTURE_MJCF.replace("lumbar_", "waist_").replace("thoracic_", "chest_")
SITES = ("l_hip", "r_hip", "sacrum", "l_shoulder", "r_shoulder", "sternum", "r_hand")
SITE_MAP = {f"kp_{site}": site for site in SITES}
TRUE_SCALE = 1.08
FRAMES = 30


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(FIXTURE_MJCF)


def _true_qpos(model: mujoco.MjModel) -> np.ndarray:
    """A smooth coupled-trunk swing whose first frame has all joints at zero."""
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
    qpos[:, _qadr(model, "r_shoulder_abd")] = 0.4 * phase
    return qpos


def _qadr(model: mujoco.MjModel, joint: str) -> int:
    return int(model.joint(joint).qposadr[0])


def _sites(model: mujoco.MjModel, qpos: np.ndarray) -> np.ndarray:
    data, ids = mujoco.MjData(model), [model.site(s).id for s in SITES]
    out = np.empty((qpos.shape[0], len(SITES), 3))
    for frame, data.qpos[:] in enumerate(qpos):
        mujoco.mj_kinematics(model, data)
        out[frame] = data.site_xpos[ids]
    return out


def _swing(positions_m: np.ndarray, **kwargs: np.ndarray) -> CanonicalSwingTrajectory:
    time_s = np.arange(FRAMES) / 100.0
    return CanonicalSwingTrajectory(
        events=SwingEventsV1(address_s=0.0, top_s=0.1, impact_s=0.2, finish_s=0.29),
        keypoints=KeypointStreamV1(tuple(SITE_MAP), time_s, positions_m, **kwargs),
        provenance=provenance(),
    )


@pytest.fixture(scope="module")
def truth(model: mujoco.MjModel) -> np.ndarray:
    return _sites(model, _true_qpos(model))


@pytest.fixture(scope="module")
def clean(model: mujoco.MjModel, truth: np.ndarray) -> RetargetResult:
    return retarget_two_stage(model, _swing(truth / TRUE_SCALE), SITE_MAP)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def test_noise_free_swing_is_recovered_to_sub_millimetre_rmse(model, truth, clean):
    address, stage_one = _true_qpos(model)[0], clean.stage_one
    assert stage_one.scale == pytest.approx(TRUE_SCALE, rel=1e-9)
    np.testing.assert_allclose(stage_one.root_pos_m, address[:3], atol=1e-9)
    assert abs(stage_one.root_quat @ address[3:7]) == pytest.approx(1.0, abs=1e-12)
    assert clean.overall_rmse_m < 1e-4
    assert _rmse(clean.site_positions_m, truth) < 1e-4
    comparison = compare_motion_matched(
        clean.target_positions_m, clean.site_positions_m, clean.keypoint_names
    )
    assert comparison.overall_sample_rmse_m == pytest.approx(clean.overall_rmse_m)
    assert max(site.sample_aligned_rmse_m or 1.0 for site in comparison.per_site) < 1e-4


def test_trunk_coupling_holds_exactly_on_every_frame(model, clean) -> None:
    assert dict(clean.trunk_coupling) == default_trunk_coupling()
    for stem, ratio in default_trunk_coupling().items():
        lumbar = clean.qpos[:, _qadr(model, f"lumbar_{stem}")]
        thoracic = clean.qpos[:, _qadr(model, f"thoracic_{stem}")]
        np.testing.assert_allclose(thoracic, ratio * lumbar, atol=1e-12)


def test_noisy_swing_rmse_is_noise_limited(model, truth) -> None:
    sigma_m = 0.003
    noise = np.random.default_rng(16463).normal(0.0, sigma_m, truth.shape)
    result = retarget_two_stage(model, _swing((truth + noise) / TRUE_SCALE), SITE_MAP)
    # The fit residual cannot beat the 3-D keypoint noise (sqrt(3) * sigma).
    assert result.overall_rmse_m < np.sqrt(3.0) * sigma_m
    # Stage 1 estimates scale from one noisy frame; ~0.3 % scale error about
    # the world origin is a few millimetres at shoulder height, so the error
    # against the noise-free truth is bounded by 3 sigma, not by sigma.
    assert result.stage_one.scale == pytest.approx(TRUE_SCALE, rel=0.01)
    assert _rmse(result.site_positions_m, truth) < 3.0 * sigma_m


def test_zero_confidence_keypoint_is_ignored(model, truth) -> None:
    sternum, corrupted = SITES.index("sternum"), truth.copy()
    corrupted[:, sternum] += 0.5
    confidence = np.ones((FRAMES, len(SITES)))
    confidence[:, sternum] = 0.0
    swing = _swing(corrupted / TRUE_SCALE, confidence=confidence)
    result = retarget_two_stage(model, swing, SITE_MAP)
    kept = [i for i in range(len(SITES)) if i != sternum]
    assert _rmse(result.site_positions_m[:, kept], truth[:, kept]) < 1e-4


def test_keypoint_weights_are_read_in_site_map_order(model, truth) -> None:
    """Equal column counts, permuted order: the weight stays on its keypoint."""
    names = tuple(reversed(SITE_MAP))
    permuted = {name: SITE_MAP[name] for name in names}
    keypoint = tuple(SITE_MAP)[SITES.index("sternum")]
    corrupted = truth.copy()
    corrupted[:, SITES.index("sternum")] += 0.5
    weights = np.ones((FRAMES, len(names)))
    weights[:, names.index(keypoint)] = 0.0
    result = retarget_two_stage(
        model, _swing(corrupted / TRUE_SCALE), permuted, keypoint_weights=weights
    )
    assert result.keypoint_names == names
    np.testing.assert_array_equal(result.weights, weights)
    assert result.overall_rmse_m < 1e-4


def test_trajectory_order_keypoint_weights_are_rejected(model, truth) -> None:
    """Weights sized for the trajectory, not ``site_map``, are never remapped."""
    subset = dict(list(SITE_MAP.items())[:-1])
    weights = np.ones((FRAMES, len(SITE_MAP)))
    with pytest.raises(PreconditionError, match="site_map order"):
        retarget_two_stage(
            model, _swing(truth / TRUE_SCALE), subset, keypoint_weights=weights
        )


def test_mixed_bool_keypoint_weights_are_rejected(model, truth) -> None:
    weights = np.ones((FRAMES, len(SITE_MAP))).tolist()
    weights[0][0] = True
    with pytest.raises(PreconditionError, match="must be numeric"):
        retarget_two_stage(
            model, _swing(truth / TRUE_SCALE), SITE_MAP, keypoint_weights=weights
        )


def test_uncoupled_trunk_is_explicit_opt_out(truth) -> None:
    no_trunk = mujoco.MjModel.from_xml_string(NO_TRUNK_MJCF)
    options = RetargetOptions(trunk_coupling=None)
    result = retarget_two_stage(
        no_trunk, _swing(truth / TRUE_SCALE), SITE_MAP, options=options
    )
    assert result.trunk_coupling is None
    assert result.overall_rmse_m < 1e-4


@pytest.mark.parametrize(
    ("mjcf", "site_map", "message"),
    [
        (NO_TRUNK_MJCF, SITE_MAP, "trunk coupling needs hinges"),
        (FIXTURE_MJCF.replace('<freejoint name="root"/>', ""), SITE_MAP, "free"),
        (FIXTURE_MJCF, {**SITE_MAP, "kp_l_hip": "no_such_site"}, "site"),
        (FIXTURE_MJCF, {**SITE_MAP, "kp_missing": "r_hand"}, "keypoint"),
        (FIXTURE_MJCF, {"kp_l_hip": "l_hip", "kp_r_hip": "r_hip"}, "at least 3"),
    ],
)
def test_contract_violations_fail_closed(truth, mjcf, site_map, message) -> None:
    model = mujoco.MjModel.from_xml_string(mjcf)
    with pytest.raises(PreconditionError, match=message):
        retarget_two_stage(model, _swing(truth / TRUE_SCALE), site_map)


def test_collinear_address_keypoints_fail_closed(model) -> None:
    on_a_line = np.zeros((FRAMES, len(SITES), 3))
    on_a_line[..., 2] = np.linspace(0.1, 1.5, len(SITES))
    with pytest.raises(PreconditionError, match="collinear"):
        retarget_two_stage(model, _swing(on_a_line), SITE_MAP)


def _limited(**ranges: tuple[float, float]) -> mujoco.MjModel:
    """The fixture with ``joint=(lo, hi)`` radian limits on the named hinges."""
    mjcf = FIXTURE_MJCF.replace("<worldbody>", '<compiler angle="radian"/><worldbody>')
    for joint, (lo, hi) in ranges.items():
        tag = f'<joint name="{joint}" axis="{_AXES[joint.split("_", 1)[1]]}"'
        mjcf = mjcf.replace(f"{tag}/>", f'{tag} limited="true" range="{lo} {hi}"/>')
    return mujoco.MjModel.from_xml_string(mjcf)


def test_infeasible_coupled_limits_fail_closed(truth) -> None:
    model = _limited(
        lumbar_flexion=(0.0087, 0.0105), thoracic_flexion=(-0.0017, 0.0017)
    )
    with pytest.raises(PreconditionError, match="infeasible coupled"):
        retarget_two_stage(model, _swing(truth / TRUE_SCALE), SITE_MAP)


def test_coupled_pair_stays_inside_both_joint_ranges(truth) -> None:
    # 0.01 / ratio * ratio rounds one ulp above 0.01 for the axial ratio.
    model = _limited(thoracic_axial_rotation=(-0.01, 0.01))
    result = retarget_two_stage(model, _swing(truth / TRUE_SCALE), SITE_MAP)
    ratio = default_trunk_coupling()["axial_rotation"]
    lumbar = result.qpos[:, _qadr(model, "lumbar_axial_rotation")]
    thoracic = result.qpos[:, _qadr(model, "thoracic_axial_rotation")]
    assert thoracic.max() == 0.01 and np.all(np.abs(thoracic) <= 0.01)
    np.testing.assert_allclose(thoracic, ratio * lumbar, atol=1e-12)


def test_empty_coupling_is_rejected() -> None:
    with pytest.raises(PreconditionError, match="None to disable"):
        RetargetOptions(trunk_coupling={})
