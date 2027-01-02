"""WP1 (#17953): joint-name interface and passive-shaft step-halving check."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.contracts import PreconditionError
from src.shared.python.motion_matching.club_models import DRIVER, apply_club
from src.shared.python.motion_matching.club_shaft_chain import (
    apply_shaft_chain,
    build_shaft_chain,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.full_body_spec import load_full_body_spec
from src.shared.python.motion_matching.same_input.integrator import ROOT_COORDINATES

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.flex_v2_plant import (  # noqa: E402
    DEFAULT_COARSE_DT_S,
    DEFAULT_FINE_DT_S,
    FlexV2Plant,
    verify_passive_shaft_step_halving,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
UPPER_PATH = (
    ROOT
    / "docs/development/simscape_tour_matching/native_evidence"
    / "native_geometry_spec_9967.json"
)
FB_V1_PATH = ROOT / "docs/development/full_body_models/full_body_spec_v1.json"


@pytest.fixture(scope="module")
def flex_v2_plant() -> FlexV2Plant:
    return FlexV2Plant.from_reference("driver")


@pytest.fixture(scope="module")
def human41_flex_spec() -> dict:
    upper = json.loads(UPPER_PATH.read_text(encoding="utf-8"))
    base = apply_club(load_full_body_spec(FB_V1_PATH, upper), DRIVER)
    return apply_shaft_chain(base, build_shaft_chain(DRIVER))


def test_joint_map_and_41dof_decoupled_state_contract(
    flex_v2_plant: FlexV2Plant, human41_flex_spec: dict
) -> None:
    jmap = flex_v2_plant.joint_map
    assert jmap.root_joints == ROOT_COORDINATES and len(jmap.passive_shaft_joints) == 8
    assert jmap.joint_names != jmap.native_joint_names
    parts = (*jmap.root_joints, *jmap.actuated_joints, *jmap.passive_shaft_joints)
    assert set(parts) == set(jmap.joint_names) and len(parts) == len(jmap.joint_names)

    q_named = {n: 0.005 * (i + 1) for i, n in enumerate(jmap.joint_names)}
    v_named = {n: -0.01 * (i + 1) for i, n in enumerate(jmap.joint_names)}
    plant = flex_v2_plant.clone_with_timestep(DEFAULT_COARSE_DT_S)
    state = plant.set_state(q_named, v_named)
    assert state.qpos == pytest.approx(q_named) and state.qvel == pytest.approx(v_named)
    for name in jmap.passive_shaft_joints:
        assert plant.data.qpos[jmap.qpos_index(name)] == pytest.approx(q_named[name])
        assert plant.data.qvel[jmap.dof_index(name)] == pytest.approx(v_named[name])

    q_spec = np.array([q_named[n] for n in jmap.joint_names], dtype=np.float64)
    for space in ("qpos", "qvel"):
        native = jmap.spec_to_native(q_spec, space=space)  # type: ignore[arg-type]
        np.testing.assert_allclose(
            jmap.native_to_spec(native, space=space),
            q_spec,  # type: ignore[arg-type]
        )

    p41 = FlexV2Plant.from_spec(human41_flex_spec)
    assert len(p41.joint_map.human_joints) == 41 and p41.joint_map.nv == 49
    s41 = p41.step({"TorsoInput": 1.5}, n_steps=2)
    assert np.all(np.isfinite(list(s41.qpos.values())))
    np.testing.assert_array_equal(p41.commanded_root_wrench(), np.zeros(6))
    spec = reference_spec("driver")
    assert spec["subject"]["hand_visual_backend"] == "skinned_human"
    assert flex_v2_plant.model_version == "full_body_skinned_flex_v2"


def test_dbc_rejects_invalid_inputs_and_nonzero_root_or_shaft_torques(
    flex_v2_plant: FlexV2Plant,
) -> None:
    upper = json.loads(UPPER_PATH.read_text(encoding="utf-8"))
    with pytest.raises(PreconditionError, match="chain"):
        FlexV2Plant.from_spec(load_full_body_spec(FB_V1_PATH, upper))
    plant = flex_v2_plant.clone_with_timestep(DEFAULT_COARSE_DT_S)
    jmap = plant.joint_map
    with pytest.raises(PreconditionError, match="Unknown joint"):
        jmap.qpos_index("not_a_real_joint")
    with pytest.raises(PreconditionError, match="Unknown joint"):
        plant.set_state({"not_a_real_joint": 0.1}, allow_partial=True)
    with pytest.raises(PreconditionError, match="Missing"):
        plant.set_state({"TorsoInput": 0.1})
    for bad in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(PreconditionError):
            plant.set_state({"TorsoInput": bad}, allow_partial=True)  # type: ignore[dict-item]
        with pytest.raises(PreconditionError):
            plant.set_joint_torques({"TorsoInput": bad})  # type: ignore[dict-item]
    for root_name in ROOT_COORDINATES:
        with pytest.raises(PreconditionError, match="root wrench"):
            plant.set_joint_torques({root_name: 1e-9})
    applied = plant.set_joint_torques(
        {**dict.fromkeys(ROOT_COORDINATES, 0.0), "TorsoInput": 5.0}
    )
    assert applied[jmap.dof_index("TorsoInput")] == pytest.approx(5.0)
    with pytest.raises(PreconditionError, match="Passive shaft"):
        plant.set_joint_torques({jmap.passive_shaft_joints[0]: 0.5})
    plant.data.qfrc_applied[jmap.dof_index("TranslationInputZ")] = 1.0
    with pytest.raises(PreconditionError, match="root wrench"):
        plant.step()
    plant.reset()


def test_passive_shaft_step_halving_passes_and_enforces_contracts(
    flex_v2_plant: FlexV2Plant, human41_flex_spec: dict
) -> None:
    res1 = verify_passive_shaft_step_halving(flex_v2_plant)
    assert res1 == verify_passive_shaft_step_halving(flex_v2_plant)
    assert (res1.coarse_dt_s, res1.fine_dt_s) == (
        DEFAULT_COARSE_DT_S,
        DEFAULT_FINE_DT_S,
    )
    assert res1.fine_peak_clubhead_speed_m_s > 1.0 and res1.passed
    assert res1.peak_speed_diff_pct < 1.0 and res1.rms_trajectory_diff_mm < 2.0

    dur = 0.20
    driven = verify_passive_shaft_step_halving(
        flex_v2_plant,
        initial_qpos={"shaft_bend_x_0": 0.04, "shaft_bend_z_0": -0.02},
        torque_fn=lambda t, _s: {
            "TorsoInput": float(20.0 * np.sin(np.pi * min(t / dur, 1.0)))
        },
        duration_s=dur,
    )
    assert (
        driven.passed
        and driven.peak_speed_diff_pct < 1.0
        and driven.rms_trajectory_diff_mm < 2.0
    )

    res41 = verify_passive_shaft_step_halving(
        FlexV2Plant.from_spec(human41_flex_spec), duration_s=dur, integrator="RK4"
    )
    assert (
        res41.passed
        and res41.peak_speed_diff_pct < 1.0
        and res41.rms_trajectory_diff_mm < 2.0
    )

    for c_dt, f_dt in ((1.25e-4, 2.5e-4), (3.0e-4, 2.0e-4)):
        with pytest.raises(PreconditionError):
            verify_passive_shaft_step_halving(
                flex_v2_plant, coarse_dt_s=c_dt, fine_dt_s=f_dt
            )
    with pytest.raises(PreconditionError, match="root wrench"):
        verify_passive_shaft_step_halving(
            flex_v2_plant, duration_s=0.01, torque_fn=lambda _t, _s: {"HipInputZ": 2.0}
        )
    strict = verify_passive_shaft_step_halving(
        flex_v2_plant,
        duration_s=0.05,
        peak_speed_threshold_pct=1e-9,
        rms_trajectory_threshold_mm=1e-9,
    )
    assert strict.passed is False
