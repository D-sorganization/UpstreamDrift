"""Joint-only actuation on the native flexible golfer (#17955)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from src.engines.physics_engines.mujoco.python.flex_control import FlexControl
from src.shared.python.engine_core.mujoco_compat import full_mass_matrix
from src.shared.python.motion_matching.club_models import DRIVER, apply_club
from src.shared.python.motion_matching.execution.spec_revisions import (
    with_current_shaft,
)
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    ROOT_COORDINATES,
)

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def spec() -> bytes:
    path = (
        Path(__file__).resolve().parents[4]
        / "docs/development/full_body_models/full_body_spec_v1.json"
    )
    return json.dumps(
        with_current_shaft(apply_club(json.loads(path.read_bytes()), DRIVER))
    ).encode()


@pytest.fixture
def plant(spec: bytes) -> Any:
    p = FlexControl(spec, limit_nm=70)
    q = dict.fromkeys(p.coordinate_order, 0.0)
    # Load one forefoot by 3 mm. The other foot is airborne.
    depth = p.contact_sphere_points(q)["forefoot_r"][1]
    axis = "TranslationInputZ"
    lift = depth - p.contact_sphere_points(q | {axis: 1.0})["forefoot_r"][1]
    p.data.joint(axis).qpos[0] = (depth - 0.003) / lift
    return p


def state(p: Any) -> tuple[dict[str, float], dict[str, float]]:
    return dict(
        zip(p.native_coordinate_order, p.data.qpos, strict=True)
    ), dict.fromkeys(p.coordinate_order, 0.0)


def test_explained_reference_is_exact_noop_with_sliding_support(plant: Any) -> None:
    p = plant
    q, v = state(p)
    v["TranslationInputX"] = 1.0
    bias, contact, samples = p.generalized_forces(q, v)
    loaded = [s for s in samples.values() if np.any(s.normal_force_n)]
    assert len(loaded) == 1
    foot = loaded[0]
    assert foot.penetration_m == pytest.approx(0.003)
    assert (
        0
        < np.linalg.norm(foot.friction_force_n)
        <= p.contact_parameters.static_friction * np.linalg.norm(foot.normal_force_n)
    )
    mass = full_mass_matrix(mj, p.model, p.data)
    effort = np.zeros(p.model.nv)
    effort[p.native_coordinate_order.index("LEInput")] = 12.0
    acceleration = np.linalg.solve(mass, effort + contact - bias)
    target = dict(zip(p.native_coordinate_order, acceleration, strict=True))
    frame = p.prepare(q, v, target)
    assert frame.acceleration == target
    assert frame.residual < 1e-8
    p.drive(0, feedback=False)
    mj.mj_forward(p.model, p.data)
    np.testing.assert_allclose(p.data.qfrc_actuator, effort, atol=1e-8)


def test_unexplained_reference_changes_only_pelvis_and_trunk(plant: Any) -> None:
    p = plant
    q, zero = state(p)
    bias, contact, _ = p.generalized_forces(q, zero)
    frame = p.prepare(q, zero, zero)
    corrected = {n for n, a in frame.acceleration.items() if a}
    assert corrected <= {*ROOT_COORDINATES, "SpineInputX", "SpineInputY", "TorsoInput"}
    assert 0 < max(map(abs, frame.acceleration.values())) <= 2
    assert frame.residual < np.linalg.norm((bias - contact)[:6])
    assert not any(zero.values())


def test_native_pd_caps_every_step_and_softens_only_wrists(plant: Any) -> None:
    p = plant
    m, d = p.model, p.data
    q, zero = state(p)
    p.prepare(q, zero, zero)
    assert m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST
    idle = {*ROOT_COORDINATES, *p.passive_coordinates}
    assert {m.joint(j).name for j in m.actuator_trnid[:, 0]} == set(q) - idle
    assert m.nu == 35 and np.all(m.actuator_forcelimited)
    p.drive(0.021)
    baseline = m.actuator_biasprm[:, 1:3].copy()
    assert np.all(baseline < 0)
    d.joint("LEInput").qpos[0] += 1
    for t in (-0.020, 0.0, 0.020, 0.021):
        p.drive(t)
        for i, j in enumerate(m.actuator_trnid[:, 0]):
            wrist = m.joint(j).name.startswith(("LWInput", "RWInput"))
            ratio = m.actuator_biasprm[i, 1:3] / baseline[i]
            assert (
                np.all((ratio > 0) & (ratio < 1))
                if wrist and t <= 0.020
                else np.all(ratio == 1)
            )
        mj.mj_step(m, d)
        assert np.max(abs(d.actuator_force)) == 70
        for name in idle:
            index = p.native_coordinate_order.index(name)
            assert d.qfrc_applied[index] == d.qfrc_actuator[index] == 0


def test_stabilizer_opposes_slip_only_on_loaded_leg(plant: Any) -> None:
    p = plant
    q, zero = state(p)
    p.prepare(q, zero, zero)
    p.data.joint("TranslationInputX").qvel[0] = 0.01
    p.drive(0.1)
    jac = np.empty((3, p.model.nv))
    site = p.model.site(p.metadata["contact_sites"]["forefoot_r"])
    mj.mj_jacSite(p.model, p.data, jac, None, site.id)
    delta = p.data.ctrl.copy()
    p.data.qvel[:] = 0
    p.drive(0.1)
    delta -= p.data.ctrl
    dofs = p.model.jnt_dofadr[p.model.actuator_trnid[:, 0]]
    assert jac[0, dofs] @ delta < 0
    assert all(
        x == 0
        for i, x in zip(dofs, delta, strict=True)
        if not p.native_coordinate_order[i].endswith("_r")
    )
    p.data.joint("TranslationInputZ").qpos[0] += 0.1
    p.data.joint("TranslationInputX").qvel[0] = 0.01
    prior = p.data.ctrl.copy()
    p.drive(0.1)
    np.testing.assert_array_equal(p.data.ctrl, prior)


def test_reject_invalid_inputs_or_external_assist(plant: Any, spec: bytes) -> None:
    q, zero = state(plant)
    with pytest.raises(ValueError):
        FlexControl(spec, limit_nm=float("nan"))
    with pytest.raises(ValueError):
        plant.prepare(q, zero, zero | {"LEInput": np.inf})
    plant.prepare(q, zero, zero)
    with pytest.raises(ValueError):
        plant.drive(np.nan)
    plant.data.qfrc_applied[0] = 1
    with pytest.raises(ValueError):
        plant.drive(0)


@pytest.mark.parametrize("feedback", [False, True])
def test_drive_replaces_stale_spatial_assist_with_physical_support(
    plant: Any, feedback: bool
) -> None:
    p = plant
    q, zero = state(p)
    p.prepare(q, zero, zero)
    p.data.xfrc_applied[:] = 5.0
    p.drive(0, feedback=feedback)
    loads = p.data.xfrc_applied.copy()
    p.generalized_forces(q, zero)
    assert np.count_nonzero(p.data.xfrc_applied[:, 2]) == 1
    np.testing.assert_array_equal(loads, p.data.xfrc_applied)
    p.data.joint("TranslationInputZ").qpos[0] += 0.1
    p.drive(0, feedback=feedback)
    assert not p.data.xfrc_applied.any()


def test_drive_refuses_disabled_force_limits(plant: Any) -> None:
    q, zero = state(plant)
    plant.prepare(q, zero, zero)
    plant.model.actuator_forcelimited[0] = False
    with pytest.raises(ValueError):
        plant.drive(0)


def test_native_wrist_effort_tracks_position_and_rate(plant: Any) -> None:
    p = plant
    q, zero = state(p)
    p.prepare(q, zero, zero)
    wrist = p.data.joint("LWInputX")

    def effort(t: float) -> float:
        p.drive(t)
        mj.mj_forward(p.model, p.data)
        return float(wrist.qfrc_actuator[0])

    nominal = effort(-0.03)
    wrist.qpos[0] += 0.01
    wrist.qvel[0] = 0.05
    assert effort(-0.03) == pytest.approx(nominal - 2.0)
    assert effort(0) == pytest.approx(nominal - 0.5)
    assert effort(0.03) == pytest.approx(nominal - 2.0)
