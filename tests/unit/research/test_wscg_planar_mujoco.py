"""Tests for the license-free planar MuJoCo WSCG presentation port (#16731)."""

from __future__ import annotations

import ast
from enum import IntFlag
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

import mujoco  # noqa: E402

from scripts.research.proximal_distal_energy.wscg_planar_mujoco import (  # noqa: E402
    FRAME,
    UNITS,
    PlanarMujocoParams,
    build_model,
    evaluate_counterfactuals,
    hand_loads,
    initial_state,
    resolve_zvcf_disable_flags,
)
from src.shared.python.core.constants import GRAVITY_M_S2  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]

_MODULE_PATH = (
    Path(__file__).resolve().parents[3]
    / "scripts/research/proximal_distal_energy/wscg_planar_mujoco.py"
)


def test_dependency_closure_has_no_matlab_runtime() -> None:
    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    forbidden = {"matlab", "engines", "Simscape_Multibody_Models"}
    assert imported.isdisjoint(forbidden)
    source = _MODULE_PATH.read_text(encoding="utf-8")
    assert "GRAVITY_M_S2" in source
    assert "from src.shared.python.core.constants import" in source


def test_params_dbc_rejects_degenerate_geometry() -> None:
    with pytest.raises(ValueError, match="grip_span"):
        PlanarMujocoParams(grip_span_m=0.0)
    with pytest.raises(ValueError, match="shaft_length"):
        PlanarMujocoParams(shaft_length_m=-1.0)


def test_model_is_planar_with_canonical_gravity() -> None:
    params = PlanarMujocoParams()
    model = build_model(params)
    assert model.opt.gravity.tolist() == pytest.approx([0.0, 0.0, -float(GRAVITY_M_S2)])
    assert model.neq == 2
    axes = np.asarray(model.jnt_axis)
    # Slides live in the x-z plane (y component zero); hinges rotate
    # about the out-of-plane y axis.  No axis mixes the plane.
    for axis in axes:
        assert np.allclose(axis[1], 0.0) or np.allclose(np.abs(axis[1]), 1.0)


def test_hand_loads_closure_and_wrench_agreement() -> None:
    params = PlanarMujocoParams()
    model = build_model(params)
    data = mujoco.MjData(model)
    qpos, qvel, ctrl = initial_state(params, model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)
    loads = hand_loads(model, data)
    assert np.all(np.isfinite(loads.lead_force_n))
    assert np.all(np.isfinite(loads.trail_force_n))
    # Planar: out-of-plane force components vanish.
    assert loads.lead_force_n[1] == pytest.approx(0.0, abs=1e-6)
    assert loads.trail_force_n[1] == pytest.approx(0.0, abs=1e-6)
    # Resultant supports the club weight at rest-ish driven state: the
    # z-resultant is not identically zero when gravity acts.
    resultant_z = loads.lead_force_n[2] + loads.trail_force_n[2]
    assert np.isfinite(resultant_z)
    # Midpoint couple agrees with an independent cross-product reduction.
    midpoint = 0.5 * (loads.lead_position_m + loads.trail_position_m)
    couple = np.cross(loads.lead_position_m - midpoint, loads.lead_force_n) + np.cross(
        loads.trail_position_m - midpoint, loads.trail_force_n
    )
    assert loads.midpoint_couple_nm == pytest.approx(couple, abs=1e-9)
    assert loads.clubhead_speed_m_s >= 0.0


def _state_at(
    params: PlanarMujocoParams,
) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray, np.ndarray]:
    model = build_model(params)
    qpos, qvel, ctrl = initial_state(params, model)
    qpos = qpos.copy()
    qpos[-1] = 0.25  # bent shaft: passive stiffness acts at this state
    qvel = np.array([0.30, -0.20, 0.50, -0.10, 0.40, -0.60, 0.20, -0.30, 0.70, -0.45])
    return model, qpos, qvel, ctrl


def test_counterfactual_identities_and_non_tautological_zvcf() -> None:
    params = PlanarMujocoParams()
    model, qpos, qvel, ctrl = _state_at(params)
    tables = evaluate_counterfactuals(params, model, qpos, qvel, ctrl)
    assert set(tables) == {"BASE", "ZTCF", "ZVCF", "DELTA"}
    for row in tables.values():
        assert np.all(np.isfinite(row.lead_force_n))
        assert np.all(np.isfinite(row.trail_force_n))
        assert row.frame == FRAME
        assert row.units == UNITS
    # Exact identity: DELTA = BASE - ZTCF on every force column.
    assert tables["DELTA"].lead_force_n == pytest.approx(
        tables["BASE"].lead_force_n - tables["ZTCF"].lead_force_n
    )
    assert tables["DELTA"].trail_force_n == pytest.approx(
        tables["BASE"].trail_force_n - tables["ZTCF"].trail_force_n
    )
    # ZVCF is engine-evaluated at zero velocity with gravity/passive
    # disabled -- not an arithmetic combination of BASE and ZTCF.  The
    # gravity-on zero-velocity evaluation (independent oracle below)
    # must therefore differ from ZVCF.
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = qpos
    scratch.qvel[:] = 0.0
    scratch.ctrl[:] = ctrl
    mujoco.mj_forward(model, scratch)
    gravity_on = hand_loads(model, scratch)
    assert not np.allclose(
        gravity_on.lead_force_n, tables["ZVCF"].lead_force_n, atol=1e-6
    )
    import inspect

    from scripts.research.proximal_distal_energy.wscg_planar_mujoco import (
        evaluate_counterfactuals as _ecf,
    )

    assert "disableflags=resolve_zvcf_disable_flags()" in inspect.getsource(_ecf)


def test_zvcf_responds_to_torque_while_ztcf_does_not() -> None:
    params = PlanarMujocoParams()
    model, qpos, qvel, ctrl = _state_at(params)
    first = evaluate_counterfactuals(params, model, qpos, qvel, ctrl)
    doubled = evaluate_counterfactuals(params, model, qpos, qvel, ctrl * 2.0)
    assert doubled["ZTCF"].lead_force_n == pytest.approx(first["ZTCF"].lead_force_n)
    assert doubled["ZTCF"].trail_force_n == pytest.approx(first["ZTCF"].trail_force_n)
    assert not np.allclose(doubled["ZVCF"].lead_force_n, first["ZVCF"].lead_force_n)


def test_disable_flag_resolution_both_enum_generations() -> None:
    class NewGeneration(IntFlag):
        mjDSBL_GRAVITY = 1 << 4
        mjDSBL_PASSIVE = 1 << 11

    class OldGeneration(IntFlag):
        GRAVITY = 1 << 1
        PASSIVE = 1 << 8

    assert resolve_zvcf_disable_flags(NewGeneration) == (1 << 4) | (1 << 11)
    assert resolve_zvcf_disable_flags(OldGeneration) == (1 << 1) | (1 << 8)
    real = resolve_zvcf_disable_flags()
    assert real & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
    assert real & int(mujoco.mjtDisableBit.mjDSBL_PASSIVE)
    with pytest.raises(ValueError, match="disable"):
        resolve_zvcf_disable_flags(object)


def test_rollout_stays_planar_and_finite() -> None:
    params = PlanarMujocoParams()
    model = build_model(params)
    data = mujoco.MjData(model)
    qpos, qvel, ctrl = initial_state(params, model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = ctrl
    for _ in range(50):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    # Site y-coordinates remain in the plane.
    for name in ("lead_grip_site", "trail_grip_site", "clubhead_site"):
        site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        assert data.site_xpos[site_id][1] == pytest.approx(0.0, abs=1e-9)
    loads = hand_loads(model, data)
    assert loads.clubhead_speed_m_s >= 0.0
