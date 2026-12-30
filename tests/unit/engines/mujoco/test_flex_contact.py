"""Integrated native driver contact and impulse checks (#17954)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from src.engines.physics_engines.mujoco.python.flex_contact import (
    DT,
    FlexContact,
    assess,
)
from src.engines.physics_engines.mujoco.python.full_body_model import (
    NativeMujocoFullBodyModel,
)
from src.shared.python.engine_core.mujoco_compat import full_mass_matrix
from src.shared.python.grip_contact import default_bushing
from src.shared.python.motion_matching.club_models import DRIVER, apply_club
from src.shared.python.motion_matching.execution.spec_revisions import (
    with_current_shaft,
)
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    ROOT_COORDINATES,
)

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


def _geometry(adapter: Any, depth: float) -> tuple[np.ndarray, np.ndarray]:
    data = adapter.data
    q = dict(zip(adapter.native_coordinate_order, data.qpos, strict=True))
    supports = adapter.contact_sphere_points(q)
    a, b = data.site("native_closure_a"), data.site("native_closure_b")
    rot = a.xmat.reshape(3, 3).T @ b.xmat.reshape(3, 3)
    return np.r_[
        a.xpos - b.xpos,
        Rotation.from_matrix(rot).as_rotvec(),
        [z - depth for _, z in supports.values()],
    ], np.mean([p[:2] for p, _ in supports.values()], axis=0)


@pytest.fixture(scope="module")
def address() -> tuple[bytes, np.ndarray]:
    """Solve a synthetic closed grip and 3 mm loading at all four supports."""
    path = (
        Path(__file__).resolve().parents[4]
        / "docs/development/full_body_models/full_body_spec_v1.json"
    )
    spec = with_current_shaft(apply_club(json.loads(path.read_bytes()), DRIVER))
    raw = json.dumps(spec).encode()
    adapter = NativeMujocoFullBodyModel(raw)
    names = adapter.native_coordinate_order
    active = [i for i, n in enumerate(names) if n not in adapter.passive_coordinates]
    assert len(active) == 41
    data = adapter.data

    def error(x: np.ndarray) -> np.ndarray:
        data.qpos[active] = x
        return _geometry(adapter, 0.003)[0]

    fit = least_squares(error, np.zeros(41), gtol=1e-13)
    np.testing.assert_allclose(error(fit.x), 0, atol=1e-7)
    return raw, data.qpos.copy()


@pytest.fixture
def adapter(address: tuple[bytes, np.ndarray]) -> Any:
    model = NativeMujocoFullBodyModel(address[0])
    model.data.qpos[:] = address[1]
    return model


def test_secondary_replaces_only_the_closing_weld_and_balances_loads(
    adapter: Any,
) -> None:
    data, model = adapter.data, adapter.model
    data.joint("RWInputX").qpos[0] += 0.001
    data.joint("SpineInputX").qfrc_applied[0] = 1
    runner = FlexContact(adapter, default_bushing())
    step = runner.step()
    assert not data.eq_active[model.equality("native_grip").id]
    assert data.ncon == 0 and model.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT
    assert data.time == pytest.approx(0.00025)
    assert data.joint("SpineInputX").qfrc_applied[0] == 1
    assert np.linalg.norm(step.grip.force_n) > 1
    assert np.linalg.norm(step.grip.moment_nm) > 0.1
    np.testing.assert_allclose(step.stiffer.force_n, 2 * step.grip.force_n, atol=1e-8)
    np.testing.assert_allclose(
        step.stiffer.moment_nm, 2 * step.grip.moment_nm, atol=1e-8
    )
    np.testing.assert_allclose(step.ground_n, [0, 0, 600], atol=0.02)
    np.testing.assert_allclose(
        data.xfrc_applied[:, :3].sum(axis=0), step.ground_n, atol=1e-9
    )
    assert step.contact_steps >= 10


def test_lift_and_penetration_fail_even_with_balanced_momentum(adapter: Any) -> None:
    runner = FlexContact(adapter, default_bushing())
    adapter.data.joint("TranslationInputZ").qpos[0] += 0.02
    lifted = runner.step()
    np.testing.assert_array_equal(lifted.ground_n, np.zeros(3))
    assert lifted.lift_m > 0.005 and not assess([lifted]).passed
    adapter.data.joint("TranslationInputZ").qpos[0] -= 0.03
    deep = runner.step()
    assert deep.penetration_m > 0.005 and not assess([deep]).passed


def test_prefix_balance_detects_cancelling_impulses(adapter: Any) -> None:
    runner = FlexContact(adapter, default_bushing().scaled(0.01))
    steps = [runner.step() for _ in range(32)]
    assert assess(steps).passed
    for offset in (0, 3):
        delta = np.eye(6)[offset]
        damaged = [
            replace(steps[0], impulse=steps[0].impulse + delta),
            replace(steps[1], impulse=steps[1].impulse - delta),
            *steps[2:],
        ]
        assert not assess(damaged).passed
    with pytest.raises(ValueError):
        assess([])
    with pytest.raises(ValueError):
        assess([steps[0], steps[2]])
    with pytest.raises(ValueError):
        assess([replace(steps[0], impulse=np.full(6, np.nan))])


def test_stiff_contact_and_root_actuation_rejected_before_integration(
    adapter: Any,
) -> None:
    runner = FlexContact(adapter, default_bushing())
    adapter.data.joint("HipInputX").qfrc_applied[0] = 1
    with pytest.raises(ValueError, match="unactuated"):
        runner.step()
    adapter.data.qfrc_applied.fill(0)
    adapter.contact_parameters = replace(adapter.contact_parameters, stiffness_n_m=1e8)
    with pytest.raises(ValueError, match="substeps"):
        runner.step()
    assert adapter.data.time == 0


def test_invalid_native_time_cannot_produce_evidence(adapter: Any) -> None:
    runner = FlexContact(adapter, default_bushing())
    adapter.data.time = np.nan
    with pytest.raises(ValueError, match="time"):
        runner.step()


@pytest.mark.slow
def test_one_second_driven_flexible_plant(adapter: Any) -> None:
    """Feedback-driven synthetic excursion, with no commanded pelvis or shaft load."""
    m, d = adapter.model, adapter.data
    names = adapter.native_coordinate_order
    shaft = [names.index(n) for n in adapter.passive_coordinates]
    idle = shaft + [names.index(n) for n in ROOT_COORDINATES]
    adapter.contact_parameters = replace(
        adapter.contact_parameters, stiffness_n_m=75000.0, transition_velocity_m_s=0.5
    )
    depth = (
        m.body_subtreemass[0]
        * np.linalg.norm(m.opt.gravity)
        / (4 * adapter.contact_parameters.stiffness_n_m)
    )

    def equilibrium(x: np.ndarray) -> np.ndarray:
        d.qpos[:] = x
        alignment, centre = _geometry(adapter, depth)
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        spring = (d.qfrc_bias - d.qfrc_passive)[shaft]
        return np.r_[alignment, d.subtree_com[0, :2] - centre, 0.001 * spring]

    pose = least_squares(equilibrium, d.qpos.copy(), gtol=1e-12, max_nfev=200).x
    np.testing.assert_allclose(equilibrium(pose), 0, atol=1e-7)
    runner = FlexContact(adapter, default_bushing().scaled(0.01))
    bias, ground, _ = adapter.generalized_forces(
        dict(zip(names, pose, strict=True)), dict.fromkeys(names, 0.0)
    )
    mass = 1 / np.diag(np.linalg.inv(full_mass_matrix(mj, m, d)))
    k = np.minimum(3000.0, mass * 0.02 / DT**2)
    c = np.minimum(2 * np.sqrt(k * mass), mass * 0.15 / DT)
    steps = []
    for i in range(4000):
        target = pose.copy()
        target[names.index("SpineInputX")] += 0.1 * np.sin(2 * np.pi * i / 4000) ** 3
        d.qfrc_applied[:] = bias - ground + k * (target - d.qpos) - c * d.qvel
        d.qfrc_applied[idle] = 0
        steps.append(runner.step())
    report = assess(steps)
    assert report.passed, report
