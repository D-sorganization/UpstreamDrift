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

from src.shared.python.grip_contact import default_bushing
from src.shared.python.motion_matching.club_models import DRIVER, apply_club
from src.shared.python.motion_matching.execution.spec_revisions import (
    with_current_shaft,
)

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def address() -> tuple[bytes, np.ndarray]:
    """Solve a synthetic closed grip and 3 mm loading at all four supports."""
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )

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
        supports = adapter.contact_sphere_points(
            dict(zip(names, data.qpos, strict=True))
        )
        a, b = data.site("native_closure_a"), data.site("native_closure_b")
        rot = a.xmat.reshape(3, 3).T @ b.xmat.reshape(3, 3)
        return np.r_[
            a.xpos - b.xpos,
            Rotation.from_matrix(rot).as_rotvec(),
            [z - 0.003 for _, z in supports.values()],
        ]

    fit = least_squares(error, np.zeros(41), gtol=1e-13)
    np.testing.assert_allclose(error(fit.x), 0, atol=1e-7)
    return raw, data.qpos.copy()


@pytest.fixture
def adapter(address: tuple[bytes, np.ndarray]) -> Any:
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )

    model = NativeMujocoFullBodyModel(address[0])
    model.data.qpos[:] = address[1]
    return model


def test_secondary_replaces_only_the_closing_weld_and_balances_loads(
    adapter: Any,
) -> None:
    from src.engines.physics_engines.mujoco.python.flex_contact import FlexContact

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
    from src.engines.physics_engines.mujoco.python.flex_contact import (
        FlexContact,
        assess,
    )

    runner = FlexContact(adapter, default_bushing())
    adapter.data.qpos[adapter.native_coordinate_order.index("TranslationInputZ")] += (
        0.02
    )
    lifted = runner.step()
    np.testing.assert_array_equal(lifted.ground_n, np.zeros(3))
    assert lifted.lift_m > 0.005 and not assess([lifted]).passed
    adapter.data.joint("TranslationInputZ").qpos[0] -= 0.03
    deep = runner.step()
    assert deep.penetration_m > 0.005 and not assess([deep]).passed


def test_prefix_balance_detects_cancelling_impulses(adapter: Any) -> None:
    from src.engines.physics_engines.mujoco.python.flex_contact import (
        FlexContact,
        assess,
    )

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
    from src.engines.physics_engines.mujoco.python.flex_contact import FlexContact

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
    from src.engines.physics_engines.mujoco.python.flex_contact import FlexContact

    runner = FlexContact(adapter, default_bushing())
    adapter.data.time = np.nan
    with pytest.raises(ValueError, match="time"):
        runner.step()
