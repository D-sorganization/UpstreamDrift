"""Named joint and passive shaft contracts for #17953."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.club_models import DRIVER, apply_club
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.execution.spec_revisions import (
    with_current_shaft,
)
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    ROOT_COORDINATES,
)

mj = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


@pytest.fixture(scope="module", params=[41, 44])
def adapter(request: pytest.FixtureRequest) -> Any:
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )

    if request.param == 41:
        path = (
            Path(__file__).resolve().parents[4]
            / "docs/development/full_body_models/full_body_spec_v1.json"
        )
        spec = with_current_shaft(apply_club(json.loads(path.read_bytes()), DRIVER))
    else:
        spec = reference_spec("driver")
    model = NativeMujocoFullBodyModel(json.dumps(spec).encode())
    assert model.model.nv == request.param + len(model.passive_coordinates)
    return model


def test_round_trip_uses_compiled_names_not_spec_offsets(adapter: Any) -> None:
    from src.engines.physics_engines.mujoco.python.flex_plant import NamedFlexPlant

    plant = NamedFlexPlant(adapter)
    assert plant.names == tuple(adapter.coordinate_order)
    assert plant.names != adapter.native_coordinate_order
    idle = set(ROOT_COORDINATES).union(adapter.passive_coordinates)
    assert plant.controls == tuple(n for n in plant.names if n not in idle)
    q = {n: i / 1000 for i, n in enumerate(reversed(plant.names), 1)}
    v = {n: -x for n, x in q.items()}
    effort = {n: x if n in plant.controls else 0.0 for n, x in q.items()}
    adapter.data.qfrc_applied.fill(9.0)
    plant.set_state(q, v)
    plant.command(effort)
    for n in plant.names:
        joint = adapter.data.joint(n)
        assert joint.qpos[0] == q[n]
        assert joint.qvel[0] == v[n]
        assert joint.qfrc_applied[0] == effort[n]
    old_q, old_v = plant.state()
    assert tuple(old_q) == plant.names
    assert (old_q, old_v) == (q, v)
    mj.mj_step(adapter.model, adapter.data)
    assert plant.state() != (old_q, old_v)
    assert old_q == q and old_v == v


def test_bad_commands_and_states_leave_the_plant_untouched(adapter: Any) -> None:
    from src.engines.physics_engines.mujoco.python.flex_plant import NamedFlexPlant

    plant = NamedFlexPlant(adapter)
    zeros = dict.fromkeys(plant.names, 0.0)
    plant.set_state(dict.fromkeys(plant.names, 0.01), zeros)
    before = plant.state()
    applied = adapter.data.qfrc_applied.copy()
    for name in (*ROOT_COORDINATES, *adapter.passive_coordinates):
        with pytest.raises(ValueError, match="unactuated"):
            plant.command({**zeros, name: 1e-15})
    for bad in ({"typo": 1.0}, {plant.controls[0]: np.nan}, {plant.names[0]: np.inf}):
        with pytest.raises(ValueError):
            plant.command({**zeros, **bad})
        with pytest.raises(ValueError):
            plant.set_state(zeros, {**zeros, **bad})
        with pytest.raises(ValueError):
            plant.set_state({**zeros, **bad}, zeros)
    with pytest.raises(ValueError):
        plant.command({})
    assert plant.state() == before
    np.testing.assert_array_equal(adapter.data.qfrc_applied, applied)


def test_passive_shaft_converges_with_native_steps() -> None:
    from src.engines.physics_engines.mujoco.python.flex_plant import shaft_step_halving

    result = shaft_step_halving()
    assert result.coarse_peak_m_s > 0.1
    assert result.fine_peak_m_s > 0.1
    assert result.relative_peak_error < 0.01
    assert result.trajectory_rms_m < 0.002
    assert result.passed


def test_refuse_damaged_joint_inventories(
    adapter: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.engines.physics_engines.mujoco.python.flex_plant import NamedFlexPlant

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "coordinate_order", adapter.coordinate_order[:-1])
        with pytest.raises(ValueError, match="inventory"):
            NamedFlexPlant(adapter)
    for shaft in (
        (),
        adapter.passive_coordinates[:-1],
        adapter.passive_coordinates * 2,
    ):
        monkeypatch.setattr(adapter, "passive_coordinates", shaft)
        with pytest.raises(ValueError, match="shaft"):
            NamedFlexPlant(adapter)


def test_convergence_bounds_are_strict_and_reject_invalid_evidence() -> None:
    from src.engines.physics_engines.mujoco.python.flex_plant import ShaftConvergence

    assert not ShaftConvergence(99.0, 100.0, 0.0).passed
    assert not ShaftConvergence(1.0, 1.0, 0.002).passed
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            ShaftConvergence(1.0, bad, 0.0)
        with pytest.raises(ValueError):
            ShaftConvergence(bad, 1.0, 0.0)
    for bad in (-0.01, np.inf, np.nan):
        with pytest.raises(ValueError):
            ShaftConvergence(1.0, 1.0, bad)
