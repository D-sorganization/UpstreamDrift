"""OpenSim-free tests for the ``simulate`` sample buffers and integrate loop."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python.motion_matching import simulate as sim

pytestmark = pytest.mark.unit

_N_COORDS = 2
_N_ACT = 2


def _coord(j: int) -> SimpleNamespace:
    return SimpleNamespace(
        getValue=lambda state: float(state.getTime() + j),
        getSpeedValue=lambda state: 10.0 + j,
        getAccelerationValue=lambda state: 20.0 + j,
    )


def _model() -> SimpleNamespace:
    coords = [_coord(j) for j in range(_N_COORDS)]
    coord_set = SimpleNamespace(getSize=lambda: len(coords), get=coords.__getitem__)
    return SimpleNamespace(
        realizeAcceleration=lambda state: None, getCoordinateSet=lambda: coord_set
    )


def _State(t: float) -> SimpleNamespace:  # noqa: N802 -- stands in for a class
    return SimpleNamespace(getTime=lambda: t)


class _Manager:
    def __init__(self, fail_at: float | None) -> None:
        self._fail_at = fail_at

    def integrate(self, t: float) -> SimpleNamespace:
        if self._fail_at is not None and t >= self._fail_at:
            raise RuntimeError("step size underflow")
        return _State(t)


@pytest.fixture
def _fake_pose(monkeypatch: pytest.MonkeyPatch) -> None:
    pose = {
        "grip_pos": np.ones(3),
        "grip_quat": np.array([1.0, 0, 0, 0]),
        "clubhead_pos": np.full(3, 2.0),
        "clubhead_quat": np.array([0.0, 1, 0, 0]),
    }
    monkeypatch.setattr(sim, "extract_full_pose", lambda state, model: pose)


def _run(fail_at: float | None) -> tuple[dict[str, Any], sim._SampleBuffers]:
    controller = SimpleNamespace(
        get_theta=lambda: np.ones((_N_ACT, sim.COEFFS_PER_JOINT))
    )
    time_grid = np.arange(5, dtype=np.float64) * 0.1
    bufs = sim._SampleBuffers.allocate(time_grid.size, _N_COORDS, _N_ACT)
    meta = sim._integrate(
        _Manager(fail_at), _model(), _State(0.0), controller, time_grid, bufs
    )
    return meta, bufs


def test_sample_buffers_shapes_and_nan_padding() -> None:
    bufs = sim._SampleBuffers.allocate(4, 3, 2)
    assert bufs.q.shape == (4, 3) and bufs.tau.shape == (4, 2)
    assert bufs.grip.shape == (4, 3) and bufs.club_quat.shape == (4, 4)
    bufs = sim._SampleBuffers(**{k: np.zeros_like(v) for k, v in vars(bufs).items()})
    bufs.fill_nan_from(2)
    for buf in vars(bufs).values():
        assert not np.isnan(buf[:2]).any() and np.isnan(buf[2:]).all()
    with pytest.raises(ValueError, match="non-negative"):
        sim._SampleBuffers.allocate(-1, 3, 2)


@pytest.mark.usefixtures("_fake_pose")
def test_integrate_records_every_sample() -> None:
    meta, bufs = _run(fail_at=None)
    assert meta == {}
    np.testing.assert_allclose(bufs.q[:, 0], np.arange(5) * 0.1)
    np.testing.assert_allclose(bufs.qdd[:, 1], 21.0)
    np.testing.assert_allclose(bufs.tau[0], 1.0)  # constant term only at t=0
    np.testing.assert_allclose(bufs.club, 2.0)


@pytest.mark.usefixtures("_fake_pose")
def test_integrator_failure_pads_unrecorded_samples_with_nan() -> None:
    meta, bufs = _run(fail_at=0.25)
    assert meta == {"integrator_error": "step size underflow"}
    assert not np.isnan(bufs.q[:3]).any()
    for buf in vars(bufs).values():
        assert np.isnan(buf[3:]).all()


def test_step_count_and_theta_and_shape_contracts() -> None:
    assert sim._step_count(1.0, 0.001) == 1000
    assert sim._step_count(1.0, 0.3) == 4
    shape = (2, sim.COEFFS_PER_JOINT)
    assert sim._coerce_theta(np.zeros(2 * shape[1]), shape).shape == shape
    with pytest.raises(ValueError, match="expected"):
        sim._coerce_theta(np.zeros((3, sim.COEFFS_PER_JOINT)), shape)
    with pytest.raises(ValueError, match="2D"):
        sim._check_controller_shape(np.zeros(3), 1)
    with pytest.raises(ValueError, match="columns"):
        sim._check_controller_shape(np.zeros((1, 3)), 1)
    with pytest.raises(ValueError, match="actuators"):
        sim._check_controller_shape(np.zeros((2, sim.COEFFS_PER_JOINT)), 1)
