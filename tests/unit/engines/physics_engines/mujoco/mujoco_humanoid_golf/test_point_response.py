"""Fixed-state response of an offset point on a moving two-link chain."""

from unittest.mock import patch

import mujoco as mj
import numpy as np
import pytest

from src.engines.common.directional_authority import Authority
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf import (
    point_response,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.manipulability import (
    ManipulabilityAnalyzer,
)
from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.rigid_body_dynamics.induced_acceleration import (
    MuJoCoInducedAccelerationAnalyzer,
)
from src.shared.python.core.numerical_constants import EPSILON_FINITE_DIFF_JACOBIAN

pytestmark = pytest.mark.unit
OFFSET = np.array([0.4, 0.1, 0.0])


def _chain(
    extra: str = "", constraint: str = "", *, arm_axis: str = "0 1 0"
) -> mj.MjData:
    model = mj.MjModel.from_xml_string(f"""
    <mujoco>
      <worldbody>
        {extra}
        <body name="arm">
          <joint axis="{arm_axis}" damping=".2"/>
          <geom type="sphere" size=".1" mass="2"/>
          <body name="club" pos=".5 0 0">
            <joint name="wrist" axis="0 0 1"/>
            <geom type="sphere" size=".1" mass="1"/>
            <site pos=".4 .1 0"/>
          </body>
        </body>
      </worldbody>
      {constraint}
    </mujoco>""")
    data = mj.MjData(model)
    data.qpos[:] = 0.4, -0.3
    data.qvel[:] = -0.7, 1.1
    return data


def _site_acceleration(torque: np.ndarray) -> np.ndarray:
    data = _chain()
    model = data.model
    data.qfrc_applied[:] = torque
    mj.mj_forward(model, data)
    mj.mj_rnePostConstraint(model, data)
    acc = np.empty(6)
    mj.mj_objectAcceleration(model, data, mj.mjtObj.mjOBJ_SITE, 0, acc, 0)
    return acc[3:] + model.opt.gravity


def _check_columns(columns: np.ndarray, basis: np.ndarray) -> None:
    step = EPSILON_FINITE_DIFF_JACOBIAN
    probes = [
        (_site_acceleration(b * step) - _site_acceleration(-b * step)) / (2 * step)
        for b in basis.T
    ]
    np.testing.assert_allclose(columns, np.column_stack(probes), atol=step)


def test_point_response_matches_independent_site_accelerations() -> None:
    data = _chain()
    data.qfrc_applied[:] = 3, 4
    data.qacc[:] = 17
    state = point_response.PointResponse(data, "club", OFFSET)
    assert state.status == "supported"
    basis = np.array([[1.0, 0.3, 0.0], [0.0, -0.5, 1.0]])
    _check_columns(state.columns(basis), basis)
    np.testing.assert_allclose(state.drift, _site_acceleration(np.zeros(2)))
    np.testing.assert_allclose(
        state.drift + state.columns(basis)[:, 1], _site_acceleration(basis[:, 1])
    )
    np.testing.assert_array_equal(data.qfrc_applied, [3, 4])
    np.testing.assert_array_equal(data.qacc, [17, 17])


def test_queries_share_factorization_and_jacobian_without_aliasing() -> None:
    data = _chain()
    with (
        patch.object(mj, "mj_fwdPosition", wraps=mj.mj_fwdPosition) as position,
        patch.object(mj, "mj_jac", wraps=mj.mj_jac) as jacobian,
    ):
        state = point_response.PointResponse(data, "club", OFFSET)
        original = state.jacobian
        state.jacobian[:] = 0
        for basis in (np.eye(2), np.ones((2, 1))):
            expected = original @ state.solve(basis)
            np.testing.assert_allclose(state.columns(basis), expected)
        assert np.any(original)
        position.assert_called_once()
        jacobian.assert_called_once()


@pytest.mark.parametrize("field", ["qpos", "qvel", "qfrc_applied", "qacc_warmstart"])
def test_mutated_state_cannot_be_reused(field: str) -> None:
    data = _chain()
    state = point_response.PointResponse(data, "club", OFFSET)
    getattr(data, field)[0] += 0.1
    with pytest.raises(RuntimeError, match="stale"):
        state.columns(np.eye(2))
    with pytest.raises(RuntimeError, match="stale"):
        _ = state.jacobian
    with pytest.raises(RuntimeError, match="stale"):
        _ = state.drift
    with pytest.raises(RuntimeError, match="stale"):
        _ = state.position
    with pytest.raises(RuntimeError, match="stale"):
        state.linearity_breakdowns(np.eye(2), np.zeros((3, 2)), tolerance=0)


@pytest.mark.parametrize(
    "data",
    [
        _chain('<geom type="plane" size="1 1 .1"/>'),
        _chain(constraint='<equality><joint joint1="wrist"/></equality>'),
    ],
)
def test_no_free_space_fallback_for_contact_or_equality(data: mj.MjData) -> None:
    state = point_response.PointResponse(data, "club", OFFSET)
    assert state.status == "unsupported"
    with pytest.raises(RuntimeError, match="unsupported"):
        state.columns(np.eye(2))
    with pytest.raises(RuntimeError, match="unsupported"):
        _ = state.drift


@pytest.mark.parametrize(
    "basis",
    [
        np.ones(2),
        np.eye(3),
        np.empty((2, 0)),
        np.full((2, 1), np.nan),
        np.eye(2, dtype=bool),
    ],
)
def test_invalid_load_columns(basis: np.ndarray) -> None:
    state = point_response.PointResponse(_chain(), "club", OFFSET)
    with pytest.raises(ValueError):
        state.solve(basis)


def test_invalid_point_or_state() -> None:
    data = _chain()
    with pytest.raises(ValueError):
        point_response.PointResponse(data, "missing", OFFSET)
    with pytest.raises(ValueError):
        point_response.PointResponse(data, "club", [0, np.inf, 1])
    data.qpos[0] = np.nan
    with pytest.raises(ValueError):
        point_response.PointResponse(data, "club", OFFSET)


def _authority(
    data: mj.MjData, state: point_response.PointResponse, basis: np.ndarray
) -> Authority:
    return MuJoCoInducedAccelerationAnalyzer(data.model, data).compute_point_authority(
        state,
        basis=basis,
        joints=("arm", "wrist"),
        bounds=np.array([[-2, 1], [-1, 3]]),
        world_direction=np.array([0.0, 0.0, 1.0]),
    )


def test_shared_authority_and_metrics_at_offset_site() -> None:
    data = _chain()
    mj.mj_forward(data.model, data)
    metrics = ManipulabilityAnalyzer(data.model, data)
    basis = np.array([[1.0, 0.3], [0.0, -0.5]])
    with (
        patch.object(mj, "mj_fwdPosition", wraps=mj.mj_fwdPosition) as position,
        patch.object(mj, "mj_jac", wraps=mj.mj_jac) as jacobian,
        patch.object(mj, "mj_forward", side_effect=AssertionError),
        patch.object(mj, "mj_jacBody", side_effect=AssertionError),
        patch.object(np.linalg, "solve", side_effect=AssertionError),
    ):
        state = point_response.PointResponse(data, "club", OFFSET)
        result = _authority(data, state, basis)
        measured = metrics.compute_point_metrics(state)
        assert measured is not None and measured.body_name == "club"
        np.testing.assert_allclose(
            measured.velocity_ellipsoid.center, data.site_xpos[0]
        )
        np.testing.assert_allclose(measured.J_trans, state.jacobian)
        np.testing.assert_allclose(
            _authority(data, state, np.eye(2)).columns @ basis, result.columns
        )
        position.assert_called_once()
        jacobian.assert_called_once()

    _check_columns(result.columns, basis)
    np.testing.assert_allclose(result.leverage, result.columns[2])
    torque = np.array([0.5, -0.3])
    np.testing.assert_allclose(
        state.drift + result.columns @ torque, _site_acceleration(basis @ torque)
    )


def test_body_origin_agrees_with_legacy_analyzers() -> None:
    # Excite all three components for a relative comparison, including lateral motion.
    data = _chain(arm_axis="1 2 3")
    mj.mj_forward(data.model, data)
    iaa = MuJoCoInducedAccelerationAnalyzer(data.model, data)
    metrics = ManipulabilityAnalyzer(data.model, data)
    components = iaa.compute_task_space_components("club")
    assert components is not None
    legacy = metrics.compute_metrics("club")
    assert legacy is not None
    state = point_response.PointResponse(data, "club", np.zeros(3))
    shared = metrics.compute_point_metrics(state)
    assert shared is not None
    np.testing.assert_allclose(shared.mobility_matrix, legacy.mobility_matrix)
    np.testing.assert_allclose(
        shared.velocity_ellipsoid.center, legacy.velocity_ellipsoid.center
    )
    np.testing.assert_allclose(state.drift, components["total"])
    np.testing.assert_allclose(
        state.drift, components["gravity"] + components["velocity"]
    )
    torque = np.array([1.0, -0.25])
    control = iaa.compute_components(torque)["control"]
    np.testing.assert_allclose(
        _authority(data, state, np.eye(2)).columns @ torque, legacy.J_trans @ control
    )


@pytest.mark.parametrize("mode", ["unsupported", "stale", "foreign"])
def test_analyzers_reject_unusable_point_response(mode: str) -> None:
    data = _chain('<geom type="plane" size="1 1 .1"/>' if mode == "unsupported" else "")
    state = point_response.PointResponse(data, "club", OFFSET)
    if mode == "foreign":
        data = mj.MjData(data.model)
    elif mode == "stale":
        data.qvel[0] += 1
    else:
        assert state.status == "unsupported"
    error = ValueError if mode == "foreign" else RuntimeError
    with pytest.raises(error, match=mode):
        _authority(data, state, np.eye(2))
    with pytest.raises(error, match=mode):
        ManipulabilityAnalyzer(data.model, data).compute_point_metrics(state)


def test_linearity_sweep_flags_only_deviating_loads() -> None:
    state = point_response.PointResponse(_chain(), "club", OFFSET)
    loads = np.array([[0.0, 0.5, 1.0, 1.5], [0.0, 0.2, 0.4, 0.6]])
    actual = np.column_stack([_site_acceleration(load) for load in loads.T])
    tol = EPSILON_FINITE_DIFF_JACOBIAN
    assert state.linearity_breakdowns(loads, actual, tolerance=tol) == ()
    actual[1, [1, 3]] += 2 * tol
    assert state.linearity_breakdowns(loads, actual, tolerance=tol) == (1, 3)
    for invalid in (np.nan, -1, True):
        with pytest.raises(ValueError):
            state.linearity_breakdowns(loads, actual, tolerance=invalid)
    for invalid_sample in (actual[:, :1], actual * np.nan, actual.astype(bool)):
        with pytest.raises(ValueError):
            state.linearity_breakdowns(loads, invalid_sample, tolerance=tol)
