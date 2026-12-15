"""Adapter-boundary convention normalizers for cross-engine parity (#15794)."""

import numpy as np
import pytest

from src.shared.python.physics.cross_engine_conventions import (
    StateOrderingParityError,
    WrenchConventionParityError,
    canonicalize_plucker_wrench,
    canonicalize_position,
    canonicalize_quaternion,
)
from src.shared.python.physics.cross_engine_parity_contract import (
    CrossEngineParityContractError,
)

_RZ90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_errors_are_parity_contract_errors() -> None:
    assert issubclass(StateOrderingParityError, CrossEngineParityContractError)
    assert issubclass(WrenchConventionParityError, CrossEngineParityContractError)


def test_xyzw_quaternion_maps_to_positive_hemisphere_wxyz() -> None:
    q = canonicalize_quaternion(np.array([0.0, 0.0, 0.0, -1.0]), order="xyzw")
    assert np.allclose(q, [1.0, 0.0, 0.0, 0.0], atol=1e-12)
    half = np.sqrt(0.5)
    q = canonicalize_quaternion(np.array([half, 0.0, 0.0, -half]), order="xyzw")
    assert np.allclose(q, [half, -half, 0.0, 0.0], atol=1e-12)
    q = canonicalize_quaternion(np.array([-half, 0.0, half, 0.0]), order="wxyz")
    assert np.allclose(q, [half, 0.0, -half, 0.0], atol=1e-12)


def test_unknown_quaternion_order_rejected() -> None:
    with pytest.raises(StateOrderingParityError):
        canonicalize_quaternion(np.array([1.0, 0.0, 0.0, 0.0]), order="zyxw")


def test_y_up_position_rotates_to_z_up_right_handed() -> None:
    p = canonicalize_position(np.array([1.0, 2.0, 3.0]), frame_id="y_up_rh")
    assert np.allclose(p, [1.0, -3.0, 2.0], atol=1e-12)
    up = canonicalize_position(np.array([0.0, 1.0, 0.0]), frame_id="y_up_rh")
    assert np.allclose(up, [0.0, 0.0, 1.0], atol=1e-12)
    same = canonicalize_position(np.array([1.0, 2.0, 3.0]), frame_id="z_up_rh")
    assert np.allclose(same, [1.0, 2.0, 3.0], atol=0.0)
    with pytest.raises(StateOrderingParityError):
        canonicalize_position(np.array([1.0, 2.0, 3.0]), frame_id="z_up_lh")


def test_torque_first_wrench_reorders_to_force_first() -> None:
    w = canonicalize_plucker_wrench(
        np.array([0.5, -0.2, 1.1, 10.0, 0.0, -50.0]), order="torque_first"
    )
    assert np.allclose(w, [10.0, 0.0, -50.0, 0.5, -0.2, 1.1], atol=0.0)


def test_wrench_frame_change_preserves_se3_power() -> None:
    w_body = np.array([10.0, 0.0, -50.0, 0.5, -0.2, 1.1])
    p_wb = np.array([0.2, -0.3, 0.8])
    w_world = canonicalize_plucker_wrench(
        w_body, order="force_first", R_wb=_RZ90, p_wb=p_wb
    )
    v_body = np.array([0.4, -0.1, 0.2, 0.3, 0.5, -0.4])  # [v, omega]
    omega_w = _RZ90 @ v_body[3:]
    v_world = np.concatenate([_RZ90 @ v_body[:3] + np.cross(p_wb, omega_w), omega_w])
    power_b = float(v_body @ w_body)
    assert abs(float(v_world @ w_world) - power_b) <= 1e-12 * max(1.0, abs(power_b))
    assert np.allclose(w_world[:3], _RZ90 @ w_body[:3], atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"R_wb": _RZ90},
        {"p_wb": np.zeros(3)},
        {"R_wb": 2.0 * _RZ90, "p_wb": np.zeros(3)},
        {"R_wb": np.diag([1.0, 1.0, -1.0]), "p_wb": np.zeros(3)},
    ],
)
def test_bad_frame_change_rejected(kwargs: dict) -> None:
    with pytest.raises(WrenchConventionParityError):
        canonicalize_plucker_wrench(np.zeros(6), order="force_first", **kwargs)


def test_unknown_wrench_order_and_shape_rejected() -> None:
    with pytest.raises(WrenchConventionParityError):
        canonicalize_plucker_wrench(np.zeros(6), order="spatial")
    with pytest.raises(CrossEngineParityContractError):
        canonicalize_plucker_wrench(np.zeros(5), order="force_first")


@pytest.mark.parametrize(
    "bad",
    [
        [True, 0.0, 0.0, 0.0, 0.0, 0.0],
        [np.bool_(False), 0.0, 0.0, 0.0, 0.0, 0.0],
        np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([np.inf, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.zeros(6, dtype=bool),
        np.zeros(6, dtype=np.float32),
    ],
)
def test_bool_nonfinite_and_non_float64_rejected_pre_coercion(bad: object) -> None:
    with pytest.raises(CrossEngineParityContractError):
        canonicalize_plucker_wrench(bad, order="force_first")  # type: ignore[arg-type]


def test_inputs_are_not_mutated() -> None:
    q = np.array([0.0, 0.0, 0.0, -1.0])
    canonicalize_quaternion(q, order="xyzw")
    assert np.array_equal(q, [0.0, 0.0, 0.0, -1.0])
