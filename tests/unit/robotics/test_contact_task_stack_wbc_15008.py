"""Failing-first tests for contact-consistent hierarchical WBC (epic #15008).

Slice #15012: ``wbc_controller`` recovers torque from an equality imposed on
every row of ``M a + h = S^T tau + J_c^T lambda``, so any contact zeroes the
torques, and its hierarchical mode keeps only the last level.  These tests pin
the contact-consistent replacement: torque is the decision variable, the
``zvcf/2`` control term is reported apart from the zero-torque term, and every
task level is enforced in the null space of the levels above it.

Every fixture is a deterministic ``np.float64`` 3-DOF plant with one holonomic
contact and the canonical ``z_up_rh`` gravity vector (``g_z = -9.80665``).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.robotics.control.whole_body.contact_task_stack_wbc import (
    TaskSpec,
    UnilateralContactViolationError,
    WbcContractError,
    WbcPlantState,
    solve_contact_hierarchical_wbc,
)

pytestmark = pytest.mark.unit

_G_Z = -9.80665


def _stance_plant(
    qvel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    jdot_qvel: float = 0.0,
) -> WbcPlantState:
    """Return the 3-DOF stance plant with one holonomic contact on DOF 0."""
    mass = np.array(
        [[50.0, 10.0, 5.0], [10.0, 8.0, 2.0], [5.0, 2.0, 4.0]], dtype=np.float64
    )
    bias = -_G_Z * np.array([50.0, 10.0, 5.0], dtype=np.float64)
    actuation = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    j_c = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    return WbcPlantState(
        mass_matrix=mass,
        bias_forces=bias,
        actuation_matrix=actuation,
        qvel=np.array(qvel, dtype=np.float64),
        contact_jacobian=j_c,
        contact_jdot_qvel=np.array([jdot_qvel], dtype=np.float64),
        unilateral_normal_indices=(0,),
    )


def _posture(desired: tuple[float, float], name: str = "posture") -> TaskSpec:
    return TaskSpec(
        name=name,
        jacobian=np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        desired_acc=np.array(desired, dtype=np.float64),
        jdot_qvel=np.zeros(2, dtype=np.float64),
    )


def test_ac01_crouched_stance_nonzero_torques_and_eom_closure() -> None:
    plant = _stance_plant()
    res = solve_contact_hierarchical_wbc(plant, (_posture((0.0, 0.0)),))
    assert np.linalg.norm(res.joint_torques) > 100.0
    np.testing.assert_allclose(res.joint_torques, [98.0665, 49.03325], atol=1e-11)
    np.testing.assert_allclose(res.contact_forces, [490.3325], atol=1e-11)
    np.testing.assert_allclose(res.qacc, [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(res.eom_residual, [0.0, 0.0, 0.0], atol=1e-11)


def test_ac02_dynamic_pushoff_contact_kinematics_and_zvcf_parity() -> None:
    plant = _stance_plant(qvel=(0.0, 0.5, -0.25), jdot_qvel=-0.4)
    res = solve_contact_hierarchical_wbc(plant, (_posture((2.0, -1.0)),))
    np.testing.assert_allclose(res.qacc, [0.4, 2.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(res.joint_torques, [116.0665, 51.03325], atol=1e-11)
    np.testing.assert_allclose(res.contact_forces, [525.3325], atol=1e-11)
    np.testing.assert_allclose(res.a_ztcf + res.a_zvcf, res.qacc, atol=1e-12)
    closure = plant.contact_jacobian @ res.qacc + plant.contact_jdot_qvel
    np.testing.assert_allclose(closure, [0.0], atol=1e-12)
    contact_power = float(res.contact_forces @ (plant.contact_jacobian @ plant.qvel))
    assert abs(contact_power) <= 1e-12


def test_ac03_hierarchical_task_stack_priority_and_projector_closure() -> None:
    plant = _stance_plant()
    t1 = TaskSpec(
        name="com_sum",
        jacobian=np.array([[0.0, 1.0, 1.0]], dtype=np.float64),
        desired_acc=np.array([3.0], dtype=np.float64),
        jdot_qvel=np.zeros(1, dtype=np.float64),
    )
    res_a = solve_contact_hierarchical_wbc(plant, (t1, _posture((0.0, 0.0))))
    res_b = solve_contact_hierarchical_wbc(plant, (t1, _posture((40.0, 40.0))))
    np.testing.assert_allclose(res_a.qacc, [0.0, 1.5, 1.5], atol=1e-12)
    np.testing.assert_allclose(res_a.joint_torques, [113.0665, 58.03325], atol=1e-11)
    np.testing.assert_allclose(t1.jacobian @ res_a.qacc, [3.0], atol=1e-12)
    np.testing.assert_allclose(t1.jacobian @ res_b.qacc, [3.0], atol=1e-12)
    assert len(res_a.nullspace_projectors) == 2
    for proj in res_a.nullspace_projectors:
        np.testing.assert_allclose(proj, proj.T, atol=1e-14)
        np.testing.assert_allclose(proj @ proj, proj, atol=1e-14)


def test_ac04_unilateral_normal_contact_pulloff_rejection() -> None:
    plant = _stance_plant()
    pull = _posture((-60.0, 0.0), name="downward_yank")
    soft = solve_contact_hierarchical_wbc(
        plant, (pull,), require_unilateral_feasibility=False
    )
    assert soft.contact_feasible is False
    np.testing.assert_allclose(soft.contact_forces, [-109.6675], atol=1e-11)
    with pytest.raises(UnilateralContactViolationError):
        solve_contact_hierarchical_wbc(
            plant, (pull,), require_unilateral_feasibility=True
        )


def test_ac05_precoercion_hygiene_and_spd_frame_guards() -> None:
    plant = _stance_plant()
    with pytest.raises(TypeError):
        TaskSpec(
            name="bad",
            jacobian=np.zeros((2, 3), dtype=np.float64),
            desired_acc=np.array([True, False], dtype=bool),
            jdot_qvel=np.zeros(2, dtype=np.float64),
        )
    with pytest.raises(WbcContractError):
        WbcPlantState(
            mass_matrix=np.eye(3, dtype=np.float64),
            bias_forces=np.array([0.0, np.nan, 0.0], dtype=np.float64),
            actuation_matrix=plant.actuation_matrix,
            qvel=plant.qvel,
            contact_jacobian=plant.contact_jacobian,
            contact_jdot_qvel=plant.contact_jdot_qvel,
        )
    with pytest.raises(WbcContractError):
        WbcPlantState(
            mass_matrix=plant.mass_matrix,
            bias_forces=plant.bias_forces,
            actuation_matrix=plant.actuation_matrix,
            qvel=plant.qvel,
            contact_jacobian=plant.contact_jacobian,
            contact_jdot_qvel=plant.contact_jdot_qvel,
            frame_id="y_up_rh",
        )
    with pytest.raises(WbcContractError):
        WbcPlantState(
            mass_matrix=np.diag([1.0, -1.0, 1.0]),
            bias_forces=plant.bias_forces,
            actuation_matrix=plant.actuation_matrix,
            qvel=plant.qvel,
            contact_jacobian=plant.contact_jacobian,
            contact_jdot_qvel=plant.contact_jdot_qvel,
        )


def test_ac06_caller_buffer_immutability_and_readonly_outputs() -> None:
    plant = _stance_plant()
    jac = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    snap = jac.tobytes()
    task = TaskSpec(
        name="hold",
        jacobian=jac,
        desired_acc=np.zeros(2, dtype=np.float64),
        jdot_qvel=np.zeros(2, dtype=np.float64),
    )
    res = solve_contact_hierarchical_wbc(plant, (task,))
    assert jac.tobytes() == snap
    assert res.joint_torques.flags.writeable is False
    assert res.qacc.flags.writeable is False
    assert res.contact_forces.flags.writeable is False
