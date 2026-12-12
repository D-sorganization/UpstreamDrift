"""Tests for src.engines.physics_engines.pinocchio.python.pinocchio_physics_engine."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.engines.physics_engines.pinocchio.python import (
    pinocchio_physics_engine as engine_module,
)
from src.shared.python.core.contracts.exceptions import PreconditionError
from src.shared.python.engine_core import zvcf_adapter as zc

pytestmark = pytest.mark.unit


@pytest.fixture
def bindings_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Model the module as imported without the Pinocchio bindings."""
    monkeypatch.delattr(engine_module, "pin", raising=False)


@pytest.mark.usefixtures("bindings_unavailable")
def test_load_from_path_without_bindings_is_a_missing_requirement() -> None:
    """Loading must raise ImportError (a requirement), never NameError (#12988)."""
    engine = engine_module.PinocchioPhysicsEngine()

    with pytest.raises(ImportError, match="Pinocchio Python bindings"):
        engine._load_from_path_impl("model.urdf")

    assert engine.model is None


@pytest.mark.usefixtures("bindings_unavailable")
def test_load_from_string_without_bindings_is_a_missing_requirement() -> None:
    """String loading enforces the same precondition as path loading."""
    engine = engine_module.PinocchioPhysicsEngine()

    with pytest.raises(ImportError, match="Pinocchio Python bindings"):
        engine._load_from_string_impl("<robot name='r'/>", "urdf")

    assert engine.model is None


def test_compute_zvcf_v2_symmetrizes_upper_triangular_crba(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """compute_zvcf_v2 must symmetrize pin.crba output for multi-DOF models."""
    upper_mass = np.array([[4.0, 1.5], [0.0, 2.0]])
    sym_mass = np.array([[4.0, 1.5], [1.5, 2.0]])
    fake_pin = SimpleNamespace(
        crba=lambda m, d, q: upper_mass.copy(),
    )
    monkeypatch.setattr(engine_module, "pin", fake_pin, raising=False)

    engine = engine_module.PinocchioPhysicsEngine()
    engine.model = SimpleNamespace(nq=2, nv=2, createData=lambda: object())
    engine.data = object()

    tau = np.array([1.0, 2.0])
    result = engine.compute_zvcf_v2(np.zeros(2), np.zeros(2), tau)
    np.testing.assert_allclose(result, np.linalg.solve(sym_mass, tau), atol=1e-12)


def test_compute_zvcf_v2_constrained_symmetrizes_crba(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Constrained compute_zvcf_v2 must pass symmetrized M to constraint_operators."""
    upper_mass = np.array([[4.0, 1.5], [0.0, 2.0]])
    jacobian = np.array([[1.0, -1.0]])
    fake_pin = SimpleNamespace(
        crba=lambda m, d, q: upper_mass.copy(),
        computeJointJacobians=lambda m, d, q: None,
        getConstraintsJacobian=lambda m, d, constraints, data_list: jacobian.copy(),
    )
    monkeypatch.setattr(engine_module, "pin", fake_pin, raising=False)

    engine = engine_module.PinocchioPhysicsEngine()
    engine.model = SimpleNamespace(nq=2, nv=2, createData=lambda: object())
    engine.data = object()
    engine.constraint_models = [SimpleNamespace(createData=lambda: object())]

    tau = np.array([1.0, 2.0])
    result = engine.compute_zvcf_v2(np.zeros(2), np.zeros(2), tau)
    # With J = [1, -1] (a0 == a1), (4 + 1.5 + 1.5 + 2) * a = 1 + 2 => a = 1/3.
    np.testing.assert_allclose(result, np.array([1.0 / 3.0, 1.0 / 3.0]), atol=1e-12)


def test_compute_zvcf_v2_rejects_a_non_square_actuation_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model with fewer actuators than joints cannot certify B = I_nv."""
    fake_pin = SimpleNamespace(crba=lambda m, d, q: np.eye(2))
    monkeypatch.setattr(engine_module, "pin", fake_pin, raising=False)

    engine = engine_module.PinocchioPhysicsEngine()
    engine.model = SimpleNamespace(nq=2, nv=2, nu=1, createData=lambda: object())
    engine.data = object()

    with pytest.raises(zc.ZvcfUnsupportedError, match="actuation"):
        engine.compute_zvcf_v2(np.zeros(2), np.zeros(2), np.ones(1))


def test_compute_zvcf_v2_rejects_a_non_spd_mass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An indefinite mass matrix must fail closed, never reach np.linalg.solve."""
    indefinite_upper = np.array([[1.0, 3.0], [0.0, -1.0]])
    fake_pin = SimpleNamespace(crba=lambda m, d, q: indefinite_upper.copy())
    monkeypatch.setattr(engine_module, "pin", fake_pin, raising=False)

    engine = engine_module.PinocchioPhysicsEngine()
    engine.model = SimpleNamespace(nq=2, nv=2, createData=lambda: object())
    engine.data = object()

    with pytest.raises(zc.ZvcfNonSPDError):
        engine.compute_zvcf_v2(np.zeros(2), np.zeros(2), np.ones(2))


def test_compute_zvcf_v2_rejects_an_ill_conditioned_mass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """kappa_2(M) above the ADR-0062 budget must raise the typed error."""
    fake_pin = SimpleNamespace(crba=lambda m, d, q: np.diag([1e-13, 1.0]))
    monkeypatch.setattr(engine_module, "pin", fake_pin, raising=False)

    engine = engine_module.PinocchioPhysicsEngine()
    engine.model = SimpleNamespace(nq=2, nv=2, createData=lambda: object())
    engine.data = object()

    with pytest.raises(zc.ZvcfUnsupportedError, match="condition number"):
        engine.compute_zvcf_v2(np.zeros(2), np.zeros(2), np.ones(2))


def test_compute_zvcf_keeps_the_initialization_precondition() -> None:
    """compute_zvcf carries the same DbC decorators as the other diagnostics."""
    engine = engine_module.PinocchioPhysicsEngine()
    with pytest.raises(PreconditionError):
        engine.compute_zvcf(np.zeros(1))


TWO_LINK_URDF = """<robot name="two_link">
<link name="world"/>
<link name="upper"><inertial><origin xyz="0.25 0 0"/><mass value="1.0"/>
<inertia ixx="0.01" iyy="0.03" izz="0.03" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="shoulder" type="revolute"><parent link="world"/><child link="upper"/>
<origin xyz="0 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="10" velocity="10"/></joint>
<link name="forearm"><inertial><origin xyz="0.25 0 0"/><mass value="1.0"/>
<inertia ixx="0.01" iyy="0.03" izz="0.03" ixy="0" ixz="0" iyz="0"/></inertial></link>
<joint name="elbow" type="revolute"><parent link="upper"/><child link="forearm"/>
<origin xyz="0.5 0 0"/><axis xyz="0 0 1"/><limit lower="-3" upper="3" effort="10" velocity="10"/></joint>
</robot>"""


@pytest.mark.requires_pinocchio
def test_compute_zvcf_v2_matches_coupled_mass_solve_on_real_two_dof_model() -> None:
    """A real 2-DOF model with off-diagonal inertia must solve against full M."""
    if not engine_module.PINOCCHIO_AVAILABLE or "pin" not in vars(engine_module):
        pytest.skip("Pinocchio bindings are not available")
    engine = engine_module.PinocchioPhysicsEngine()
    engine.load_from_string(TWO_LINK_URDF, "urdf")

    q, v = np.array([0.3, -0.4]), np.array([0.5, -0.2])
    engine.set_state(q, v)
    mass = engine.compute_mass_matrix()
    assert abs(mass[0, 1]) > 1e-6, "model must couple the two joints"

    tau = np.array([1.2, -0.7])
    result = engine.compute_zvcf_v2(q, v, tau)
    np.testing.assert_allclose(result, np.linalg.solve(mass, tau), atol=1e-12)
