"""Tests for src.engines.physics_engines.pinocchio.python.pinocchio_physics_engine."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.engines.physics_engines.pinocchio.python import (
    pinocchio_physics_engine as engine_module,
)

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
