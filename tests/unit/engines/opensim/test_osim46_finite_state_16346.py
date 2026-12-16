"""Failing-first tests for the #16346 AC-04 finite-state and stage guard.

Offline, no mocks, no native OpenSim runtime: the guard is a pure contract that
runs before any state is pushed into a realized ``SimTK::State``.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.engines.physics_engines.opensim.python import osim46_state_contract
from src.engines.physics_engines.opensim.python.osim46_plugin_contract import (
    OpenSim46ContractError,
)
from src.engines.physics_engines.opensim.python.osim46_state_contract import (
    STAGE_RANKS,
    OpenSim46NumericError,
    OpenSimNonFiniteStateError,
    OpenSimStageViolationError,
    ValidatedOpenSimState,
    validate_finite_opensim_state,
)

pytestmark = pytest.mark.unit


def _qut() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array([0.0, 0.25, -0.5], dtype=np.float64),
        np.array([0.1, -0.2, 0.3], dtype=np.float64),
        np.array([10.0, -2.5, 4.0], dtype=np.float64),
    )


def test_valid_state_returns_frozen_read_only_copies() -> None:
    q, u, tau = _qut()
    q_orig = q.copy()
    state = validate_finite_opensim_state(0.05, q, u, tau, 4, 4)
    assert isinstance(state, ValidatedOpenSimState)
    assert state.time_s == 0.05
    for arr in (state.q, state.u, state.tau):
        assert arr.dtype == np.float64
        assert arr.flags.writeable is False
    np.testing.assert_array_equal(state.q, q_orig)
    # The caller's buffer stays writeable and unshared.
    assert q.flags.writeable is True
    q[0] = 9.0
    assert state.q[0] == 0.0
    with pytest.raises(AttributeError):
        state.time_s = 1.0  # type: ignore[misc]


def test_integer_and_list_inputs_coerce_to_float64() -> None:
    state = validate_finite_opensim_state(0, [1, 2], [0, 0], [3, 4], 2, 1)
    assert state.q.dtype == np.float64 and state.time_s == 0.0
    assert state.realized_stage_rank == 2


@pytest.mark.parametrize("bad_time", [True, np.bool_(False)])
def test_bool_time_rejected_before_coercion(bad_time: object) -> None:
    q, u, tau = _qut()
    with pytest.raises(OpenSim46NumericError, match="time_s"):
        validate_finite_opensim_state(bad_time, q, u, tau, 4, 4)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["q", "u", "tau"])
def test_bool_arrays_rejected_before_coercion(field: str) -> None:
    arrays = dict(zip(("q", "u", "tau"), _qut(), strict=True))
    arrays[field] = np.array([True, False, True])
    with pytest.raises(OpenSim46NumericError, match=field):
        validate_finite_opensim_state(
            0.0, realized_stage_rank=4, required_stage_rank=4, **arrays
        )


def test_bool_elements_in_list_rejected() -> None:
    q, u, tau = _qut()
    with pytest.raises(OpenSim46NumericError, match="q"):
        validate_finite_opensim_state(0.0, [True, 0.0, 1.0], u, tau, 4, 4)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", ["q", "u", "tau"])
def test_non_finite_arrays_rejected(field: str, bad: float) -> None:
    arrays = dict(zip(("q", "u", "tau"), _qut(), strict=True))
    arrays[field] = np.array([0.0, bad, 0.0])
    with pytest.raises(OpenSimNonFiniteStateError, match=field):
        validate_finite_opensim_state(
            0.0, realized_stage_rank=4, required_stage_rank=4, **arrays
        )


@pytest.mark.parametrize("bad_time", [float("nan"), float("inf")])
def test_non_finite_time_rejected(bad_time: float) -> None:
    q, u, tau = _qut()
    with pytest.raises(OpenSimNonFiniteStateError, match="time_s"):
        validate_finite_opensim_state(bad_time, q, u, tau, 4, 4)


def test_non_numeric_and_non_vector_inputs_rejected() -> None:
    q, u, tau = _qut()
    with pytest.raises(OpenSim46NumericError, match="q"):
        validate_finite_opensim_state(0.0, np.array(["a", "b"]), u, tau, 4, 4)
    with pytest.raises(OpenSim46NumericError, match="q"):
        validate_finite_opensim_state(0.0, np.zeros((2, 2)), u, tau, 4, 4)
    with pytest.raises(OpenSim46NumericError, match="time_s"):
        validate_finite_opensim_state("0.1", q, u, tau, 4, 4)  # type: ignore[arg-type]


def test_speed_dimension_must_match_coordinates() -> None:
    q, _u, tau = _qut()
    with pytest.raises(OpenSim46NumericError, match="u"):
        validate_finite_opensim_state(0.0, q, np.zeros(2), tau, 4, 4)


def test_stage_violation_rejected() -> None:
    q, u, tau = _qut()
    with pytest.raises(OpenSimStageViolationError, match="Time"):
        validate_finite_opensim_state(
            0.0, q, u, tau, realized_stage_rank=1, required_stage_rank=4
        )


@pytest.mark.parametrize("rank", [-1, 10, True, 2.0])
def test_stage_rank_must_be_a_simtk_stage(rank: object) -> None:
    q, u, tau = _qut()
    with pytest.raises(OpenSimStageViolationError):
        validate_finite_opensim_state(0.0, q, u, tau, rank, 0)  # type: ignore[arg-type]


def test_stage_ranks_match_simtk_ordering() -> None:
    assert STAGE_RANKS["Topology"] == 1 and STAGE_RANKS["Dynamics"] == 7
    assert STAGE_RANKS["Acceleration"] == 8 and len(STAGE_RANKS) == 10
    assert list(STAGE_RANKS.values()) == sorted(STAGE_RANKS.values())


def test_errors_share_the_16346_contract_base() -> None:
    for err in (
        OpenSim46NumericError,
        OpenSimNonFiniteStateError,
        OpenSimStageViolationError,
    ):
        assert issubclass(err, OpenSim46ContractError)


def test_module_never_imports_opensim_eagerly() -> None:
    tree = ast.parse(Path(osim46_state_contract.__file__).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] != "opensim" for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "opensim"
