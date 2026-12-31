"""Endpoint power and residual checks with synthetic SI loads and rates."""

import math

import numpy as np
import pytest

from src.shared.python.biomechanics.robertson_winter_interface_power import (
    endpoint_interface_power_w,
    segment_energy_balance_residual_w,
)
from src.shared.python.core.contracts import (
    ContractLevel,
    PreconditionError,
    get_contract_level,
    set_contract_level,
)

pytestmark = pytest.mark.unit


def test_keyword_call_with_contract_enforcement() -> None:
    saved_level = get_contract_level()
    try:
        set_contract_level(ContractLevel.ENFORCE)
        watts = endpoint_interface_power_w(
            force_n=np.array([12.0, 0, 0]),
            moment_nm=np.array([0, 2.0, 0]),
            linear_velocity_m_s=np.array([3.0, 0, 0]),
            angular_velocity_rad_s=np.array([0, -4.0, 0]),
        )
    finally:
        set_contract_level(saved_level)
    assert watts == 28


def test_integer_endpoint_loads_cannot_reverse_power_flow() -> None:
    force = np.array([12, 0, 0], dtype=np.int8)
    zero = np.zeros(3, dtype=np.int8)
    assert endpoint_interface_power_w(force, zero, force, zero) == 144
    assert endpoint_interface_power_w(zero, -force, zero, force) == -144


@pytest.mark.parametrize(
    "bad",
    [
        np.array([np.nan, 0, 0]),
        np.array([0, np.inf, 0]),
        np.ones(3, dtype=bool),
        np.array([10**400, 0, 0], dtype=object),
        np.ones((3, 1)),
    ],
)
def test_invalid_endpoint_vectors_raise_a_precondition_error(bad: np.ndarray) -> None:
    vector = np.ones(3)
    with pytest.raises(PreconditionError):
        endpoint_interface_power_w(bad, vector, vector, vector)


@pytest.mark.parametrize("value", [True, math.nan, math.inf, 10**400])
def test_invalid_power_cannot_enter_a_segment_balance(value: float) -> None:
    with pytest.raises(PreconditionError):
        segment_energy_balance_residual_w(
            mechanical_energy_rate_w=1, interface_power_w=value, external_power_w=0
        )


@pytest.mark.parametrize("common", [0, 8.0, 1e16])
def test_balance_resolves_external_and_actuator_power_after_cancellation(
    common: float,
) -> None:
    residual = segment_energy_balance_residual_w(
        mechanical_energy_rate_w=common,
        interface_power_w=common,
        external_power_w=3.0,
        actuator_power_w=-0.5,
    )
    assert residual == -2.5
