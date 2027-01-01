"""A mean-only torque gate lets one large spike through (#14756 P7).

The default verdict is unchanged (the statistic is the owner's decision). A caller
that predeclares ``max_tolerance_pct`` gets a gate that also bounds the worst frame.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from src.shared.python.contracts import (
    ContractLevel,
    ContractViolationError,
    PreconditionError,
    get_contract_level,
    set_contract_level,
)
from src.shared.python.motion_matching.parity_report import (
    evaluate_pointwise_torque_parity,
)

pytestmark = pytest.mark.unit

FRAMES = 100
BASE_NM = 10.0


def _spike_pair() -> tuple[np.ndarray, np.ndarray]:
    """Identical torques except one frame that differs by 100 % of its reference."""
    tau_a = np.full(FRAMES, BASE_NM)
    tau_b = tau_a.copy()
    tau_b[40] = 2.0 * BASE_NM
    return tau_a, tau_b


def test_default_gate_is_mean_only_and_unchanged() -> None:
    tau_a, tau_b = _spike_pair()
    result = evaluate_pointwise_torque_parity(tau_a, tau_b, tolerance_pct=2.0)
    assert result.max_abs_diff == pytest.approx(100.0)
    assert result.mean_diff == pytest.approx(1.0)
    assert result.pass_gate is True


def test_declared_max_tolerance_rejects_a_single_spike() -> None:
    tau_a, tau_b = _spike_pair()
    result = evaluate_pointwise_torque_parity(
        tau_a, tau_b, tolerance_pct=2.0, max_tolerance_pct=10.0
    )
    assert result.max_abs_diff == pytest.approx(100.0)
    assert result.pass_gate is False


def test_declared_max_tolerance_still_passes_a_uniformly_close_pair() -> None:
    tau_a = np.full(FRAMES, BASE_NM)
    tau_b = tau_a * 1.01
    result = evaluate_pointwise_torque_parity(
        tau_a, tau_b, tolerance_pct=2.0, max_tolerance_pct=10.0
    )
    assert result.pass_gate is True


def test_max_tolerance_boundary_is_inclusive() -> None:
    tau_a, tau_b = _spike_pair()
    result = evaluate_pointwise_torque_parity(
        tau_a, tau_b, tolerance_pct=2.0, max_tolerance_pct=100.0
    )
    assert result.pass_gate is True


#: Values that are not a positive finite real; ``True`` is refused although bool is an int.
BAD_MAX_TOLERANCES = (0.0, -1.0, float("nan"), float("inf"), True, "10")


@pytest.mark.parametrize("bad", BAD_MAX_TOLERANCES)
def test_max_tolerance_must_be_a_positive_finite_real(bad: object) -> None:
    tau_a, tau_b = _spike_pair()
    with pytest.raises(ContractViolationError):
        evaluate_pointwise_torque_parity(
            tau_a,
            tau_b,
            max_tolerance_pct=bad,  # type: ignore[arg-type]
        )


@pytest.fixture
def contracts_off() -> Iterator[None]:
    """Disable decorator contracts, as ``python -O`` does, and restore the level after."""
    previous = get_contract_level()
    set_contract_level(ContractLevel.OFF)
    try:
        yield
    finally:
        set_contract_level(previous)


@pytest.mark.parametrize("bad", BAD_MAX_TOLERANCES)
@pytest.mark.usefixtures("contracts_off")
def test_max_tolerance_guard_holds_with_decorator_contracts_off(bad: object) -> None:
    tau_a, tau_b = _spike_pair()
    with pytest.raises(PreconditionError, match="max_tolerance_pct"):
        evaluate_pointwise_torque_parity(
            tau_a,
            tau_b,
            max_tolerance_pct=bad,  # type: ignore[arg-type]
        )
