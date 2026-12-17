"""Failing-first DbC suite for the SHOW-C5 closure kernel (#14561)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from src.shared.python.contracts import (
    ContractLevel,
    ContractViolationError,
    get_contract_level,
    set_contract_level,
)
from src.shared.python.impact_optimization.pareto_rollback_closure import (
    DECOMPOSITION_CONTRACT,
    C5RungOutcome,
    RollbackConfig,
    build_c5_closure_receipt,
    evaluate_rung_rollback,
    extract_speed_deviation_pareto,
)

pytestmark = pytest.mark.unit

MPH = 0.44704
_OK = {"accepted": True, "rom_ok": True, "torque_ok": True, "face_ok": True}


@pytest.fixture(params=["default", "off"])
def contract_level(request: pytest.FixtureRequest) -> Iterator[None]:
    """Run once as configured and once with ``require``/``ensure`` off (as ``-O``)."""
    previous = get_contract_level()
    if request.param == "off":
        set_contract_level(ContractLevel.OFF)
    try:
        yield
    finally:
        set_contract_level(previous)


def _rung(idx: int, mph: float, dev: float, **flags: bool) -> C5RungOutcome:
    return C5RungOutcome(
        rung_index=idx,
        target_speed_mps=mph * MPH,
        club_speed_mps=mph * MPH,
        deviation_norm=dev,
        **{**_OK, **flags},
    )


def _receipt(front, sides=("hip_ir:upper[cited:iso]",), contract=None):
    return build_c5_closure_receipt(
        pareto_front=front,
        warm_start_verified=True,
        rollback_guard_verified=True,
        binding_sides=sides,
        unchecked_rom_joints=("wrist_dev",),
        decomposition_contract=contract or DECOMPOSITION_CONTRACT,
    )


def _rollback(cand_theta, outcome, delta=0.4, count=0, cfg=None, last=None):
    return evaluate_rung_rollback(
        last_accepted_theta=np.array([0.1, -0.2]) if last is None else last,
        candidate_theta=np.asarray(cand_theta),
        candidate_outcome=outcome,
        delta_curr=delta,
        consecutive_rollbacks=count,
        config=cfg or RollbackConfig(),
    )


def test_pareto_filters_dominated_and_infeasible_rungs() -> None:
    rungs = (
        _rung(0, 100.0, 0.05),
        _rung(1, 105.0, 0.14),  # dominated by rung 2
        _rung(2, 110.0, 0.12),
        _rung(3, 115.0, 0.22),
        _rung(4, 120.0, 0.18, rom_ok=False),
        _rung(5, 125.0, 0.25, face_ok=False),
    )
    front = extract_speed_deviation_pareto(rungs, atol=1e-12)
    assert tuple(r.rung_index for r in front.frontier) == (0, 2, 3)
    assert (front.dominated_count, front.rejected_infeasible_count) == (1, 2)
    assert front.total_rungs == 6
    assert front.max_feasible_speed_mps == pytest.approx(115.0 * MPH)


def test_pareto_empty_front_and_duplicate_collapse() -> None:
    empty = extract_speed_deviation_pareto((_rung(0, 100.0, 0.1, accepted=False),))
    assert empty.frontier == () and empty.max_feasible_speed_mps is None
    assert empty.rejected_infeasible_count == 1
    dup = extract_speed_deviation_pareto((_rung(0, 100.0, 0.05), _rung(1, 100.0, 0.05)))
    assert tuple(r.rung_index for r in dup.frontier) == (0,)
    assert dup.dominated_count == 1


def test_rollback_preserves_theta_and_contracts_radius() -> None:
    last = np.array([0.10, -0.20, 0.05])
    cand = _rung(4, 120.0, 0.30, accepted=False, rom_ok=False, torque_ok=False)
    decision = _rollback([0.45, -0.80, 0.30], cand, last=last)
    assert decision.rolled_back is True
    assert np.array_equal(decision.next_theta, last)
    assert decision.next_theta is not last
    assert decision.delta_next == pytest.approx(0.10)
    assert (decision.consecutive_rollbacks, decision.should_stop) == (1, False)
    assert decision.violation_reasons == ("rom_limit", "torque_limit")


def test_rollback_stops_at_delta_min() -> None:
    cand = _rung(5, 125.0, 0.40, accepted=False, face_ok=False)
    decision = _rollback([0.2, -0.3], cand, delta=0.10, count=1)
    assert decision.delta_next == pytest.approx(0.05)
    assert decision.should_stop is True
    assert decision.violation_reasons == ("face_tolerance",)


def test_rollback_stops_at_max_rollbacks_on_non_finite_theta() -> None:
    decision = _rollback([np.nan, 0.0], _rung(2, 110.0, 0.1), delta=1.0, count=2)
    assert decision.rolled_back is True
    assert decision.violation_reasons == ("non_finite_theta",)
    assert decision.should_stop is True


def test_accepted_candidate_advances_without_contraction() -> None:
    decision = _rollback([0.2, 0.3], _rung(1, 105.0, 0.1), count=2)
    assert decision.rolled_back is False
    assert np.array_equal(decision.next_theta, [0.2, 0.3])
    assert decision.delta_next == pytest.approx(0.4)
    assert (decision.consecutive_rollbacks, decision.violation_reasons) == (0, ())


def test_closure_receipt_maps_three_items_and_is_deterministic() -> None:
    rungs = (_rung(0, 100.0, 0.04), _rung(1, 115.0, 0.11, assumed_limit_binding=True))
    front = extract_speed_deviation_pareto(rungs)
    rec_a, rec_b = _receipt(front), _receipt(front)
    assert rec_a.ac1_warm_start_rollback and rec_a.ac2_pareto_front
    assert rec_a.ac3_max_feasible_binding and rec_a.closure_ready
    assert rec_a.has_assumed_limit_binding is True
    assert rec_a.unchecked_rom_joints == ("wrist_dev",)
    assert len(rec_a.receipt_sha256) == 64
    assert rec_a.receipt_sha256 == rec_b.receipt_sha256


def test_ac3_needs_binding_sides_unless_125_reached() -> None:
    capped = _receipt(extract_speed_deviation_pareto((_rung(0, 110.0, 0.04),)), ())
    assert capped.ac3_max_feasible_binding is False and capped.closure_ready is False
    top = _receipt(extract_speed_deviation_pareto((_rung(0, 125.0, 0.04),)), ())
    assert top.closure_ready is True


_BAD = [
    ("club_speed_mps", True),
    ("club_speed_mps", np.bool_(True)),
    ("rung_index", -1),
]
_BAD += [("deviation_norm", v) for v in (float("nan"), float("inf"), -0.1)]
_BAD += [("club_speed_mps", 0.0)]


@pytest.mark.parametrize("field,value", _BAD)
@pytest.mark.usefixtures("contract_level")
def test_rung_rejects_bad_numbers(field: str, value: object) -> None:
    base = {"target_speed_mps": 44.704, "club_speed_mps": 44.704}
    kwargs = {"rung_index": 0, "deviation_norm": 0.1, **base, **_OK, field: value}
    with pytest.raises(ContractViolationError):
        C5RungOutcome(**kwargs)  # type: ignore[arg-type]


@pytest.mark.usefixtures("contract_level")
def test_rejects_wrong_contract_bool_theta_and_bad_config() -> None:
    front = extract_speed_deviation_pareto((_rung(0, 100.0, 0.04),))
    good = _rung(0, 100.0, 0.1)
    with pytest.raises(ContractViolationError):
        _receipt(front, contract="legacy_wrong_contract")
    with pytest.raises(ContractViolationError):
        RollbackConfig(contraction_factor=1.0)
    with pytest.raises(ContractViolationError):
        extract_speed_deviation_pareto((), atol=1e-3)
    with pytest.raises(ContractViolationError):
        _rollback([0.1], good, last=np.array([True]))
    with pytest.raises(ContractViolationError):
        _rollback([0.1, 0.2, 0.3], good)
