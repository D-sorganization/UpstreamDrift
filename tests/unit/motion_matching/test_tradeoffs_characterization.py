"""Characterization of ``explore_torque_tradeoffs`` before its budget split (#15029).

``redistribute_forces`` is replaced by a deterministic fake (a clipped affine map of
the weights), so the digests below pin exactly which weights and bounds each
strategy hands the solver and how every result field is derived from the forces,
with no optimizer tolerance in play.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.force_nullspace import (
    ForceConstraints,
    ForceNullSpace,
    explore_torque_tradeoffs,
)
from src.shared.python.motion_matching.force_nullspace import tradeoffs as subject

pytestmark = pytest.mark.unit

_N = 8


def _space() -> ForceNullSpace:
    a = np.zeros((2, _N))
    a[0, :4] = 1.0
    a[1, 6:] = 1.0
    return ForceNullSpace.from_balance(a, np.array([100.0, 700.0]))


def _constraints() -> ForceConstraints:
    upper = np.array([80.0, 80.0, 9.0, 80.0, 100.0, 100.0, 500.0, 500.0])
    return ForceConstraints(lower=np.zeros(_N), upper_bound=upper)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record every solver call and answer with clipped affine forces."""
    recorded: list[dict[str, Any]] = []

    def fake(space: Any, weights: Any, c: Any, *, tolerance: float) -> Any:
        w = np.asarray(weights, dtype=float)
        x = np.clip(w * 7.0 + np.arange(w.size), c.lower, c.upper_bound)
        recorded.append(
            {"w": w.tolist(), "lo": c.lower.tolist(), "hi": c.upper_bound.tolist(), "tol": tolerance}
        )  # fmt: skip
        return SimpleNamespace(
            forces=x, feasible=bool(w[0] < 2), converged=True, cost=float(w @ x)
        )

    monkeypatch.setattr(subject, "redistribute_forces", fake)
    return recorded


def _payload(result: Any, recorded: list[dict[str, Any]]) -> Any:
    rows = [
        {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in vars(alt).items()
        }
        for alt in result.alternatives
    ]
    payload = {
        "rows": rows,
        "calls": recorded,
        "default": result.default_rationale,
        "selected": result.selected_default_name,
    }
    return json.loads(json.dumps(payload, default=float))


def _assert_close(observed: Any, golden: Any, where: str = "") -> None:
    """Exact structure and strings; floats to 1e-9 relative, since BLAS reductions
    (``w @ x``, sums) differ in the last bit between builds."""
    if isinstance(golden, dict):
        assert sorted(observed) == sorted(golden), where
        for key in golden:
            _assert_close(observed[key], golden[key], f"{where}.{key}")
    elif isinstance(golden, list):
        assert len(observed) == len(golden), where
        for i, (o, g) in enumerate(zip(observed, golden, strict=True)):
            _assert_close(o, g, f"{where}[{i}]")
    elif isinstance(golden, float) and not isinstance(golden, bool):
        assert observed == pytest.approx(golden, rel=1e-9, abs=1e-12, nan_ok=True), (
            where
        )
    else:
        assert observed == golden, where


def _explore(**groups: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return explore_torque_tradeoffs(
            _space(), _constraints(), tolerance=1e-7, **groups
        )


_GOLDEN = Path(__file__).with_name("fixtures") / "tradeoffs_alternatives.json"
_CASES: dict[str, dict[str, Any]] = {
    "all_groups_with_velocities": {
        "lead_indices": [0, 1],
        "trail_indices": [2, 3],
        "grip_indices": [4, 5],
        "ground_indices": [6, 7],
        "joint_velocities": np.array([1.0, -2.0, 0.5, 3.0]),
    },
    "arms_only": {"lead_indices": [0, 1], "trail_indices": [2, 3]},
    "overlapping_groups": {
        "lead_indices": [0, 2],
        "trail_indices": [2, 3],
        "grip_indices": [3, 4],
        "ground_indices": [4, 6],
    },
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_alternatives_match_golden(case: str, calls: list[dict[str, Any]]) -> None:
    """Every field of every alternative, and every solver call, is unchanged."""
    golden = json.loads(_GOLDEN.read_text(encoding="utf-8"))[case]
    _assert_close(_payload(_explore(**_CASES[case]), calls), golden, case)


def test_strategy_order_and_default_rationale(calls: list[dict[str, Any]]) -> None:
    """Optional strategies appear only with their index groups; the default rationale
    is the conservative alternative's rationale."""
    arms = _explore(lead_indices=[0, 1], trail_indices=[2, 3])
    assert [a.name for a in arms.alternatives] == [
        "baseline_minimum_effort",
        "conservative_default",
        "trail_arm_reduced_50",
        "trail_arm_reduced_80",
        "hard_zero_trail",
        "relaxed_minimum_trail",
    ]
    conservative = arms.get_alternative("conservative_default")
    assert conservative is not None
    assert conservative.mechanical_rationale == arms.default_rationale
    assert arms.get_selected_default() is conservative


def test_joint_velocity_length_mismatch_is_refused(calls: list[dict[str, Any]]) -> None:
    """Joint velocities must match the lead plus trail joint count."""
    with pytest.raises(ValueError, match="joint_velocities length"):
        _explore(lead_indices=[0], trail_indices=[2], joint_velocities=np.ones(3))
