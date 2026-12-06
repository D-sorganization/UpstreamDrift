"""Twelfth 2026-12-31 architecture-budget batch: Drake autodiff swing fit.

``_autodiff_simulate_and_cost`` takes ``theta`` plus one frozen
``_AutodiffCostProblem`` and delegates simulator construction and the
position / work accumulation to helpers. Expiry dates are not extended.
"""

from __future__ import annotations

import pytest

from scripts.ci import check_architecture_budget as mod
from tests.scripts.wave10_quality.test_architecture_budget_dec31_removable import (
    _REPO_ROOT,
    _load_config,
    _rows_for,
)

_CLEARED: tuple[tuple[str, str, str], ...] = (
    (
        "src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py",
        "_autodiff_simulate_and_cost",
        "function-lines",
    ),
    (
        "src/engines/physics_engines/drake/python/motion_matching/fit_swing_autodiff.py",
        "_autodiff_simulate_and_cost",
        "parameters",
    ),
)


@pytest.mark.unit
@pytest.mark.parametrize(("path", "symbol", "rule"), _CLEARED)
def test_batch12_symbol_is_within_budget_and_unwaived(
    path: str, symbol: str, rule: str
) -> None:
    """Each cleared symbol meets the budget and no longer carries a waiver."""
    config = _load_config()
    assert _rows_for(config, path, symbol, rule) == [], f"stale waiver: {path}:{symbol}"
    findings = mod.analyze_python_file(
        _REPO_ROOT / path,
        max_function_lines=int(config["max_function_lines"]),
        max_parameters=int(config["max_parameters"]),
    )
    over = [f for f in findings if f.symbol == symbol and f.rule == rule]
    assert over == [], f"{path}:{symbol} still exceeds {rule}: {over}"
