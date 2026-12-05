"""Pinocchio C3D 2027-01 architecture-budget batch: group the solver options. Expiry dates are not extended."""

from __future__ import annotations

import pytest

from scripts.ci import check_architecture_budget as mod
from tests.scripts.wave10_quality.test_architecture_budget_dec31_removable import (
    _REPO_ROOT,
    _load_config,
    _rows_for,
)

_PATH = "scripts/match_pinocchio_c3d.py"
_SYMBOL = "match_pinocchio_c3d"


@pytest.mark.unit
def test_solver_is_within_parameter_budget_and_unwaived() -> None:
    """``match_pinocchio_c3d`` meets the parameter budget and no longer carries that waiver."""
    config = _load_config()
    assert _rows_for(config, _PATH, _SYMBOL, "parameters") == [], "stale waiver"
    findings = mod.analyze_python_file(
        _REPO_ROOT / _PATH,
        max_function_lines=int(config["max_function_lines"]),
        max_parameters=int(config["max_parameters"]),
    )
    assert [f for f in findings if f.rule == "parameters"] == []
    assert _rows_for(config, _PATH, _SYMBOL, "function-lines"), "length waiver stays"
