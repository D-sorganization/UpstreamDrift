"""Hipcal 2027-01 architecture-budget batch: hip calibration helpers. Expiry dates are not extended."""

from __future__ import annotations

import pytest

from scripts.ci import check_architecture_budget as mod
from tests.scripts.wave10_quality.test_architecture_budget_dec31_removable import (
    _REPO_ROOT,
    _load_config,
    _rows_for,
)

_PATH = "src/shared/python/motion_matching/hip_calibration.py"
_CLEARED: tuple[tuple[str, str, str], ...] = (
    (_PATH, "hip_rotation_zero", "function-lines"),
    (_PATH, "hip_rotation_zero", "parameters"),
    (_PATH, "apply_hip_calibration", "function-lines"),
)


@pytest.mark.unit
@pytest.mark.parametrize(("path", "symbol", "rule"), _CLEARED)
def test_hipcal_symbol_is_within_budget_and_unwaived(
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
