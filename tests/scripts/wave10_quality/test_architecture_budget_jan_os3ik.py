"""OpenSim OS-3 driver 2027-01 architecture-budget batch: split the calibration driver main. Expiry dates are not extended."""

from __future__ import annotations

import pytest

from scripts.ci import check_architecture_budget as mod
from tests.scripts.wave10_quality.test_architecture_budget_dec31_removable import (
    _REPO_ROOT,
    _load_config,
    _rows_for,
)

_PATH = "docs/development/opensim_tour_matching/os3_calibrate_ik.py"


@pytest.mark.unit
def test_os3_driver_main_is_within_budget_and_unwaived() -> None:
    """``main`` meets the function-lines budget and no longer carries a waiver."""
    config = _load_config()
    assert _rows_for(config, _PATH, "main", "function-lines") == [], "stale waiver"
    findings = mod.analyze_python_file(
        _REPO_ROOT / _PATH,
        max_function_lines=int(config["max_function_lines"]),
        max_parameters=int(config["max_parameters"]),
    )
    assert [
        f for f in findings if f.symbol == "main" and f.rule == "function-lines"
    ] == []
