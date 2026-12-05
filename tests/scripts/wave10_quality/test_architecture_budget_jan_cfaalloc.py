"""Contact allocator 2027-01 architecture-budget batch: keyword options for allocate. Expiry dates are not extended."""

from __future__ import annotations

import pytest

from scripts.ci import check_architecture_budget as mod
from tests.scripts.wave10_quality.test_architecture_budget_dec31_removable import (
    _REPO_ROOT,
    _load_config,
    _rows_for,
)

_PATH = "src/shared/python/motion_matching/contact_force_allocator.py"
_SYMBOL = "ContactForceAllocator.allocate"


@pytest.mark.unit
def test_allocate_is_within_parameter_budget_and_unwaived() -> None:
    """``allocate`` meets the parameters budget and no longer carries a waiver."""
    config = _load_config()
    assert _rows_for(config, _PATH, _SYMBOL, "parameters") == [], "stale waiver"
    findings = mod.analyze_python_file(
        _REPO_ROOT / _PATH,
        max_function_lines=int(config["max_function_lines"]),
        max_parameters=int(config["max_parameters"]),
    )
    assert [f for f in findings if f.symbol == _SYMBOL] == []
