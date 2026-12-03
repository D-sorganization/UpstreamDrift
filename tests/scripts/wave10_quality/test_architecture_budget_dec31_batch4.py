"""Fourth 2026-12-31 architecture-budget batch: shadow-tracker video import.

The service and GUI-model ``import_video`` take one ``VideoImportOptions``
and the service delegates shot filtering and record building to helpers.
Expiry dates are not extended.
"""

from __future__ import annotations

import pytest

from scripts.ci import check_architecture_budget as mod
from tests.scripts.wave10_quality.test_architecture_budget_dec31_removable import (
    _REPO_ROOT,
    _load_config,
    _rows_for,
)

_SERVICE = "src/shared/python/shadow_tracker/service.py"
_IMPORT = "DefaultShadowTrackerService.import_video"
_CLEARED: tuple[tuple[str, str, str], ...] = (
    (_SERVICE, _IMPORT, "function-lines"),
    (_SERVICE, _IMPORT, "parameters"),
    (
        "src/tools/shadow_tracker/gui.py",
        "ShadowTrackerReviewModel.import_video",
        "parameters",
    ),
)


@pytest.mark.unit
@pytest.mark.parametrize(("path", "symbol", "rule"), _CLEARED)
def test_batch4_symbol_is_within_budget_and_unwaived(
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
