"""Third 2026-12-31 architecture-budget batch.

The screenshot generator is split per asset, ``add_segment`` takes one
``SegmentJoint`` and the club C3D loader delegates its marker-set guard.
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

_LOADERS = "src/shared/python/motion_matching/loaders"
_CLEARED: tuple[tuple[str, str, str], ...] = (
    (
        "scripts/companion_screenshots.py",
        "generate_representative_assets",
        "function-lines",
    ),
    (
        "src/shared/python/model_generation/builders/parametric_builder.py",
        "ParametricBuilder.add_segment",
        "parameters",
    ),
    (f"{_LOADERS}/c3d.py", "load_club_target_c3d", "function-lines"),
)


@pytest.mark.unit
@pytest.mark.parametrize(("path", "symbol", "rule"), _CLEARED)
def test_batch3_symbol_is_within_budget_and_unwaived(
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
