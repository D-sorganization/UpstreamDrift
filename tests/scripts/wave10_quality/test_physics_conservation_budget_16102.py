"""Regression for the #16102 architecture-budget failure.

``check_post_impact_ballistics`` grew past the function-line budget when the
held-launch measurement moved into the function body. The required
``repo-structure-gates`` job rejects that overage. This test calls the same
checker on the real module.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ci import check_architecture_budget as architecture

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GATE = Path("src/tools/qc_gates/physics_conservation_gate.py")


@pytest.mark.unit
def test_post_impact_ballistics_stays_within_function_line_budget() -> None:
    """``check_post_impact_ballistics`` must stay inside the function-line budget."""
    config = architecture._load_config(
        _REPO_ROOT, Path("scripts/config/architecture_budget.json")
    )
    violations = architecture.collect_violations(
        repo_root=_REPO_ROOT,
        paths=[_REPO_ROOT / _GATE],
        config=config,
        baseline=set(),
    )
    ballistics = [item for item in violations if "check_post_impact_ballistics" in item]
    assert ballistics == [], ballistics
