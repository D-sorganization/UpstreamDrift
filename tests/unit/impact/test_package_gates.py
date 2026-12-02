"""Repo-gate invariants for the impact package (#16082 PR-C1 review).

CI audits a changed product package in two places that no unit test of the
physics itself exercises: ``code-quality`` runs
``src/tools/code_quality_check.py`` whole-file over each changed product
file, and ``unit-test-gate`` requires every new ``src/shared/python`` path
to be registered in the committed shared-tools divergence inventory. Both
were red on the first head of this PR, so both are asserted here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.shared_tools import divergence_inventory as inv
from src.tools import code_quality_check as cqc

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE_ROOT = _REPO_ROOT / "src" / "shared" / "python" / "impact"


def _modules() -> list[Path]:
    modules = sorted(_PACKAGE_ROOT.glob("*.py"))
    assert modules, f"no product modules found under {_PACKAGE_ROOT}"
    return modules


@pytest.mark.parametrize("module", _modules(), ids=lambda m: m.name)
def test_code_quality_checker_accepts_the_module(module: Path) -> None:
    """No lone ellipsis, magic number or undocumented public callable."""
    assert cqc.check_file(module) == []


def test_every_module_is_registered_in_the_divergence_inventory() -> None:
    """A new shared path must be inventoried or ``unit-test-gate`` fails."""
    _, records = inv.load_committed(_REPO_ROOT / inv.DEFAULT_JSON)
    registered = {str(record["path"]) for record in records}
    expected = {
        path.relative_to(_REPO_ROOT / "src" / "shared" / "python").as_posix()
        for path in _modules()
    }
    assert expected <= registered, (
        f"unregistered paths: {sorted(expected - registered)}"
    )
