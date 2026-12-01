"""Repo-gate invariants for the impact package (#16082 PR-C1 review).

CI audits a changed product package in two places that no unit test of the
physics itself exercises: ``code-quality`` runs
``src/tools/code_quality_check.py`` whole-file over each changed product
file, and the coverage test below requires every ``src/shared/python``
impact path to be registered in a live-generated shared-tools divergence
inventory. Under the #16118 artifact-only pilot ``unit-test-gate`` no
longer blocks on registration in the committed inventory JSONL. Both
checks were red on the first head of #16082, so both are asserted here.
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
    """#16118 pilot: verify live generated inventory coverage without committed-JSONL drift blocks."""
    from tests.helpers.seam_guards import require_vendor_path

    require_vendor_path(_REPO_ROOT / inv.DEFAULT_TOOLS_ROOT)
    inventory = inv.build_inventory(_REPO_ROOT, with_authorship=False)
    registered = {record.path for record in inventory.files}
    expected = {
        path.relative_to(_REPO_ROOT / "src" / "shared" / "python").as_posix()
        for path in _modules()
    }
    assert expected <= registered, (
        f"unregistered paths: {sorted(expected - registered)}"
    )
