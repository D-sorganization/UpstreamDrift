"""Keeps the #16082 PR-C2 qc package inside the repo code-quality gate.

`code-quality` is a required check and audits every changed product file with
`src/tools/code_quality_check.py`; it runs long after the fast unit tests, so a
public symbol that forgets its docstring used to surface only in CI. These cases
call the same public entry point the workflow does.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.tools.code_quality_check import check_file

pytestmark = pytest.mark.unit

_PACKAGE = Path(__file__).resolve().parents[3] / "src" / "shared" / "python" / "qc"
_PRODUCT_MODULES = ("__init__.py", "gate.py", "keyframes.py", "report.py")


@pytest.mark.parametrize("name", _PRODUCT_MODULES)
def test_qc_module_passes_the_repo_quality_gate(name: str) -> None:
    module = _PACKAGE / name
    assert module.is_file(), f"qc product module {name} is missing"
    assert check_file(module) == []
