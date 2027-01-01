"""Keep shaft figure helpers compliant with the required code-quality check."""

import ast
import runpy
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_shaft_figure_passes_required_code_quality_gate() -> None:
    """Run the gate's docstring audit without importing optional dependencies."""
    root = Path(__file__).resolve().parents[3]
    module = root / "src/shared/python/clubfitting/shaft_figure.py"
    assert module.is_file()
    checker = runpy.run_path(str(root / "src/tools/code_quality_check.py"))
    tree = ast.parse(module.read_text(encoding="utf-8"))
    assert checker["_missing_public_docstrings"](tree) == []
