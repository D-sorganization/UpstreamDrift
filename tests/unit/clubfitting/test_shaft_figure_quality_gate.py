"""Keep shaft figure helpers compliant with the required code-quality check."""

import ast
import runpy
import subprocess
import sys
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


def test_shaft_figure_tests_skip_without_matplotlib() -> None:
    """Collect the figure tests in a process where Matplotlib cannot be imported."""
    target = Path(__file__).with_name("test_shaft_figure.py")
    probe = (
        "import runpy, sys, pytest\n"
        "sys.modules['matplotlib'] = None\n"
        "try:\n"
        "    runpy.run_path(sys.argv[1])\n"
        "except pytest.skip.Exception as skipped:\n"
        "    sys.exit(0 if skipped.allow_module_level else 2)\n"
        "sys.exit(1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe, str(target)],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert result.returncode == 0, result.stderr
