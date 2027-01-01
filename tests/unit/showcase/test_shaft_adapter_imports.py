"""The template adapter must work in a fresh interpreter with no site packages."""

import ast
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
ADAPTER = ROOT / "src/shared/python/showcase/shaft_report_adapter.py"


def test_direct_imports_are_stdlib_only() -> None:
    tree = ast.parse(ADAPTER.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for module in node.names:
                assert module.name.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module
            assert node.module.split(".")[0] in sys.stdlib_module_names


def test_no_transitive_imports_of_physics_or_renderers() -> None:
    code = """
import sys
sys.path.insert(0, sys.argv[1])
import src.shared.python.showcase
before = set(sys.modules)
from src.shared.python.showcase import shaft_report_adapter as adapter
assert callable(adapter.load_shaft_report_section)
for name in set(sys.modules) - before - {adapter.__name__}:
    assert name.split('.')[0] in sys.stdlib_module_names, name
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(ROOT)],
        check=True,
        timeout=30,
    )
