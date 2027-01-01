"""Keep the shared native scene compliant with the required quality gate."""

import ast
from pathlib import Path
import runpy

import pytest

pytestmark = pytest.mark.unit


def test_meshcat_scene_passes_code_quality_gate() -> None:
    """Audit the whole scene module, including public dataclass methods."""
    root = Path(__file__).resolve().parents[4]
    module = root / "src/tools/native_viewer_export/backends/_meshcat_scene.py"
    assert module.is_file()
    checker = runpy.run_path(str(root / "src/tools/code_quality_check.py"))
    tree = ast.parse(module.read_text(encoding="utf-8"))
    assert checker["_missing_public_docstrings"](tree) == []
