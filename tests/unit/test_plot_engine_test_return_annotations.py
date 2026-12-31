"""Guard the active UpstreamDrift plot-engine suites after the move to Tools."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO_ROOT = Path(__file__).resolve().parents[2]
_TESTS = REPO_ROOT / "tests/unit"
_FORMER = REPO_ROOT / "src/shared/python/plot_engine/tests"
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _missing_return_annotations(paths: Iterable[Path], root: Path) -> list[str]:
    violations: list[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        lines = sorted(
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, _FUNCTIONS) and node.returns is None
        )
        violations.extend(
            f"{path.relative_to(root).as_posix()}:{line}" for line in lines
        )
    return violations


def _require_renderer_suites(path: Path) -> None:
    """A missing backend must not silently yield an empty list of violations."""
    assert path.is_file(), f"Missing renderer tests at {path}"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    suites = {
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        and any(
            isinstance(fn, _FUNCTIONS) and fn.name.startswith("test_")
            for fn in node.body
        )
    }
    missing = {"TestPlotlyConverter", "TestMatplotlibRenderer"} - suites
    assert not missing, f"Missing renderer tests in {path.name}: {sorted(missing)}"


def test_plot_engine_tests_have_return_annotations() -> None:
    _require_renderer_suites(_TESTS / "test_plot_engine_renderers.py")
    paths = sorted(_TESTS.glob("test_plot_engine_*.py"))
    paths.extend(sorted(_FORMER.glob("test_*.py")))
    assert not _missing_return_annotations(paths, REPO_ROOT)


def test_guard_finds_nested_and_async_helpers(tmp_path: Path) -> None:
    sample = tmp_path / "test_plot_engine_sample.py"
    sample.write_text(
        "def test_public() -> None:\n    def helper(): pass\n"
        "async def test_async(): pass\n",
        encoding="utf-8",
    )
    assert _missing_return_annotations([sample], tmp_path) == [
        "test_plot_engine_sample.py:2",
        "test_plot_engine_sample.py:3",
    ]


def test_both_renderer_suites_must_have_tests(tmp_path: Path) -> None:
    suite = tmp_path / "test_plot_engine_renderers.py"
    suite.write_text(
        "class TestPlotlyConverter:\n    def test_convert(self) -> None: pass\n"
        "class TestMatplotlibRenderer: pass\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="TestMatplotlibRenderer"):
        _require_renderer_suites(suite)
