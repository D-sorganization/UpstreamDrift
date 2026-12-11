"""Fail-closed guard against recurrence of the stripped calc_backend copy (#16497).

Dieter approved (2026-12-10) permanently stripping
``src/shared/python/calc_backend/`` from UpstreamDrift; Tools is canonical.
This guard is permanent: the directory must not return, and no Python module
under ``src/`` or ``tests/`` may import it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CALC_BACKEND_DIR = _REPO_ROOT / "src" / "shared" / "python" / "calc_backend"
_THIS_FILE = Path(__file__).resolve()


def _imported_modules(tree: ast.AST) -> list[str]:
    """Return every module dotted-name imported by an AST."""
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


def _calc_backend_importers(root: Path) -> list[str]:
    """Return repo-relative paths of modules importing calc_backend."""
    offenders: list[str] = []
    for py_path in sorted(root.rglob("*.py")):
        if py_path.absolute() == _THIS_FILE:
            continue
        try:
            source = py_path.read_bytes()
        except OSError:
            continue
        if b"calc_backend" not in source:
            continue
        try:
            tree = ast.parse(source.decode("utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        if any(
            "calc_backend" in module.split(".") for module in _imported_modules(tree)
        ):
            offenders.append(py_path.relative_to(_REPO_ROOT).as_posix())
    return offenders


def test_calc_backend_directory_absent() -> None:
    """The stripped UD copy of calc_backend must never recur (#16497)."""
    assert not _CALC_BACKEND_DIR.exists(), (
        f"{_CALC_BACKEND_DIR} must not exist in UpstreamDrift: Tools is "
        "canonical for calc_backend (see docs/shared_tools/seam_rulings.v1.json "
        "and issue #16497). Move changes to D-sorganization/Tools instead."
    )


def test_no_calc_backend_imports_in_src_or_tests() -> None:
    """No src/ or tests/ module may import calc_backend (#16497)."""
    offenders = _calc_backend_importers(_REPO_ROOT / "src") + _calc_backend_importers(
        _REPO_ROOT / "tests"
    )
    assert not offenders, (
        "Modules importing calc_backend must resolve to the pinned Tools "
        "canonical tree instead of the stripped UD copy:\n  " + "\n  ".join(offenders)
    )
