"""Importing the package loads no GUI, plotting or physics library (#17175).

The check runs in a clean interpreter, following
``tests/sim_run/test_cli_headless_boundary.py``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = "src.shared.python.prediction_validation"
_FORBIDDEN = {
    "PyQt6",
    "PySide6",
    "matplotlib",
    "mujoco",
    "pandas",
    "pyvista",
    "scipy",
    "vtk",
}
#: Hashing imports a helper module on use, so the boundary is checked twice.
_FORBIDDEN_AFTER_DIGEST = _FORBIDDEN - {"scipy"}


def _loaded_top_level_modules(statement: str) -> set[str]:
    program = (
        f"import json, sys; {statement}; "
        "print(json.dumps(sorted({m.partition('.')[0] for m in sys.modules})))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
        cwd=str(_REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr
    return set(json.loads(result.stdout.splitlines()[-1]))


def test_import_is_headless() -> None:
    loaded = _loaded_top_level_modules(f"import {_PACKAGE}")
    assert not loaded & _FORBIDDEN


def test_digest_is_headless() -> None:
    loaded = _loaded_top_level_modules(
        f"import {_PACKAGE} as p; p.record_digest({{'a': 1.0}})"
    )
    assert not loaded & _FORBIDDEN_AFTER_DIGEST
