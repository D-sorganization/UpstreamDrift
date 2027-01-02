"""The capture CLIs answer ``--help`` without the optional 3D stack (#18503).

``pyvista`` is the ``viz3d`` extra; the core unit gate does not install it.
"""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
# A ``None`` entry in ``sys.modules`` makes the import raise, installed or not.
_HELP = """
import runpy, sys
sys.modules["pyvista"] = sys.modules["vtk"] = None
module = sys.argv[1]
sys.argv = [module, "--help"]
runpy.run_module(module, run_name="__main__")
"""


@pytest.mark.parametrize("package", ["render", "compare_views"])
def test_help_works_without_pyvista(package: str) -> None:
    module = f"src.shared.python.momentum.{package}.capture"
    done = subprocess.run(
        [sys.executable, "-c", _HELP, module],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        timeout=50,
    )
    assert done.returncode == 0, done.stderr
    assert "--out" in done.stdout
