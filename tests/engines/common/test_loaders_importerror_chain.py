"""Engine loaders must keep the ImportError cause and missing module name (#16610).

A transitive import failure (for example a broken shared library behind
``mujoco`` or the engine module) is not the same as "MuJoCo is not installed".
The loader must chain the original exception (``raise ... from e``) and name
the module that actually failed (``e.name``) so users are not sent to the
wrong install hint.
"""

from __future__ import annotations

import builtins
import sys
import types
from pathlib import Path

import pytest

from src.engines import loaders
from src.shared.python.data_io.common_utils import GolfModelingError

pytestmark = pytest.mark.unit

_ENGINE_MODULE_SUFFIX = "mujoco_humanoid_golf.physics_engine"


def _failing_import(monkeypatch: pytest.MonkeyPatch, error: ImportError) -> ImportError:
    """Make the MuJoCo engine-module import raise ``error``; return it.

    Only the engine module import is intercepted, so ``import mujoco`` still
    succeeds against the stub injected by the caller -- the shape of a real
    transitive failure inside an otherwise importable engine.
    """
    real_import = builtins.__import__

    def _import(
        name: str,
        globals: dict | None = None,
        locals: dict | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ):
        if name.endswith(_ENGINE_MODULE_SUFFIX):
            raise error
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _import)
    return error


def test_load_mujoco_engine_plain_importerror_keeps_name_and_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain ImportError from a transitive dependency must not lose its name."""
    monkeypatch.setitem(sys.modules, "mujoco", types.ModuleType("mujoco"))
    transitive = _failing_import(
        monkeypatch,
        ImportError(
            "libmujoco_dep.so: cannot open shared object file",
            name="libmujoco_dep",
        ),
    )

    with pytest.raises(GolfModelingError) as excinfo:
        loaders.load_mujoco_engine(tmp_path)

    assert "libmujoco_dep" in str(excinfo.value)
    assert excinfo.value.__cause__ is transitive


def test_load_mujoco_engine_missing_transitive_module_keeps_name_and_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ModuleNotFoundError for a transitive module must keep its name."""
    monkeypatch.setitem(sys.modules, "mujoco", types.ModuleType("mujoco"))
    transitive = _failing_import(
        monkeypatch,
        ModuleNotFoundError("No module named 'transitive_dep'", name="transitive_dep"),
    )

    with pytest.raises(GolfModelingError) as excinfo:
        loaders.load_mujoco_engine(tmp_path)

    assert "transitive_dep" in str(excinfo.value)
    assert excinfo.value.__cause__ is transitive
