"""Regression tests for deferred optional HDF5/video/analysis imports (#16534).

Importing the engine loaders or the base physics engine must not require the
optional HDF5 (``h5py``) stack, the motion-matching video export module, or the
analysis package. A missing non-MuJoCo module must also not be reported as a
missing MuJoCo installation.

The import-graph tests run in a subprocess so a module imported by another
test earlier in the session cannot mask an eager import.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.shared.python.data_io.common_utils import GolfModelingError
from src.shared.python.engine_core.engine_loaders import load_mujoco_engine

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]

_H5PY_BLOCKER = """
import sys
from importlib.abc import MetaPathFinder


class _BlockH5py(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "h5py" or fullname.startswith("h5py."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


sys.meta_path.insert(0, _BlockH5py())
"""


def _run_without_h5py(code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in a fresh interpreter where importing ``h5py`` fails."""
    script = _H5PY_BLOCKER + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_base_physics_engine_import_does_not_require_h5py() -> None:
    """base_physics_engine must not pull h5py in through pose-interchange."""
    result = _run_without_h5py(
        """
        import src.shared.python.engine_core.base_physics_engine  # noqa: F401

        assert "h5py" not in sys.modules, "base_physics_engine imported h5py eagerly"
        print("OK")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_mujoco_engine_import_with_mujoco_present_and_h5py_absent() -> None:
    """With MuJoCo installed, its engine module must import without h5py."""
    pytest.importorskip("mujoco")
    result = _run_without_h5py(
        """
        import mujoco  # noqa: F401  (precondition: MuJoCo is installed)

        from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine import (  # noqa: E501
            MuJoCoPhysicsEngine,
        )

        assert "h5py" not in sys.modules, "MuJoCo engine imported h5py eagerly"
        print("OK", MuJoCoPhysicsEngine.__name__)
        """
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_analysis_package_import_does_not_require_h5py() -> None:
    """The analysis façade must not import h5py unless HDF5 I/O is used."""
    result = _run_without_h5py(
        """
        import src.shared.python.analysis  # noqa: F401

        assert "h5py" not in sys.modules, "analysis package imported h5py eagerly"
        print("OK")
        """
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_diagnostics_package_does_not_eagerly_import_video_export() -> None:
    """The diagnostics façade must expose video export lazily."""
    script = textwrap.dedent(
        """
        import sys

        import src.shared.python.motion_matching.diagnostics as diagnostics

        video_module = (
            "src.shared.python.motion_matching.diagnostics.body_target_video"
        )
        assert video_module not in sys.modules, (
            "diagnostics imported body_target_video eagerly"
        )
        assert callable(diagnostics.save_body_target_video)
        print("OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout


def test_load_mujoco_engine_missing_optional_dependency_does_not_advise_mujoco(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A missing non-MuJoCo module must not be reported as missing MuJoCo."""
    import builtins

    real_import = builtins.__import__
    engine_module = (
        "src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.physics_engine"
    )

    def _fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == engine_module:
            raise ModuleNotFoundError("No module named 'h5py'", name="h5py")
        return real_import(name, *args, **kwargs)

    monkeypatch.setitem(sys.modules, "mujoco", MagicMock())
    monkeypatch.setattr(builtins, "__import__", _fake_import)

    with pytest.raises(GolfModelingError) as excinfo:
        load_mujoco_engine(tmp_path)

    message = str(excinfo.value)
    assert "h5py" in message
    assert "Install mujoco" not in message
    assert "MuJoCo requirements not met" not in message


def test_load_mujoco_engine_missing_mujoco_still_advises_install(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A genuinely missing MuJoCo must still get the install advice."""
    import builtins

    real_import = builtins.__import__

    def _fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "mujoco":
            raise ModuleNotFoundError("No module named 'mujoco'", name="mujoco")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    with pytest.raises(GolfModelingError, match="Install mujoco"):
        load_mujoco_engine(tmp_path)
