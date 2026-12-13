"""API and MATLAB availability claims must be runtime-backed.

A feature with ``probe_key=None`` is reported AVAILABLE unconditionally,
which is a claim, not a fact. The API server and MATLAB/Simscape both
have real runtime prerequisites, so both must go through a probe
(issue #16551).
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

from src.shared.python.feature_registry import get_feature
from src.shared.python.feature_registry import probes as probes_mod

pytestmark = pytest.mark.unit


def _fake_module(name: str) -> ModuleType:
    module = ModuleType(name)
    module.__path__ = []  # type: ignore[attr-defined]
    return module


@pytest.mark.parametrize(
    ("feature_name", "probe_key"), [("api", "api"), ("matlab", "matlab")]
)
def test_feature_claims_are_runtime_backed(feature_name: str, probe_key: str) -> None:
    feature = get_feature(feature_name)
    assert feature.probe_key == probe_key
    assert probe_key in probes_mod.PROBES


def test_api_probe_reports_missing_stack(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    outcome = probes_mod.PROBES["api"](Path())
    assert outcome.available is False
    assert "uvicorn" in outcome.missing


def test_api_probe_available_when_stack_imports(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "fastapi", _fake_module("fastapi"))
    monkeypatch.setitem(sys.modules, "uvicorn", _fake_module("uvicorn"))
    assert probes_mod.PROBES["api"](Path()).available is True


def test_matlab_probe_reports_missing_engine(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "matlab", None)
    outcome = probes_mod.PROBES["matlab"](Path())
    assert outcome.available is False
    assert "matlab.engine" in outcome.missing


def test_matlab_probe_lists_every_missing_piece(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "matlab", _fake_module("matlab"))
    monkeypatch.setitem(sys.modules, "matlab.engine", _fake_module("matlab.engine"))
    monkeypatch.delenv("MATLABEXE", raising=False)
    monkeypatch.delenv("MATLAB_ROOT", raising=False)
    monkeypatch.setattr("shutil.which", lambda _name: None)
    outcome = probes_mod.PROBES["matlab"](tmp_path)
    assert outcome.available is False
    assert {"matlab executable", "2D_Golf_Model", "3D_Golf_Model"} <= set(
        outcome.missing
    )


def test_matlab_probe_available_with_engine_executable_and_models(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setitem(sys.modules, "matlab", _fake_module("matlab"))
    monkeypatch.setitem(sys.modules, "matlab.engine", _fake_module("matlab.engine"))
    executable = tmp_path / "matlab"
    executable.write_text("")
    monkeypatch.setenv("MATLABEXE", str(executable))
    models = tmp_path / "src" / "engines" / "Simscape_Multibody_Models"
    (models / "2D_Golf_Model").mkdir(parents=True)
    (models / "3D_Golf_Model").mkdir()
    assert probes_mod.PROBES["matlab"](tmp_path).available is True
