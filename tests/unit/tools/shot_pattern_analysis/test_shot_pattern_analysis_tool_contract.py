"""Unit tests for the headless ``shot_pattern_analysis`` tool contract (#17252)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    validate_inputs,
)
from src.tools.shot_pattern_analysis.tool_contract import (
    TOOL_ID,
    shot_pattern_contract,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_tool_contract_imports_without_pyqt6() -> None:
    """Loading the contract in a fresh process must not import PyQt6."""
    probe = (
        "import sys; "
        "from pathlib import Path; "
        f"root = Path({str(REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "from src.tools.shot_pattern_analysis import tool_contract as tc; "
        "mod_path = Path(tc.__file__).resolve(); "
        "assert mod_path.is_relative_to(root), f'{mod_path} outside {root}'; "
        "tc.shot_pattern_contract(); "
        "qt = [m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.')]; "
        "assert not qt, f'PyQt6 loaded: {qt}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_contract_registers_against_launcher_manifest() -> None:
    contract = shot_pattern_contract()
    assert contract.tool_id == TOOL_ID == "shot_pattern_analysis"
    assert contract.schema_version == 1
    assert any(r.viewer == "dispersion_chart" for r in contract.results)

    registry = ToolContractRegistry([contract])
    assert registry.get("shot_pattern_analysis") == contract


def test_contract_validates_defaults_and_rejects_bad_inputs() -> None:
    pytest.importorskip("jsonschema")
    contract = shot_pattern_contract()
    defaults = validate_inputs(contract, {})
    assert defaults["n_shots"] == 10_000
    assert defaults["delivery_mode"] == "fixed_loft"
    assert defaults["club_id"] == "custom"

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"delivery_mode": "invalid_mode"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"unknown_param": 123})


def test_contract_registered_in_api_route_registry() -> None:
    pytest.importorskip("fastapi")
    from src.api.routes import tool_contracts as route

    assert route._REGISTRY.get("shot_pattern_analysis") == shot_pattern_contract()
