"""Unit tests for the headless Grip Wrench Plots tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.loop_nullspace.sensitivity_options import option_catalogue
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Grip Wrench Plots tool contract module."""
    from src.tools.grip_wrench_plots import tool_contract

    return tool_contract


def test_grip_wrench_plots_contract_imports_without_pyqt6() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.grip_wrench_plots.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.grip_wrench_plots_contract(); "
        "assert contract.tool_id == 'grip_wrench_plots'; "
        "qt_mods = sorted(m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.')); "
        "assert not qt_mods, qt_mods"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_grip_wrench_plots_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.grip_wrench_plots_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "grip_wrench_plots"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("grip_wrench_plots") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "sensitivity_report",
        "wrench_traces",
        "sensitivity_record",
    )


def test_grip_wrench_plots_contract_defaults_and_validation() -> None:
    """Defaults validate cleanly and invalid options or unknown fields fail closed."""
    mod = _load_contract_module()
    contract = mod.grip_wrench_plots_contract()
    cat = option_catalogue()

    resolved = validate_inputs(contract, {})
    assert resolved["disturbance_name"] == "shoulder_noise"
    assert resolved["stage"] == cat["stages"][0]["id"]
    assert resolved["spectrum"] == cat["spectra"][0]["id"]
    assert resolved["mechanism"] == cat["mechanisms"][0]["id"]
    assert resolved["outcome"] == cat["outcomes"][0]["id"]
    assert resolved["persistent"] is False
    assert resolved["units"] == "N*m"
    assert resolved["channels"] == "shoulder=0.004"
    assert resolved["bandwidth_hz"] is None
    assert set(resolved) == set(ordered_fields(contract))

    for bad_input, match in (
        ({"stage": "unknown_stage"}, "stage"),
        ({"spectrum": "brown"}, "spectrum"),
        ({"mechanism": "H-UNKNOWN"}, "mechanism"),
        ({"outcome": "ball_speed"}, "outcome"),
        ({"bandwidth_hz": 0.0}, "bandwidth_hz"),
        ({"surprise_field": True}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)


def test_grip_wrench_plots_contract_enum_parity() -> None:
    """Schema enums stay in lockstep with option_catalogue()."""
    mod = _load_contract_module()
    contract = mod.grip_wrench_plots_contract()
    cat = option_catalogue()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["stage"]["enum"] == [str(e["id"]) for e in cat["stages"]]
    assert props["spectrum"]["enum"] == [str(e["id"]) for e in cat["spectra"]]
    assert props["mechanism"]["enum"] == [str(e["id"]) for e in cat["mechanisms"]]
    assert props["outcome"]["enum"] == [str(e["id"]) for e in cat["outcomes"]]
