"""Unit tests for the headless BunkerShot3D tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.bunker_shot_gui.input_ranges import INPUT_RANGES

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the BunkerShot3D tool contract module."""
    from src.tools.bunker_shot_gui import tool_contract

    return tool_contract


def test_bunker_shot_contract_imports_without_pyqt6_in_clean_subprocess() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.bunker_shot_gui.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.bunker_shot_contract(); "
        "assert contract.tool_id == 'bunkershot3d'; "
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


def test_bunker_shot_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.bunker_shot_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "bunkershot3d"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("bunkershot3d") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "evaluation",
        "sole_load_scene",
        "report_package",
    )


def test_bunker_shot_contract_defaults_and_range_validation() -> None:
    """Defaults validate cleanly and out-of-range or unknown inputs fail closed."""
    mod = _load_contract_module()
    contract = mod.bunker_shot_contract()

    resolved = validate_inputs(contract, {})
    assert resolved["handedness"] == "right"
    assert resolved["design_name"] == "Baseline 58M"
    assert resolved["grind_preset"] == "sm9_58_m"
    assert resolved["sand_preset"] == "firm"
    assert resolved["clubhead_speed_mps"] == 25.0
    assert resolved["attack_angle_deg"] == -6.0
    assert resolved["face_open_deg"] == 10.0
    assert resolved["shaft_lean_deg"] == 0.0
    assert resolved["entry_distance_behind_ball_m"] == 0.080
    assert resolved["ball_depth_m"] == 0.005
    assert resolved["dynamic_terms_active"] is True
    assert set(resolved) == set(ordered_fields(contract))

    low, high = INPUT_RANGES["loft_deg"]
    assert validate_inputs(contract, {"loft_deg": low})["loft_deg"] == low
    assert validate_inputs(contract, {"loft_deg": high})["loft_deg"] == high

    with pytest.raises(InvalidToolInputsError, match="loft_deg"):
        validate_inputs(contract, {"loft_deg": high + 1.0})

    with pytest.raises(InvalidToolInputsError, match="handedness"):
        validate_inputs(contract, {"handedness": "ambidextrous"})

    with pytest.raises(InvalidToolInputsError, match="surprise_field"):
        validate_inputs(contract, {"surprise_field": 123})


def _numeric_bounds(prop: dict[str, object]) -> tuple[float, float]:
    """Extract ``(minimum, maximum)`` from a numeric or nullable JSON Schema field."""
    if "minimum" in prop and "maximum" in prop:
        return float(prop["minimum"]), float(prop["maximum"])  # type: ignore[arg-type]
    any_of = prop.get("anyOf")
    assert isinstance(any_of, list)
    for branch in any_of:
        if isinstance(branch, dict) and "minimum" in branch and "maximum" in branch:
            return float(branch["minimum"]), float(branch["maximum"])
    raise AssertionError(f"no numeric bounds found in {prop!r}")


def test_bunker_shot_contract_bounds_match_input_ranges() -> None:
    """Every bounded numeric property derives its exact min/max from INPUT_RANGES."""
    mod = _load_contract_module()
    contract = mod.bunker_shot_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    for field_name, (low, high) in INPUT_RANGES.items():
        prop = props[field_name]
        assert isinstance(prop, dict)
        assert _numeric_bounds(prop) == (low, high), field_name
