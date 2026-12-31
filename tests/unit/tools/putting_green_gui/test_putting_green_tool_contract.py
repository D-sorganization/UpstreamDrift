"""Unit tests for the headless Putting Green tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.putting_dynamics.green_spec import GREEN_PRESETS
from src.shared.python.putting_dynamics.putter_presets import BALANCE_PRESETS
from src.shared.python.putting_dynamics.types import (
    TYPICAL_HEAD_MASS_KG,
    TYPICAL_HEAD_MOI_KG_M2,
    TYPICAL_LOFT_DEG,
    PutterState,
)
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
    """Import the Putting Green tool contract module."""
    from src.tools.putting_green_gui import tool_contract

    return tool_contract


def _enum_values(prop: dict[str, object]) -> list[str]:
    """Extract allowed enum values from a string or nullable JSON Schema field."""
    if "enum" in prop and isinstance(prop["enum"], list):
        return [str(v) for v in prop["enum"]]
    any_of = prop.get("anyOf")
    assert isinstance(any_of, list)
    for branch in any_of:
        if isinstance(branch, dict) and isinstance(branch.get("enum"), list):
            return [str(v) for v in branch["enum"]]
    raise AssertionError(f"no enum values found in {prop!r}")


def test_putting_green_contract_imports_without_pyqt6_in_clean_subprocess() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.putting_green_gui.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.putting_green_contract(); "
        "assert contract.tool_id == 'putting_green'; "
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


def test_putting_green_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.putting_green_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "putting_green"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("putting_green") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "trajectory_3d",
        "aim_solution",
        "putt_record",
    )


def test_putting_green_contract_defaults_and_fail_closed_validation() -> None:
    """Defaults validate cleanly and out-of-range or unknown inputs fail closed."""
    mod = _load_contract_module()
    contract = mod.putting_green_contract()

    resolved = validate_inputs(contract, {})
    assert resolved["putter_speed_mps"] == 1.8
    assert resolved["stimp_rating"] == 10.0
    canonical_cor = PutterState(
        head_mass_kg=TYPICAL_HEAD_MASS_KG,
        moi_kg_m2=TYPICAL_HEAD_MOI_KG_M2,
        loft_deg=TYPICAL_LOFT_DEG,
        speed_mps=1.8,
    ).cor
    assert resolved["coefficient_of_restitution"] == canonical_cor
    assert "0.78" not in Path(mod.__file__).read_text(encoding="utf-8")
    assert resolved["hole_x_m"] == 3.0
    assert resolved["hole_y_m"] == 0.0
    assert resolved["green_preset"] is None
    assert resolved["balance_type"] is None
    assert set(resolved) == set(ordered_fields(contract))

    for bad_input, match in (
        ({"putter_speed_mps": 0.0}, "putter_speed_mps"),
        ({"stimp_rating": 20.0}, "stimp_rating"),
        ({"green_preset": "unknown_green"}, "green_preset"),
        ({"balance_type": "invalid_putter"}, "balance_type"),
        ({"unknown_extra": 42}, "unknown_extra"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)


def test_putting_green_contract_enum_parity_with_putting_dynamics() -> None:
    """Dynamic schema enums stay in lockstep with GREEN_PRESETS and BALANCE_PRESETS."""
    mod = _load_contract_module()
    contract = mod.putting_green_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert _enum_values(props["green_preset"]) == sorted(GREEN_PRESETS)
    assert _enum_values(props["balance_type"]) == sorted(BALANCE_PRESETS)
