"""Unit tests for the headless Motion Matching tool contract (Refs #17252)."""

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
from src.tools.motion_matching import pipeline

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Motion Matching tool contract module."""
    from src.tools.motion_matching import tool_contract

    return tool_contract


def test_motion_matching_contract_imports_without_pyqt6_in_clean_subprocess() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.motion_matching.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.motion_matching_contract(); "
        "assert contract.tool_id == 'motion_matching'; "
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


def test_motion_matching_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "motion_matching"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("motion_matching") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "receipt",
        "kinematics_3d",
        "model_document",
    )


def test_motion_matching_contract_defaults_and_fail_closed_validation() -> None:
    """Defaults validate cleanly and invalid options or unknown fields fail closed."""
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()

    resolved = validate_inputs(contract, {})
    assert resolved["capture"] == "driver"
    assert resolved["club"] == "driver"
    assert resolved["backend"] == "mujoco"
    assert resolved["ik_backend"] == "lm"
    assert resolved["tracking"] == "kkt"
    assert resolved["step_mode"] == "physical"
    assert resolved["solver"] == "quadprog"
    assert resolved["stature_m"] == 1.71
    assert resolved["mass_kg"] == 78.0
    assert resolved["shooting_fit"] == 0
    assert resolved["shooting_gain"] == 0.7
    assert resolved["allow_fallback"] is True
    assert set(resolved) == set(ordered_fields(contract))

    for bad_input, match in (
        ({"capture": "chip"}, "capture"),
        ({"club": "putter"}, "club"),
        ({"backend": "unreal"}, "backend"),
        ({"ik_backend": "ccd"}, "ik_backend"),
        ({"tracking": "magic"}, "tracking"),
        ({"step_mode": "warp"}, "step_mode"),
        ({"solver": "guess"}, "solver"),
        ({"stature_m": 0.0}, "stature_m"),
        ({"shooting_gain": 1.5}, "shooting_gain"),
        ({"surprise_field": True}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)


def test_motion_matching_contract_enum_parity_with_pipeline() -> None:
    """Schema enums stay in lockstep with pipeline constants."""
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["capture"]["enum"] == list(pipeline.CAPTURES)
    assert props["club"]["enum"] == list(pipeline.CLUBS)
    assert props["backend"]["enum"] == list(pipeline.BACKENDS)
    assert props["ik_backend"]["enum"] == list(pipeline.IK_BACKENDS)
    assert props["tracking"]["enum"] == list(pipeline.TRACKING_BACKENDS)
    assert props["step_mode"]["enum"] == list(pipeline.STEP_MODES)
    assert props["solver"]["enum"] == list(pipeline.SOLVERS)
