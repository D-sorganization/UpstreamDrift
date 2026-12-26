"""Headless versioned tool-contract tests for config_setup_wizard (#17252)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.config.setup_wizard import (
    SetupWizardViewModel,
    validate_canonical_setup_config,
)
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    validate_inputs,
)
from src.tools.config_setup_wizard.tool_contract import (
    SCHEMA_VERSION,
    config_setup_wizard_contract,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _to_setup_config(filled: dict[str, Any]) -> dict[str, Any]:
    joints = [
        name.strip()
        for name in str(filled["model_joint_names"]).split(",")
        if name.strip()
    ]
    return {
        "convention": filled["convention"],
        "units": filled["units"],
        "world_frame": filled["world_frame"],
        "gravity": filled["gravity"],
        "model": {
            "canonical_id": filled["model_canonical_id"],
            "joint_names": joints,
            "nq": filled["model_nq"],
            "nv": filled["model_nv"],
        },
        "calibration": {
            "status": filled["calibration_status"],
            "validated": filled["calibration_validated"],
            "subject_id": filled["calibration_subject_id"],
        },
    }


def test_config_setup_wizard_contract_schema_and_headless_import() -> None:
    contract = config_setup_wizard_contract()
    assert contract.tool_id == "config_setup_wizard"
    assert contract.schema_version == SCHEMA_VERSION == 1
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; "
        "sys.modules['PyQt6'] = None; "
        "sys.modules['cv2'] = None; "
        "sys.modules['fastapi'] = None; "
        "sys.modules['matplotlib'] = None; "
        "from src.tools.config_setup_wizard.tool_contract import "
        "config_setup_wizard_contract; "
        "c = config_setup_wizard_contract(); "
        "assert c.tool_id == 'config_setup_wizard'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_select_hints_declare_non_empty_enums() -> None:
    contract = config_setup_wizard_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    for name, hint in contract.ui_hints.fields.items():
        if hint.control == "select":
            prop = props[name]
            assert isinstance(prop, dict), name
            enum_vals = prop.get("enum")
            assert isinstance(enum_vals, list) and len(enum_vals) > 0, name
    assert contract.ui_hints.fields["gravity"].unit == "m/s^2"


def test_invalid_schema_inputs_rejected() -> None:
    contract = config_setup_wizard_contract()
    bad_payloads: list[dict[str, Any]] = [
        {"model_nq": 0},
        {"model_nv": 0},
        {"gravity": [0.0, 0.0]},
        {"model_canonical_id": "   "},
        {"calibration_subject_id": "   "},
        {"calibration_status": "invalid"},
    ]
    for payload in bad_payloads:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, payload)


def test_defaults_and_enum_branches_round_trip_through_wizard() -> None:
    contract = config_setup_wizard_contract()

    filled_default = validate_inputs(contract, {})
    cfg_default = _to_setup_config(filled_default)
    report_default = validate_canonical_setup_config(cfg_default)
    assert report_default.is_valid, report_default.issues

    vm = SetupWizardViewModel()
    assert vm.current_step == "units_frames"
    for expected_step in ("model", "calibration", "review"):
        snap = vm.advance(cfg_default)
        assert snap.current_step == expected_step

    pending_filled = validate_inputs(
        contract,
        {"calibration_status": "pending", "calibration_validated": False},
    )
    pending_report = validate_canonical_setup_config(_to_setup_config(pending_filled))
    pending_codes = {issue.code for issue in pending_report.errors}
    assert "CC36_CALIBRATION_INCOMPLETE" in pending_codes

    dim_filled = validate_inputs(contract, {"model_nq": 36, "model_nv": 36})
    dim_report = validate_canonical_setup_config(_to_setup_config(dim_filled))
    dim_codes = {issue.code for issue in dim_report.errors}
    assert "CC36_MODEL_DIMENSIONS" in dim_codes
