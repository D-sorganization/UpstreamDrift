"""Headless versioned tool-contract tests for config_setup_wizard (#17252)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.config.setup_wizard import (
    SetupWizardViewModel,
    validate_canonical_setup_config,
)
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    validate_inputs,
)
from src.tools.config_setup_wizard.tool_contract import (
    SCHEMA_VERSION,
    build_setup_config,
    config_setup_wizard_contract,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"

_REQUIRED_FIELDS = frozenset(
    {
        "model_canonical_id",
        "model_joint_names",
        "model_nq",
        "model_nv",
        "calibration_subject_id",
    }
)
_VALID_REQUIRED_INPUTS: dict[str, Any] = {
    "model_canonical_id": "golfer_canonical_v2",
    "model_joint_names": "pelvis_tx,pelvis_ty,pelvis_tz",
    "model_nq": 37,
    "model_nv": 36,
    "calibration_subject_id": "subject_001",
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
    expected_enums = {
        "convention": ["canonical-v2"],
        "units": ["SI"],
        "world_frame": ["world_Zup"],
        "calibration_status": ["incomplete", "complete"],
    }
    select_fields: set[str] = set()
    for name, hint in contract.ui_hints.fields.items():
        if hint.control == "select":
            select_fields.add(name)
            prop = props[name]
            assert isinstance(prop, dict), name
            enum_vals = prop.get("enum")
            assert isinstance(enum_vals, list) and len(enum_vals) > 0, name
            assert enum_vals == expected_enums[name], name
    assert select_fields == set(expected_enums)
    assert contract.ui_hints.fields["gravity"].unit == "m/s^2"
    gravity_prop = props["gravity"]
    assert isinstance(gravity_prop, dict)
    assert gravity_prop["default"] == [0.0, 0.0, -float(GRAVITY_M_S2)]
    nq_help = contract.ui_hints.fields["model_nq"].help
    nv_help = contract.ui_hints.fields["model_nv"].help
    assert isinstance(nq_help, str) and "nq == nv + 1" in nq_help
    assert isinstance(nv_help, str) and "nq == nv + 1" in nv_help


def test_empty_and_partial_inputs_fail_closed() -> None:
    contract = config_setup_wizard_contract()
    required = contract.input_schema.get("required")
    assert isinstance(required, list)
    assert set(required) == _REQUIRED_FIELDS

    with pytest.raises(InvalidToolInputsError) as exc_info:
        validate_inputs(contract, {})
    assert {e.field for e in exc_info.value.errors} >= _REQUIRED_FIELDS

    for missing in sorted(_REQUIRED_FIELDS):
        partial = {k: v for k, v in _VALID_REQUIRED_INPUTS.items() if k != missing}
        with pytest.raises(InvalidToolInputsError) as partial_exc:
            validate_inputs(contract, partial)
        assert missing in {e.field for e in partial_exc.value.errors}

    filled_required = validate_inputs(contract, _VALID_REQUIRED_INPUTS)
    assert filled_required["calibration_status"] == "incomplete"
    assert filled_required["calibration_validated"] is False
    req_report = validate_canonical_setup_config(build_setup_config(filled_required))
    assert not req_report.is_valid
    assert "CC36_CALIBRATION_INCOMPLETE" in {i.code for i in req_report.errors}

    incomplete_filled = validate_inputs(
        contract,
        {**_VALID_REQUIRED_INPUTS, "calibration_status": "incomplete"},
    )
    assert incomplete_filled["calibration_validated"] is False
    inc_report = validate_canonical_setup_config(build_setup_config(incomplete_filled))
    assert not inc_report.is_valid
    assert "CC36_CALIBRATION_INCOMPLETE" in {i.code for i in inc_report.errors}


def test_invalid_schema_inputs_rejected() -> None:
    contract = config_setup_wizard_contract()
    bad_overrides: list[dict[str, Any]] = [
        {"model_nq": 0},
        {"model_nv": 0},
        {"gravity": [0.0, 0.0]},
        {"model_canonical_id": "   "},
        {"model_joint_names": ","},
        {"model_joint_names": " , , "},
        {"calibration_subject_id": "   "},
        {"calibration_status": "pending"},
        {"calibration_status": "invalid"},
    ]
    for override in bad_overrides:
        payload = {**_VALID_REQUIRED_INPUTS, **override}
        with pytest.raises(InvalidToolInputsError, match=next(iter(override))):
            validate_inputs(contract, payload)


def test_complete_inputs_and_branches_round_trip_through_wizard() -> None:
    contract = config_setup_wizard_contract()

    filled_complete = validate_inputs(
        contract,
        {
            **_VALID_REQUIRED_INPUTS,
            "calibration_status": "complete",
            "calibration_validated": True,
        },
    )
    cfg_complete = build_setup_config(filled_complete)
    report_complete = validate_canonical_setup_config(cfg_complete)
    assert report_complete.is_valid, report_complete.issues

    vm = SetupWizardViewModel()
    assert vm.current_step == "units_frames"
    for expected_step in ("model", "calibration", "review"):
        snap = vm.advance(cfg_complete)
        assert snap.current_step == expected_step

    status_only = validate_inputs(
        contract, {**_VALID_REQUIRED_INPUTS, "calibration_status": "complete"}
    )
    assert validate_canonical_setup_config(build_setup_config(status_only)).is_valid

    flag_only = validate_inputs(
        contract, {**_VALID_REQUIRED_INPUTS, "calibration_validated": True}
    )
    assert validate_canonical_setup_config(build_setup_config(flag_only)).is_valid

    dim_filled = validate_inputs(
        contract,
        {
            **_VALID_REQUIRED_INPUTS,
            "calibration_status": "complete",
            "model_nq": 36,
            "model_nv": 36,
        },
    )
    dim_report = validate_canonical_setup_config(build_setup_config(dim_filled))
    dim_codes = {issue.code for issue in dim_report.errors}
    assert "CC36_MODEL_DIMENSIONS" in dim_codes


def test_build_setup_config_rejects_non_mapping() -> None:
    with pytest.raises(TypeError, match="mapping"):
        build_setup_config(cast(Any, "not-a-mapping"))
