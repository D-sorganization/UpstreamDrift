"""Headless tool contract tests for actuator_controls (Epic #17252)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("jsonschema")
pytest.importorskip("fastapi")

from jsonschema import Draft202012Validator  # noqa: E402

from src.api.models.requests import (  # noqa: E402
    VALID_ACTUATOR_CONTROL_TYPES,
    ActuatorCommandRequest,
)
from src.api.routes import actuator_controls_tool_contract as contract_mod  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_actuator_controls_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.actuator_controls_contract()
    assert contract.tool_id == "actuator_controls"
    assert contract.title == "Actuator Controls"
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.actuator_controls_tool_contract import actuator_controls_contract; "
        "assert actuator_controls_contract().tool_id == 'actuator_controls'"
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


def test_minimal_inputs_and_every_control_type_round_trip() -> None:
    contract = contract_mod.actuator_controls_contract()
    expected = sorted(VALID_ACTUATOR_CONTROL_TYPES)
    assert contract.input_schema["properties"]["control_type"]["enum"] == expected

    filled_min = validate_inputs(contract, {"actuator_index": 0, "value": 12.5})
    req_min = ActuatorCommandRequest.model_validate(filled_min)
    assert req_min.control_type == "constant"

    for ctype in expected:
        filled = validate_inputs(
            contract, {"actuator_index": 1, "value": 3.0, "control_type": ctype}
        )
        assert ActuatorCommandRequest.model_validate(filled).control_type == ctype


def test_invalid_inputs_raise_validation_error() -> None:
    contract = contract_mod.actuator_controls_contract()
    for bad in (
        {"actuator_index": 0, "value": 1.0, "control_type": "invalid"},
        {"actuator_index": -1, "value": 1.0},
        {"value": 1.0},
        {"actuator_index": 0},
        {"actuator_index": 0, "value": 1.0, "extra": 1},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)
