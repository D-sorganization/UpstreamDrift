"""Headless tool contract tests for swing_objective_lab (Epic #17252)."""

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

from src.api.routes import swing_objectives_tool_contract as contract_mod  # noqa: E402
from src.api.routes.swing_objectives import SwingObjectiveCompareRequest  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_swing_objective_lab_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.swing_objective_lab_contract()
    assert contract.tool_id == "swing_objective_lab"
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.swing_objectives_tool_contract import swing_objective_lab_contract; "
        "assert swing_objective_lab_contract().tool_id == 'swing_objective_lab'"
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


def test_defaults_round_trip_into_swing_objective_compare_request() -> None:
    contract = contract_mod.swing_objective_lab_contract()
    filled = validate_inputs(contract, {})
    req = SwingObjectiveCompareRequest.model_validate(filled)
    assert req.duration_s == pytest.approx(0.28)
    assert req.node_count == 21


def test_out_of_bounds_and_unknown_inputs_fail_validation() -> None:
    contract = contract_mod.swing_objective_lab_contract()
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"duration_s": 0.01})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"node_count": 2})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"unknown_param": 1})
