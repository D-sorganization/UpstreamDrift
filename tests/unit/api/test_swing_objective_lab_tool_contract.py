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

from fastapi import HTTPException  # noqa: E402
from jsonschema import Draft202012Validator  # noqa: E402

from src.api.routes import swing_objectives  # noqa: E402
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
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"preset_name": "Tour driver"})


def test_objectives_can_be_chosen_and_start_with_all_of_them() -> None:
    """Without a select hint the page sends typed text, which is no array."""
    contract = contract_mod.swing_objective_lab_contract()
    keys = list(contract_mod.OBJECTIVE_KEYS)
    field = contract.input_schema["properties"]["objective_keys"]
    assert contract.ui_hints.fields["objective_keys"].control == "select"
    assert field["items"]["enum"] == keys

    filled = validate_inputs(contract, {})
    assert SwingObjectiveCompareRequest.model_validate(filled).objective_keys == keys
    for refused in ([], keys[:1], [keys[0], keys[0]], ["clubhead_speed", "luck"]):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"objective_keys": refused})


def test_objective_keys_match_the_optimizer() -> None:
    try:
        optimizer = swing_objectives._get_swing_objectives_module()
    except HTTPException as exc:
        pytest.skip(f"swing objective optimizer not installed: {exc.detail}")
    assert contract_mod.OBJECTIVE_KEYS == tuple(optimizer.SWING_OBJECTIVES)


def test_every_select_hint_has_schema_options() -> None:
    """Mirror ui/src/api/toolContract.ts: every select control must expose options."""
    contract = contract_mod.swing_objective_lab_contract()
    props = contract.input_schema["properties"]
    for name, hint in contract.ui_hints.fields.items():
        if hint.control != "select":
            continue
        raw = props[name]
        if isinstance(raw.get("anyOf"), list):
            branches = [b for b in raw["anyOf"] if b.get("type") != "null"]
            assert len(branches) == 1, f"{name} has ambiguous anyOf"
            raw = branches[0]
        choice = (
            raw["items"]
            if raw.get("type") == "array" and isinstance(raw.get("items"), dict)
            else raw
        )
        options = choice.get("enum") or ([choice["const"]] if "const" in choice else [])
        assert options, f"input {name!r} is a select without options"


def test_ui_hint_help_matches_request_model_descriptions() -> None:
    """Keep field help text derived from SwingObjectiveCompareRequest (zero drift)."""
    contract = contract_mod.swing_objective_lab_contract()
    model_props = SwingObjectiveCompareRequest.model_json_schema()["properties"]
    for name, hint in contract.ui_hints.fields.items():
        assert hint.help == model_props[name]["description"], name
