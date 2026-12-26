"""Headless tool contract tests for force_overlays (Epic #17252)."""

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

from src.api.models.requests import VALID_FORCE_TYPES, ForceOverlayRequest  # noqa: E402
from src.api.routes import force_overlays_tool_contract as contract_mod  # noqa: E402
from src.api.services.force_overlay_service import (  # noqa: E402
    style_from_request_params,
)
from src.shared.python.force_overlay import WrenchKind  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"
_SCALE_MODES = ("fixed", "body_weight", "peak")


def test_force_overlays_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.force_overlays_contract()
    assert contract.tool_id == "force_overlays"
    assert contract.title == "Force Overlays"
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.force_overlays_tool_contract import force_overlays_contract; "
        "assert force_overlays_contract().tool_id == 'force_overlays'"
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


def test_defaults_scale_modes_and_force_types_round_trip() -> None:
    contract = contract_mod.force_overlays_contract()
    props = contract.input_schema["properties"]
    assert props["force_types"]["default"] == ["applied"]
    force_types = props["force_types"]["items"]["enum"]
    assert force_types == sorted(VALID_FORCE_TYPES - {"bias"})
    assert tuple(props["scale_mode"]["enum"]) == _SCALE_MODES

    filled_default = validate_inputs(contract, {})
    req_default = ForceOverlayRequest.model_validate(filled_default)
    assert req_default.force_types == ["applied"]
    assert req_default.scale_mode == "fixed"

    for mode in _SCALE_MODES:
        filled = validate_inputs(
            contract, {"scale_mode": mode, "reference_force_n": 800.0}
        )
        assert ForceOverlayRequest.model_validate(filled).scale_mode == mode

    for ftype in force_types:
        filled = validate_inputs(contract, {"force_types": [ftype]})
        assert ForceOverlayRequest.model_validate(filled).force_types == [ftype]


def test_invalid_inputs_raise_validation_error() -> None:
    contract = contract_mod.force_overlays_contract()
    for bad in (
        {"scale_mode": "invalid"},
        {"scale_factor": 0.0},
        {"scale_factor": 1.5},
        {"reference_length_m": 0.0},
        {"force_types": ["bogus"]},
        {"force_types": []},
        {"force_types": ["bias"]},
        {"groups": ["bogus"]},
        {"unknown": 1},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)


@pytest.mark.parametrize("mode", ["body_weight", "peak"])
def test_reference_modes_need_a_reference_force(mode: str) -> None:
    contract = contract_mod.force_overlays_contract()
    with pytest.raises(InvalidToolInputsError) as refused:
        validate_inputs(contract, {"scale_mode": mode})
    assert refused.value.errors[0].field == "reference_force_n"


def test_every_input_reaches_the_overlay() -> None:
    """The page sends text for a text input, which no list or mapping accepts."""
    contract = contract_mod.force_overlays_contract()
    controls = {name: hint.control for name, hint in contract.ui_hints.fields.items()}
    assert "text" not in controls.values()

    inputs = validate_inputs(contract, {})
    assert inputs.pop("enabled") is True
    for name in contract.input_schema["properties"]["force_types"]["items"]["enum"]:
        kinds = style_from_request_params(**(inputs | {"force_types": [name]})).kinds
        assert (kinds == frozenset(WrenchKind)) == (name == "all")
