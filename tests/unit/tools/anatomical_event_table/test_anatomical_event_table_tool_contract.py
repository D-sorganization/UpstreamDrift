"""Unit tests for the headless ``anatomical_event_table`` tool contract (#17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.shared.python.anatomical_angles.event_table import TABLE_EVENTS, UNITS
from src.shared.python.core.handedness import validate_handedness
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.anatomical_event_table.tool_contract import (
    PHASE_FILTER_OPTIONS,
    TOOL_ID,
    TOOL_TITLE,
    anatomical_event_table_contract,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_tool_contract_imports_without_pyqt6_or_api() -> None:
    """Loading the contract in a fresh process must not import PyQt6 or src.api."""
    probe = (
        "import sys; "
        "from pathlib import Path; "
        f"root = Path({str(REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "from src.tools.anatomical_event_table import tool_contract as tc; "
        "mod_path = Path(tc.__file__).resolve(); "
        "assert mod_path.is_relative_to(root), f'{mod_path} outside {root}'; "
        "tc.anatomical_event_table_contract(); "
        "qt = [m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.')]; "
        "assert not qt, f'PyQt6 loaded: {qt}'; "
        "api = [m for m in sys.modules if m == 'src.api' or m.startswith('src.api.')]; "
        "assert not api, f'src.api loaded: {api}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_contract_registers_against_launcher_manifest_and_schema() -> None:
    """Contract must match v1 schema, manifest tile id, and registry rules."""
    contract = anatomical_event_table_contract()
    assert contract.tool_id == TOOL_ID == "anatomical_event_table"
    assert contract.title == TOOL_TITLE == "Anatomical Event Table"
    assert contract.schema_version == 1
    validate_against_manifest(contract)

    assert any(r.viewer == "report_preview" for r in contract.results)
    assert any(r.viewer == "download" for r in contract.results)

    group_ids = [g.id for g in contract.ui_hints.groups]
    assert group_ids == ["source", "filter", "display"]
    fields = ordered_fields(contract)
    assert set(fields) == set(contract.input_schema["properties"])

    registry = ToolContractRegistry([contract])
    assert registry.get("anatomical_event_table") == contract

    jsonschema = pytest.importorskip("jsonschema")
    schema_path = REPO_ROOT / "schemas" / "tool-contract-v1.json"
    v1_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), v1_schema)


def test_contract_enum_parity_with_event_table() -> None:
    """Phase filter and default angle unit must match ``event_table``."""
    contract = anatomical_event_table_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    phase_prop = props["phase_filter"]
    unit_prop = props["angle_units"]
    assert isinstance(phase_prop, dict)
    assert isinstance(unit_prop, dict)
    assert ("all", *TABLE_EVENTS) == PHASE_FILTER_OPTIONS
    assert tuple(phase_prop["enum"]) == PHASE_FILTER_OPTIONS
    assert unit_prop["default"] == UNITS["angle"]


def test_contract_validates_defaults_and_rejects_bad_inputs() -> None:
    """Defaults must validate cleanly and invalid inputs must fail closed."""
    pytest.importorskip("jsonschema")
    contract = anatomical_event_table_contract()
    defaults = validate_inputs(contract, {})
    assert defaults["document_path"] == ""
    assert defaults["handedness"] is None
    assert validate_inputs(contract, {"handedness": None})["handedness"] is None
    for h in ("right", "left"):
        assert (
            validate_handedness(
                str(validate_inputs(contract, {"handedness": h})["handedness"])
            )
            == h
        )
    for p in PHASE_FILTER_OPTIONS:
        assert validate_inputs(contract, {"phase_filter": p})["phase_filter"] == p
    for u in ("deg", "rad"):
        assert validate_inputs(contract, {"angle_units": u})["angle_units"] == u
    assert defaults["phase_filter"] == "all"
    assert defaults["include_unverified"] is True
    assert defaults["angle_units"] == "deg"
    assert defaults["decimal_places"] == 1

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"phase_filter": "backswing_mid"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"angle_units": "gon"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"handedness": "switch"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"decimal_places": 9})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"decimal_places": -1})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"unknown_param": True})
