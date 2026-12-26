"""Unit tests for the headless ``anatomical_event_table`` tool contract (#17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.anatomical_event_table.tool_contract import (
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
    assert group_ids == ["source"]
    fields = ordered_fields(contract)
    assert set(fields) == set(contract.input_schema["properties"])

    registry = ToolContractRegistry([contract])
    assert registry.get("anatomical_event_table") == contract

    jsonschema = pytest.importorskip("jsonschema")
    schema_path = REPO_ROOT / "schemas" / "tool-contract-v1.json"
    v1_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), v1_schema)


def test_contract_needs_an_export_and_nothing_else() -> None:
    """The export is required, and no setting the table cannot honour is offered."""
    pytest.importorskip("jsonschema")
    contract = anatomical_event_table_contract()
    inputs = {"document_path": "table.json"}
    assert validate_inputs(contract, inputs) == inputs

    for missing in ({}, {"document_path": ""}):
        with pytest.raises(InvalidToolInputsError) as refused:
            validate_inputs(contract, missing)
        assert [error.field for error in refused.value.errors] == ["document_path"]
    for name, value in (("handedness", "left"), ("angle_units", "rad")):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {**inputs, name: value})
