"""Unit tests for the headless Spine Viewer tool contract (Refs #17252)."""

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
from src.tools.spine_viewer.core import LOAD_QUANTITIES

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Spine Viewer tool contract module."""
    from src.tools.spine_viewer import tool_contract

    return tool_contract


def test_spine_viewer_contract_imports_without_pyqt6_or_matplotlib() -> None:
    """Importing tool_contract and building the contract loads no PyQt6 or matplotlib."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.spine_viewer.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.spine_viewer_contract(); "
        "assert contract.tool_id == 'spine_viewer'; "
        "qt_mods = sorted(m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.')); "
        "assert not qt_mods, qt_mods; "
        "assert 'matplotlib' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_spine_viewer_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.spine_viewer_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "spine_viewer"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("spine_viewer") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "load_heatmap",
        "study_receipt",
    )


def test_spine_viewer_contract_defaults_and_fail_closed_validation() -> None:
    """A receipt is required, and removed/unknown fields fail closed."""
    mod = _load_contract_module()
    contract = mod.spine_viewer_contract()
    receipt = {"receipt_path": "study_receipt.json"}

    resolved = validate_inputs(contract, receipt)
    assert set(resolved) == {"receipt_path", "load_quantity"}
    assert resolved["load_quantity"] == "compression"
    assert resolved["receipt_path"] == "study_receipt.json"
    assert set(resolved) == set(ordered_fields(contract))

    with pytest.raises(InvalidToolInputsError, match="receipt_path"):
        validate_inputs(contract, {})
    for bad_input, match in (
        ({"load_quantity": "torsion"}, "load_quantity"),
        ({"show_unqualified_banner": False}, "show_unqualified_banner"),
        ({"coupling_law": "bruno2015_regional"}, "coupling_law"),
        ({"scientific_status_filter": "certified"}, "scientific_status_filter"),
        ({"surprise_field": True}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, {**receipt, **bad_input})


def test_spine_viewer_contract_enum_parity() -> None:
    """Schema enum stays in lockstep with core.LOAD_QUANTITIES."""
    mod = _load_contract_module()
    contract = mod.spine_viewer_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["load_quantity"]["enum"] == list(LOAD_QUANTITIES)
