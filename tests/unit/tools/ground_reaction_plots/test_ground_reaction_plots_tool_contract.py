"""Unit tests for the headless Ground Reaction Plots tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.force_plates.open_fp_format.declared_import import (
    COP_SKEW_CHOICES,
)
from src.shared.python.force_plates.open_fp_format.overlay_file import DEFAULT_COVERAGE
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.ground_reaction_plots.plate_import_form import (
    ALIGNMENT_KINDS,
    HANDEDNESS_CHOICES,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Ground Reaction Plots tool contract module."""
    from src.tools.ground_reaction_plots import tool_contract

    return tool_contract


def test_ground_reaction_plots_contract_imports_without_pyqt6() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.ground_reaction_plots.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.ground_reaction_plots_contract(); "
        "assert contract.tool_id == 'ground_reaction_plots'; "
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


def test_ground_reaction_plots_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.ground_reaction_plots_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "ground_reaction_plots"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("ground_reaction_plots") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "grf_summary",
        "force_traces",
        "plate_record",
    )


def test_ground_reaction_plots_contract_defaults_and_validation() -> None:
    """Defaults validate cleanly and invalid options or unknown fields fail closed."""
    mod = _load_contract_module()
    contract = mod.ground_reaction_plots_contract()

    resolved = validate_inputs(contract, {})
    assert resolved["handedness"] == "RH"
    assert resolved["alignment_kind"] == "manual"
    assert resolved["cop_skew"] == "unknown"
    assert resolved["min_coverage"] == DEFAULT_COVERAGE
    assert resolved["plate_file"] is None
    assert resolved["cross_correlation_model"] is None
    assert set(resolved) == set(ordered_fields(contract))

    for bad_input, match in (
        ({"handedness": "BOTH"}, "handedness"),
        ({"alignment_kind": "guessed"}, "alignment_kind"),
        ({"cop_skew": "correlated"}, "cop_skew"),
        ({"min_coverage": 0.0}, "min_coverage"),
        ({"surprise_field": True}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)


def test_ground_reaction_plots_contract_enum_parity() -> None:
    """Schema enums stay in lockstep with plate_import_form and declared_import."""
    mod = _load_contract_module()
    contract = mod.ground_reaction_plots_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["alignment_kind"]["enum"] == list(ALIGNMENT_KINDS)
    assert props["handedness"]["enum"] == list(HANDEDNESS_CHOICES)
    assert props["cop_skew"]["enum"] == list(COP_SKEW_CHOICES)
    for field_name in ("alignment_kind", "handedness", "cop_skew"):
        for value in props[field_name]["enum"]:
            assert validate_inputs(contract, {field_name: value})[field_name] == value
