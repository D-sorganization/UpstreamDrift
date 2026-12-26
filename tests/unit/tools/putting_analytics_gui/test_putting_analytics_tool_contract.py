"""Unit tests for the headless Putting Analytics tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.putting_analytics import service as pa_service
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.putting_analytics_gui import core as pa_core

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Putting Analytics tool contract module."""
    from src.tools.putting_analytics_gui import tool_contract

    return tool_contract


def test_putting_analytics_contract_imports_without_pyqt6() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.putting_analytics_gui.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.putting_analytics_contract(); "
        "assert contract.tool_id == 'putting_analytics'; "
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


def test_putting_analytics_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.putting_analytics_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "putting_analytics"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("putting_analytics") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "study_report",
        "dispersion",
        "study_record",
    )


def test_putting_analytics_contract_defaults_and_fail_closed_validation() -> None:
    """Defaults validate cleanly and out-of-bounds or unknown inputs fail closed."""
    mod = _load_contract_module()
    contract = mod.putting_analytics_contract()

    resolved = validate_inputs(contract, {})
    assert resolved["mode"] == "optimize"
    assert resolved["objective"] == "sg"
    assert resolved["distance_ft"] == 10.0
    assert resolved["grade_pct"] == 0.0
    assert resolved["aspect_deg"] == 0.0
    assert resolved["stimp"] == 10.0
    assert resolved["line_sd_deg"] == 1.0
    assert resolved["speed_sd"] == 0.08
    assert resolved["n_samples"] == 200
    assert resolved["seed"] == 0
    assert set(resolved) == set(ordered_fields(contract))

    for bad_input, match in (
        ({"mode": "unknown"}, "mode"),
        ({"objective": "max_spin"}, "objective"),
        ({"distance_ft": pa_service.MAX_DISTANCE_FT + 1.0}, "distance_ft"),
        ({"grade_pct": pa_service.MAX_GRADE_PCT + 0.5}, "grade_pct"),
        ({"stimp": pa_service.STIMP_RANGE[1] + 1.0}, "stimp"),
        ({"n_samples": pa_service.MAX_ROLLOUTS + 1}, "n_samples"),
        ({"seed": -1}, "seed"),
        ({"surprise_field": True}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)


def test_putting_analytics_contract_bounds_and_enums_match_service() -> None:
    """Schema enums and numeric bounds stay in lockstep with putting_analytics service."""
    mod = _load_contract_module()
    contract = mod.putting_analytics_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["mode"]["enum"] == list(pa_core.MODES)
    assert props["objective"]["enum"] == list(pa_service.OBJECTIVES)
    assert props["distance_ft"]["maximum"] == pa_service.MAX_DISTANCE_FT
    assert props["grade_pct"]["minimum"] == 0.0
    assert props["grade_pct"]["maximum"] == pa_service.MAX_GRADE_PCT
    assert props["stimp"]["minimum"] == pa_service.STIMP_RANGE[0]
    assert props["stimp"]["maximum"] == pa_service.STIMP_RANGE[1]
    assert props["n_samples"]["maximum"] == pa_service.MAX_ROLLOUTS
