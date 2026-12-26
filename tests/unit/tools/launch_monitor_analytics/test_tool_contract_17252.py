"""Unit tests for the headless Launch Monitor Analytics tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import get_args

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from shared.python.launch_monitor.flexible_analysis import FlexibleAnalysisRequest
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.launch_monitor_model import (
    AnalysisMode,
    CorrelationMethod,
    MissingPolicy,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Launch Monitor Analytics tool contract module."""
    from src.tools.launch_monitor_analytics import tool_contract

    return tool_contract


def test_launch_monitor_analytics_contract_imports_without_pyqt6() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.launch_monitor_analytics.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.launch_monitor_analytics_contract(); "
        "assert contract.tool_id == 'launch_monitor_analytics'; "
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


def test_launch_monitor_analytics_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.launch_monitor_analytics_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "launch_monitor_analytics"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("launch_monitor_analytics") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "analysis_report",
        "reproducibility_manifest",
    )


def test_launch_monitor_analytics_contract_defaults_and_validation() -> None:
    """Defaults construct FlexibleAnalysisRequest cleanly and bad inputs fail closed."""
    mod = _load_contract_module()
    contract = mod.launch_monitor_analytics_contract()

    resolved = validate_inputs(contract, {})
    assert resolved["outcome"] == "carry_distance"
    assert resolved["predictors"] == ["club_speed"]
    assert resolved["analysis_mode"] == "comprehensive"
    assert resolved["correlation_method"] == "pearson"
    assert resolved["missing_policy"] == "pairwise"
    assert resolved["confidence_level"] == 0.95
    assert resolved["min_samples"] == 10
    assert resolved["allow_aggregate"] is False
    assert resolved["group_by"] is None
    assert set(resolved) == set(ordered_fields(contract))

    req = FlexibleAnalysisRequest(
        **(resolved | {"predictors": tuple(resolved["predictors"])})
    )
    assert req.outcome == "carry_distance"
    assert req.predictors == ("club_speed",)

    with pytest.raises(ValidationError, match="unique"):
        mod.LaunchMonitorAnalyticsToolInputs(predictors=["club_speed", "club_speed"])
    with pytest.raises(ValidationError, match="non-empty"):
        mod.LaunchMonitorAnalyticsToolInputs(predictors=["  "])

    for bad_input, match in (
        ({"predictors": []}, "predictors"),
        ({"predictors": ["club_speed", "club_speed"]}, "predictors"),
        ({"predictors": [""]}, "predictors"),
        ({"analysis_mode": "guess"}, "analysis_mode"),
        ({"correlation_method": "cosine"}, "correlation_method"),
        ({"missing_policy": "impute"}, "missing_policy"),
        ({"confidence_level": 1.0}, "confidence_level"),
        ({"confidence_level": 0.4}, "confidence_level"),
        ({"min_samples": 2}, "min_samples"),
        ({"surprise_field": True}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)


def test_launch_monitor_analytics_contract_enum_parity() -> None:
    """Schema enums stay in lockstep with launch_monitor_model Literal types."""
    mod = _load_contract_module()
    contract = mod.launch_monitor_analytics_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["analysis_mode"]["enum"] == list(get_args(AnalysisMode))
    assert props["correlation_method"]["enum"] == list(get_args(CorrelationMethod))
    assert props["missing_policy"]["enum"] == list(get_args(MissingPolicy))
