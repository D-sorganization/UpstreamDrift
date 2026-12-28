"""Unit tests for the headless injury_analysis tool contract (Refs #17252)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from src.shared.python.injury.injury_risk import (
    InjuryRiskReport,
    RiskLevel,
)
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    validate_against_manifest,
    validate_inputs,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _defaults(contract: Any) -> dict[str, Any]:
    return {
        name: prop["default"]
        for name, prop in contract.input_schema["properties"].items()
        if "default" in prop
    }


def test_injury_analysis_tool_contract_imports_without_qt_or_cv2() -> None:
    expected = (
        REPO_ROOT / "src" / "tools" / "injury_analysis" / "tool_contract.py"
    ).resolve()
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        f"root = Path({str(REPO_ROOT)!r}).resolve()\n"
        f"expected = Path({str(expected)!r}).resolve()\n"
        "sys.path.insert(0, str(root))\n"
        "sys.modules['PyQt6'] = None\n"
        "sys.modules['PyQt6.QtWidgets'] = None\n"
        "sys.modules['cv2'] = None\n"
        "from src.tools.injury_analysis import tool_contract as tc\n"
        "actual = Path(tc.__file__).resolve()\n"
        "if actual != expected:\n"
        "    raise SystemExit(f'{actual} != {expected}')\n"
        "c = tc.injury_analysis_contract()\n"
        "if c.tool_id != 'injury_analysis':\n"
        "    raise SystemExit(c.tool_id)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_injury_analysis_contract_matches_manifest_registry_and_schema() -> None:
    from src.tools.injury_analysis.tool_contract import injury_analysis_contract

    contract = injury_analysis_contract()
    assert contract.tool_id == "injury_analysis"
    validate_against_manifest(contract)

    registry = ToolContractRegistry()
    registry.register(contract)
    assert registry.get("injury_analysis").tool_id == "injury_analysis"

    envelope_schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), envelope_schema)

    props = contract.input_schema["properties"]
    # The page shows ``minimum`` and preselects ``default``; both must be stated.
    for name, prop in props.items():
        assert {"default", "minimum", "maximum"} <= set(prop), name


def test_injury_analysis_defaults_run_and_every_input_reaches_the_scorer() -> None:
    from src.tools.injury_analysis.tool_contract import (
        evaluate_injury_risk,
        injury_analysis_contract,
    )

    contract = injury_analysis_contract()
    defaults = _defaults(contract)
    report = evaluate_injury_risk(validate_inputs(contract, defaults))
    assert isinstance(report, InjuryRiskReport)
    assert math.isfinite(report.overall_risk_score)
    assert isinstance(report.overall_risk_level, RiskLevel)

    for name, prop in contract.input_schema["properties"].items():
        changed = validate_inputs(contract, {name: prop["maximum"]})
        assert evaluate_injury_risk(changed) != report, name


@pytest.mark.parametrize(
    "override",
    [
        {"focus_regions": ["low_back"]},
        {"tempo_ratio": 0.0},
        {"peak_compression_bw": -1.0},
        {"peak_lateral_shear_bw": float("nan")},
        {"x_factor_stretch_deg": float("inf")},
        {"acwr": -0.2},
        {"weekly_swings": -5},
        {"unknown_key": 1},
        {"peak_compression_bw": True},
        {"tempo_ratio": False},
        {"weekly_swings": True},
        {"weekly_swings": 3.5},
        {"acwr": "high"},
        {"peak_compression_bw": 999.0},
    ],
)
def test_injury_analysis_contract_fails_closed_on_invalid_inputs(
    override: dict[str, Any],
) -> None:
    from src.tools.injury_analysis.tool_contract import injury_analysis_contract

    contract = injury_analysis_contract()
    payload = {**_defaults(contract), **override}
    with pytest.raises((InvalidToolInputsError, ValueError)):
        validate_inputs(contract, payload)


@pytest.mark.parametrize(
    "override",
    [
        {"peak_compression_bw": True},
        {"tempo_ratio": False},
        {"peak_compression_bw": float("nan")},
        {"acwr": "high"},
    ],
)
def test_evaluate_injury_risk_rejects_bool_and_wrong_types(
    override: dict[str, Any],
) -> None:
    from src.tools.injury_analysis.tool_contract import (
        evaluate_injury_risk,
        injury_analysis_contract,
    )

    payload = {**_defaults(injury_analysis_contract()), **override}
    with pytest.raises(ValueError):
        evaluate_injury_risk(payload)
