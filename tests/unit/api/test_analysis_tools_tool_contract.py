"""Headless tool contract tests for analysis_tools_api (Epic #17252)."""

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

from src.api.routes import analysis_tools_contract as contract_mod  # noqa: E402
from src.api.routes.analysis_tools import ContractionEstimateRequest  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_analysis_tools_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.analysis_tools_contract()
    assert contract.tool_id == "analysis_tools_api"
    assert contract.title == "Analysis Tools"
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.analysis_tools_contract import analysis_tools_contract; "
        "assert analysis_tools_contract().tool_id == 'analysis_tools_api'"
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


def test_defaults_and_explicit_values_round_trip() -> None:
    contract = contract_mod.analysis_tools_contract()
    filled_default = validate_inputs(contract, {})
    req_default = ContractionEstimateRequest.model_validate(filled_default)
    assert req_default.decay_rate == pytest.approx(1.0)
    assert req_default.dimension == 3
    assert req_default.n_steps == 100

    filled = validate_inputs(
        contract,
        {
            "decay_rate": 2.5,
            "dimension": 4,
            "horizon": 0.5,
            "n_steps": 50,
            "n_trials": 8,
            "perturbation_scale": 1e-4,
        },
    )
    req = ContractionEstimateRequest.model_validate(filled)
    assert req.decay_rate == pytest.approx(2.5)
    assert req.dimension == 4


def test_invalid_inputs_raise_validation_error() -> None:
    contract = contract_mod.analysis_tools_contract()
    for bad in (
        {"decay_rate": 0.0},
        {"dimension": 0},
        {"n_steps": 1},
        {"perturbation_scale": 0.0},
        {"unknown": 1},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)
