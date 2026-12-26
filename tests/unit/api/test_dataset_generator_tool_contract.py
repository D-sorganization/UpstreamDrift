"""Headless tool contract tests for dataset_generator (Epic #17252)."""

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

from src.api.routes import dataset_tool_contract as contract_mod  # noqa: E402
from src.api.routes.dataset import DatasetGenerationRequest  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"
_FORMATS = ("hdf5", "sqlite", "csv")


def test_dataset_generator_contract_schema_no_router_no_path_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.dataset_generator_contract()
    assert contract.tool_id == "dataset_generator"
    assert "output_path" not in contract.input_schema["properties"]
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.dataset_tool_contract import dataset_generator_contract; "
        "assert dataset_generator_contract().tool_id == 'dataset_generator'"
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


def test_defaults_and_every_export_format_round_trip() -> None:
    contract = contract_mod.dataset_generator_contract()
    assert (
        tuple(contract.input_schema["properties"]["export_format"]["enum"]) == _FORMATS
    )

    filled_default = validate_inputs(contract, {})
    req_default = DatasetGenerationRequest.model_validate(filled_default)
    assert req_default.num_samples == 10
    assert req_default.export_format == "hdf5"

    for fmt in _FORMATS:
        filled = validate_inputs(contract, {"export_format": fmt})
        req = DatasetGenerationRequest.model_validate(filled)
        assert req.export_format == fmt


def test_invalid_inputs_raise_validation_error() -> None:
    contract = contract_mod.dataset_generator_contract()
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"export_format": "pickle"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"num_samples": 0})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"duration": 0})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"output_path": "/tmp/evil"})
