"""Headless tool contract tests for motion_capture (Epic #17252)."""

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

from src.api.routes import motion_capture_tool_contract as contract_mod  # noqa: E402
from src.api.routes.motion_capture import CaptureSessionRequest  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"
_SOURCES = ("c3d", "openpose", "mediapipe")


def test_motion_capture_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.motion_capture_contract()
    assert contract.tool_id == "motion_capture"
    assert contract.title == "Motion Capture"
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.motion_capture_tool_contract import motion_capture_contract; "
        "assert motion_capture_contract().tool_id == 'motion_capture'"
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


def test_defaults_and_every_source_type_round_trip() -> None:
    contract = contract_mod.motion_capture_contract()
    assert tuple(contract.input_schema["properties"]["source_type"]["enum"]) == _SOURCES

    filled_default = validate_inputs(contract, {})
    req_default = CaptureSessionRequest.model_validate(filled_default)
    assert req_default.source_type == "mediapipe"
    assert req_default.frame_rate == pytest.approx(30.0)

    for src in _SOURCES:
        filled = validate_inputs(contract, {"source_type": src, "frame_rate": 120.0})
        req = CaptureSessionRequest.model_validate(filled)
        assert req.source_type == src
        assert req.frame_rate == pytest.approx(120.0)


def test_invalid_inputs_raise_validation_error() -> None:
    contract = contract_mod.motion_capture_contract()
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"source_type": "vicon_raw"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"frame_rate": 0.0})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"unexpected": True})
