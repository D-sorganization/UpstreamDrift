"""Headless tool contract tests for video_analyzer (Epic #17252)."""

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

from src.api.config import (  # noqa: E402
    DEFAULT_CONFIDENCE,
    MAX_CONFIDENCE,
    MIN_CONFIDENCE,
    VALID_ESTIMATOR_TYPES,
)
from src.api.routes import video_analyzer_tool_contract as contract_mod  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_video_analyzer_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.video_analyzer_contract()
    assert contract.tool_id == "video_analyzer"
    assert contract.title == "Video Analyzer (Pose & Motion Tracking)"
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.video_analyzer_tool_contract import video_analyzer_contract; "
        "c = video_analyzer_contract(); "
        "assert c.tool_id == 'video_analyzer'; "
        "assert 'mediapipe' in c.input_schema['properties']['estimator_type']['enum']"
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


def test_defaults_and_every_estimator_type_round_trip() -> None:
    contract = contract_mod.video_analyzer_contract()
    expected = sorted(VALID_ESTIMATOR_TYPES)
    assert contract.input_schema["properties"]["estimator_type"]["enum"] == expected

    filled_default = validate_inputs(contract, {})
    model_default = contract_mod.VideoAnalyzerContractInputs.model_validate(
        filled_default
    )
    assert model_default.estimator_type in VALID_ESTIMATOR_TYPES
    assert MIN_CONFIDENCE <= model_default.min_confidence <= MAX_CONFIDENCE
    assert model_default.min_confidence == pytest.approx(DEFAULT_CONFIDENCE)
    assert isinstance(model_default.enable_smoothing, bool)

    for est in expected:
        filled = validate_inputs(contract, {"estimator_type": est})
        parsed = contract_mod.VideoAnalyzerContractInputs.model_validate(filled)
        assert parsed.estimator_type in VALID_ESTIMATOR_TYPES
        assert MIN_CONFIDENCE <= parsed.min_confidence <= MAX_CONFIDENCE
        assert isinstance(parsed.enable_smoothing, bool)


def test_invalid_inputs_raise_validation_error() -> None:
    contract = contract_mod.video_analyzer_contract()
    for bad in (
        {"estimator_type": "unknown_backend"},
        {"min_confidence": -0.1},
        {"min_confidence": 1.1},
        {"extra": 1},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)
