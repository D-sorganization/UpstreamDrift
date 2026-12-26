"""Headless versioned tool-contract tests for swing_flight_pipeline (#17252)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.contracts import PreconditionError
from src.shared.python.physics.swing_ball_flight_pipeline import (
    PipelineResult,
    SwingBallFlightPipeline,
)
from src.shared.python.physics.swing_state_providers import (
    DEFAULT_CLUBHEAD_SPEED_MS,
    ManualSwingStateProvider,
    SwingStateConfig,
    available_swing_state_providers,
)
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    validate_inputs,
)
from src.tools.swing_flight_pipeline.tool_contract import (
    SCHEMA_VERSION,
    swing_flight_pipeline_contract,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_swing_flight_pipeline_contract_schema_and_headless_import() -> None:
    contract = swing_flight_pipeline_contract()
    assert contract.tool_id == "swing_flight_pipeline"
    assert contract.schema_version == SCHEMA_VERSION == 1
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; "
        "sys.modules['PyQt6'] = None; "
        "sys.modules['cv2'] = None; "
        "sys.modules['fastapi'] = None; "
        "sys.modules['matplotlib'] = None; "
        "sys.modules['mujoco'] = None; "
        "from src.tools.swing_flight_pipeline.tool_contract import "
        "swing_flight_pipeline_contract; "
        "c = swing_flight_pipeline_contract(); "
        "assert c.tool_id == 'swing_flight_pipeline'"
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


def test_provider_select_offers_only_providers_that_can_run() -> None:
    contract = swing_flight_pipeline_contract()
    providers = available_swing_state_providers()
    expected_ids = [p.provider_id for p in providers if p.is_available()]

    props = contract.input_schema["properties"]
    for name, hint in contract.ui_hints.fields.items():
        if hint.control == "select":
            enum_values = props[name].get("enum")
            assert isinstance(enum_values, list) and len(enum_values) > 0, name

    enum_ids = props["provider_id"]["enum"]
    assert enum_ids == expected_ids
    assert "manual" in enum_ids
    for unavailable in ("drake", "pinocchio"):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"provider_id": unavailable})


def test_bounds_align_with_swing_state_provider_contracts() -> None:
    contract = swing_flight_pipeline_contract()
    manual = ManualSwingStateProvider()

    invalid_cases: list[tuple[str, float]] = [
        ("clubhead_speed_ms", 0.0),
        ("clubhead_speed_ms", -5.0),
        ("loft_deg", 0.0),
        ("loft_deg", -1.0),
        ("loft_deg", 90.0),
        ("loft_deg", 95.0),
        ("clubhead_mass_kg", 0.0),
        ("clubhead_mass_kg", -0.05),
    ]
    for field_name, bad_val in invalid_cases:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {field_name: bad_val})
        with pytest.raises(PreconditionError):
            manual.get_swing_state(SwingStateConfig(**{field_name: bad_val}))


def test_defaults_presets_and_edges_round_trip_through_pipeline() -> None:
    contract = swing_flight_pipeline_contract()
    manual = ManualSwingStateProvider()
    pipeline = SwingBallFlightPipeline()

    default_filled = validate_inputs(contract, {})
    assert default_filled["provider_id"] == "manual"
    assert default_filled["clubhead_speed_ms"] == DEFAULT_CLUBHEAD_SPEED_MS

    payloads = [
        {},
        {"provider_id": "manual", "clubhead_speed_ms": 50.0, "loft_deg": 10.5},
        {"provider_id": "manual", "clubhead_speed_ms": 35.0, "loft_deg": 34.0},
        {"provider_id": "manual", "clubhead_speed_ms": 28.0, "loft_deg": 46.0},
        {"provider_id": "manual", "loft_deg": 0.5, "clubhead_mass_kg": 0.15},
        {"provider_id": "manual", "loft_deg": 89.5, "clubhead_mass_kg": 0.35},
    ]
    for payload in payloads:
        filled = validate_inputs(contract, payload)
        cfg = SwingStateConfig(
            clubhead_speed_ms=float(filled["clubhead_speed_ms"]),
            loft_deg=float(filled["loft_deg"]),
            clubhead_mass_kg=float(filled["clubhead_mass_kg"]),
        )
        swing = manual.get_swing_state(cfg)
        result = pipeline.run(swing)
        assert isinstance(result, PipelineResult)
        assert result.swing_state.engine_name == "manual"
        assert len(result.trajectory) > 0
