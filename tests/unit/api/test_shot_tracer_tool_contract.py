"""Headless tool contract tests for shot_tracer (Epic #17252)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("jsonschema")
pytest.importorskip("fastapi")

from jsonschema import Draft202012Validator  # noqa: E402

import src.api.routes.ball_flight_tool_contract as mod  # noqa: E402
from src.api.routes.ball_flight import BallFlightSimulationRequest  # noqa: E402
from src.api.routes.ball_flight_tool_contract import (  # noqa: E402
    SCHEMA_VERSION,
    shot_tracer_contract,
)
from src.shared.python.physics.flight_models import (  # noqa: E402
    FlightModelRegistry,
    FlightModelType,
)
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _assert_finite_trajectory(traj: list[object]) -> None:
    assert len(traj) > 0
    for pt in traj:
        pos = getattr(pt, "position", None)
        assert pos is not None
        assert all(math.isfinite(float(c)) for c in pos)


def test_shot_tracer_contract_schema_no_router_and_qt_free() -> None:
    assert not hasattr(mod, "router")
    contract = shot_tracer_contract()
    assert contract.tool_id == "shot_tracer"
    assert contract.schema_version == SCHEMA_VERSION == 1

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.ball_flight_tool_contract import shot_tracer_contract; "
        "assert shot_tracer_contract().tool_id == 'shot_tracer'"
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


def test_every_select_hint_has_schema_options() -> None:
    contract = shot_tracer_contract()
    props = contract.input_schema["properties"]
    for name, hint in contract.ui_hints.fields.items():
        if hint.control == "select":
            enum_values = props[name].get("enum")
            assert isinstance(enum_values, list) and len(enum_values) > 0, name


def test_every_input_has_a_hint_and_one_field_chooses_the_model() -> None:
    contract = shot_tracer_contract()
    assert set(contract.input_schema["properties"]) == set(contract.ui_hints.fields)
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"models": ["nathan"]})


def test_result_viewer_can_open_the_flight_response() -> None:
    """The dispersion chart reads landing points, not a trajectory."""
    assert [hint.viewer for hint in shot_tracer_contract().results] == ["download"]


def test_ui_hint_help_matches_request_model_descriptions() -> None:
    contract = shot_tracer_contract()
    props = contract.input_schema["properties"]
    for name, hint in contract.ui_hints.fields.items():
        assert hint.help == props[name]["description"], name


def test_defaults_and_every_flight_model_round_trip_and_simulate() -> None:
    contract = shot_tracer_contract()
    filled_default = validate_inputs(contract, {})
    req_default = BallFlightSimulationRequest.model_validate(filled_default)
    result_default = FlightModelRegistry.get_model(req_default.model_name).simulate(
        req_default.to_launch_conditions(),
        max_time=0.5,
        dt=0.05,
    )
    _assert_finite_trajectory(list(result_default.trajectory))

    for model in FlightModelType:
        filled = validate_inputs(
            contract,
            {"model_name": model.value, "max_time_s": 0.5, "time_step_s": 0.05},
        )
        req = BallFlightSimulationRequest.model_validate(filled)
        result = FlightModelRegistry.get_model(req.model_name).simulate(
            req.to_launch_conditions(),
            max_time=0.5,
            dt=0.05,
        )
        _assert_finite_trajectory(list(result.trajectory))


def test_invalid_inputs_rejected() -> None:
    contract = shot_tracer_contract()
    bad_payloads = [
        {"model_name": "not_a_real_model"},
        {"unknown_field": 1},
        {"ball_speed_mps": 0.0},
        {"ball_speed_mps": 150.0},
        {"launch_angle_deg": 95.0},
        {"time_step_s": 0.5},
    ]
    for payload in bad_payloads:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, payload)
