"""Headless versioned tool-contract tests for ball_flight_simulator (#17252)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator
from pydantic import JsonValue

from src.shared.python.physics.atmosphere import (
    MAX_VALID_ALTITUDE_M,
    MAX_VALID_TEMPERATURE_C,
    MIN_VALID_ALTITUDE_M,
    MIN_VALID_TEMPERATURE_C,
)
from src.shared.python.physics.ball_launch_conditions import (
    EnvironmentalConditions,
    LaunchConditions,
)
from src.shared.python.physics.ball_simulator import BallFlightSimulator
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    validate_inputs,
)
from src.tools.ball_flight_gui.tool_contract import (
    SCHEMA_VERSION,
    ball_flight_simulator_contract,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _num(values: Mapping[str, JsonValue], key: str) -> float:
    raw = values[key]
    assert isinstance(raw, (int, float)) and not isinstance(raw, bool), key
    return float(raw)


def _combine_spin_headless(
    backspin_rpm: float, sidespin_rpm: float
) -> tuple[float, np.ndarray]:
    total = math.hypot(backspin_rpm, sidespin_rpm)
    if total < 1e-12:
        return 0.0, np.array([0.0, -1.0, 0.0])
    return total, np.array([0.0, -backspin_rpm, -sidespin_rpm]) / total


def _wind_vector_headless(speed_ms: float, direction_deg: float) -> np.ndarray:
    theta = math.radians(direction_deg)
    return np.array([speed_ms * math.cos(theta), speed_ms * math.sin(theta), 0.0])


def test_ball_flight_simulator_contract_schema_and_headless_import() -> None:
    contract = ball_flight_simulator_contract()
    assert contract.tool_id == "ball_flight_simulator"
    assert contract.schema_version == SCHEMA_VERSION == 1
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; "
        "sys.modules['PyQt6'] = None; "
        "sys.modules['cv2'] = None; "
        "sys.modules['fastapi'] = None; "
        "sys.modules['matplotlib'] = None; "
        "from src.tools.ball_flight_gui.tool_contract import "
        "ball_flight_simulator_contract; "
        "c = ball_flight_simulator_contract(); "
        "assert c.tool_id == 'ball_flight_simulator'"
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


def test_bounds_align_with_launch_and_environment_models() -> None:
    contract = ball_flight_simulator_contract()

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"ball_speed_ms": -0.1})
    with pytest.raises(ValueError):
        LaunchConditions.from_user_units(velocity=-0.1, launch_angle_deg=11.0)

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"backspin_rpm": -1.0})
    with pytest.raises(ValueError):
        LaunchConditions.from_user_units(
            velocity=70.0, launch_angle_deg=11.0, spin_rate_rpm=-1.0
        )

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"wind_speed_ms": -0.5})

    for bad_alt in (MIN_VALID_ALTITUDE_M - 0.1, MAX_VALID_ALTITUDE_M + 0.1):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"altitude_m": bad_alt})
        with pytest.raises(ValueError):
            EnvironmentalConditions.from_altitude(altitude_m=bad_alt)

    for bad_temp in (MIN_VALID_TEMPERATURE_C - 0.1, MAX_VALID_TEMPERATURE_C + 0.1):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"temperature_c": bad_temp})
        with pytest.raises(ValueError):
            EnvironmentalConditions.from_altitude(temperature_c=bad_temp)

    simulator = BallFlightSimulator(env=EnvironmentalConditions())
    for name, limit in (("launch_angle_deg", 90.0), ("azimuth_deg", 180.0)):
        for bad_angle in (-limit - 0.1, limit + 0.1):
            with pytest.raises(InvalidToolInputsError):
                validate_inputs(contract, {name: bad_angle})
            launch = LaunchConditions.from_user_units(
                velocity=70.0,
                launch_angle_deg=(bad_angle if name == "launch_angle_deg" else 11.0),
                azimuth_deg=bad_angle if name == "azimuth_deg" else 0.0,
            )
            with pytest.raises(ValueError, match="launch."):
                simulator.simulate_trajectory(launch)


def test_defaults_and_edge_payloads_round_trip_through_simulator() -> None:
    contract = ball_flight_simulator_contract()

    payloads = [
        {},
        {"backspin_rpm": 0.0, "sidespin_rpm": 0.0},
        {"backspin_rpm": 2800.0, "sidespin_rpm": -600.0},
        {"wind_speed_ms": 8.0, "wind_direction_deg": 90.0},
        {"altitude_m": MIN_VALID_ALTITUDE_M, "temperature_c": MIN_VALID_TEMPERATURE_C},
        {"altitude_m": MAX_VALID_ALTITUDE_M, "temperature_c": MAX_VALID_TEMPERATURE_C},
        {"launch_angle_deg": -5.0, "azimuth_deg": 12.0},
        {"launch_angle_deg": 90.0, "azimuth_deg": -180.0},
    ]
    for payload in payloads:
        filled = validate_inputs(contract, payload)
        spin_rpm, spin_axis = _combine_spin_headless(
            _num(filled, "backspin_rpm"),
            _num(filled, "sidespin_rpm"),
        )
        wind = _wind_vector_headless(
            _num(filled, "wind_speed_ms"),
            _num(filled, "wind_direction_deg"),
        )
        launch = LaunchConditions.from_user_units(
            velocity=_num(filled, "ball_speed_ms"),
            launch_angle_deg=_num(filled, "launch_angle_deg"),
            azimuth_deg=_num(filled, "azimuth_deg"),
            spin_rate_rpm=spin_rpm,
            spin_axis=spin_axis,
        )
        env = EnvironmentalConditions.from_altitude(
            altitude_m=_num(filled, "altitude_m"),
            temperature_c=_num(filled, "temperature_c"),
            wind_velocity=wind,
        )
        trajectory = BallFlightSimulator(env=env).simulate_trajectory(
            launch, max_time=10.0, dt=0.01
        )
        assert len(trajectory) > 0
