"""Headless tool contract tests for golf_simulation_suite (Epic #17252)."""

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

from src.api.models.requests import (  # noqa: E402
    MAX_TIMESTEP,
    MIN_TIMESTEP,
    VALID_ENGINE_TYPES,
    SimulationRequest,
)
from src.api.routes import simulation_tool_contract as contract_mod  # noqa: E402
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_golf_simulation_suite_contract_schema_no_router_no_path_qt_free() -> None:
    assert not hasattr(contract_mod, "router")
    contract = contract_mod.golf_simulation_suite_contract()
    assert contract.tool_id == "golf_simulation_suite"
    assert contract.title == "Golf Simulation Suite"
    assert "model_path" not in contract.input_schema["properties"]
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; sys.modules['PyQt6'] = None; sys.modules['cv2'] = None; "
        "from src.api.routes.simulation_tool_contract import golf_simulation_suite_contract; "
        "assert golf_simulation_suite_contract().tool_id == 'golf_simulation_suite'"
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


def test_minimal_and_every_engine_type_round_trip() -> None:
    contract = contract_mod.golf_simulation_suite_contract()
    expected = sorted(VALID_ENGINE_TYPES)
    assert contract.input_schema["properties"]["engine_type"]["enum"] == expected

    filled_min = validate_inputs(contract, {"engine_type": "mujoco"})
    req_min = SimulationRequest.model_validate(filled_min)
    assert req_min.engine_type == "mujoco"
    assert req_min.duration == pytest.approx(1.0)

    for eng in expected:
        filled = validate_inputs(contract, {"engine_type": eng, "timestep": 0.002})
        req = SimulationRequest.model_validate(filled)
        assert req.engine_type == eng
        assert req.timestep == pytest.approx(0.002)


def test_invalid_inputs_raise_validation_error() -> None:
    contract = contract_mod.golf_simulation_suite_contract()
    for bad in (
        {"engine_type": "unknown_engine"},
        {"engine_type": "mujoco", "duration": 0.0},
        {"engine_type": "mujoco", "timestep": MIN_TIMESTEP / 10.0},
        {"engine_type": "mujoco", "timestep": MAX_TIMESTEP * 2.0},
        {"engine_type": "mujoco", "model_path": "/etc/passwd"},
        {"engine_type": "mujoco", "extra": 1},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)
