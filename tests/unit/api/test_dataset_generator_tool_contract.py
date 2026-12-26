"""Headless tool contract tests for dataset_generator (Epic #17252)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("jsonschema")
pytest.importorskip("fastapi")

from jsonschema import Draft202012Validator  # noqa: E402
from pydantic import JsonValue  # noqa: E402

from src.api.routes import dataset_tool_contract as contract_mod  # noqa: E402
from src.api.routes.dataset import (  # noqa: E402
    _CONTROL_WIDGETS,
    DatasetGenerationRequest,
)
from src.shared.python.data_io.dataset_generator import (  # noqa: E402
    DatasetGenerator,
    GeneratorConfig,
    SimulationSample,
    TrainingDataset,
)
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
    properties = cast(dict[str, Any], contract.input_schema["properties"])
    assert "output_path" not in properties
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
    properties = cast(dict[str, Any], contract.input_schema["properties"])
    assert tuple(properties["export_format"]["enum"]) == _FORMATS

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
    bad_cases: tuple[dict[str, JsonValue], ...] = (
        {"export_format": "pickle"},
        {"export_format": 123},
        {"num_samples": 0},
        {"num_samples": 10001},
        {"num_samples": True},
        {"num_samples": False},
        {"num_samples": 1.5},
        {"num_samples": "10"},
        {"num_samples": float("nan")},
        {"duration": 0},
        {"duration": 0.09},
        {"duration": 60.1},
        {"duration": True},
        {"duration": False},
        {"duration": "2.0"},
        {"duration": float("nan")},
        {"duration": float("inf")},
        {"duration": float("-inf")},
        {"timestep": 0},
        {"timestep": 0.00009},
        {"timestep": 0.11},
        {"timestep": True},
        {"timestep": False},
        {"timestep": "0.002"},
        {"timestep": float("nan")},
        {"timestep": float("inf")},
        {"timestep": float("-inf")},
        {"seed": -1},
        {"seed": True},
        {"seed": False},
        {"seed": 1.5},
        {"seed": "42"},
        {"seed": float("inf")},
        {"vary_positions": 1},
        {"output_path": "/tmp/evil"},
    )
    for bad in bad_cases:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("num_samples", 1),
        ("num_samples", 10000),
        ("duration", 0.1),
        ("duration", 60.0),
        ("timestep", 0.0001),
        ("timestep", 0.1),
        ("seed", 0),
    ],
)
def test_numeric_limit_boundaries_are_accepted(field: str, value: int | float) -> None:
    contract = contract_mod.dataset_generator_contract()
    filled = validate_inputs(contract, {field: value})
    req = DatasetGenerationRequest.model_validate(filled)
    assert getattr(req, field) == value


@pytest.mark.parametrize("name", ["num_samples", "duration", "timestep"])
def test_limits_are_those_of_the_generation_page(name: str) -> None:
    contract = contract_mod.dataset_generator_contract()
    properties = cast(dict[str, Any], contract.input_schema["properties"])
    schema = properties[name]
    limits = _CONTROL_WIDGETS[name]
    assert (schema["minimum"], schema["maximum"]) == (limits["min"], limits["max"])
    assert properties["seed"]["minimum"] == 0


def test_shortest_run_with_the_longest_step_still_has_a_step() -> None:
    contract = contract_mod.dataset_generator_contract()
    schema = cast(dict[str, Any], contract.input_schema["properties"])
    duration, timestep = schema["duration"]["minimum"], schema["timestep"]["maximum"]
    config = GeneratorConfig(num_samples=1, duration=duration, timestep=timestep)
    assert int(config.duration / config.timestep) >= 1


def test_help_says_where_recorded_forces_are_not_saved(tmp_path: Path) -> None:
    """CSV files hold no matrices or forces, whatever the recording options say."""
    zeros = np.zeros((2, 1))
    sample = SimulationSample(
        sample_id=0,
        metadata={},
        times=np.array([0.0, 0.1]),
        positions=zeros,
        velocities=zeros,
        accelerations=zeros,
        torques=zeros,
        mass_matrices=np.ones((2, 1, 1)),
        bias_forces=np.ones((2, 1)),
    )
    dataset = TrainingDataset([sample], GeneratorConfig(), "m", "e", ["j"])
    generator = DatasetGenerator.__new__(DatasetGenerator)
    folder = generator.export(dataset, tmp_path / "out", format="csv")
    header = (folder / "sample_000000.csv").read_text(encoding="utf-8").split("\n")[0]
    assert header == "time,q_0,v_0,a_0,tau_0,kinetic_energy"

    fields = contract_mod.dataset_generator_contract().ui_hints.fields
    for name in ("record_mass_matrix", "record_dynamics", "record_drift_control"):
        assert "hdf5 only" in (fields[name].help or "")
