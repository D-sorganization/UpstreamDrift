"""Headless versioned tool-contract tests for training_controller (#17252)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    validate_inputs,
)
from src.shared.python.training.config import TrainingConfig, TrainingFramework
from src.shared.python.training.errors import TrainingConfigError
from src.shared.python.training.resources import MIN_MEMORY_MB, ResourceRequest
from src.tools.training_controller.tool_contract import (
    SCHEMA_VERSION,
    training_controller_contract,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_training_controller_contract_schema_and_headless_import() -> None:
    contract = training_controller_contract()
    assert contract.tool_id == "training_controller"
    assert contract.schema_version == SCHEMA_VERSION == 1
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; "
        "sys.modules['PyQt6'] = None; "
        "sys.modules['cv2'] = None; "
        "sys.modules['fastapi'] = None; "
        "sys.modules['matplotlib'] = None; "
        "from src.tools.training_controller.tool_contract import "
        "training_controller_contract; "
        "c = training_controller_contract(); "
        "assert c.tool_id == 'training_controller'"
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


def test_select_enums_match_training_framework() -> None:
    contract = training_controller_contract()
    props = contract.input_schema["properties"]
    for name, hint in contract.ui_hints.fields.items():
        if hint.control == "select":
            enum_vals = props[name].get("enum")
            assert isinstance(enum_vals, list) and len(enum_vals) > 0, name
    assert props["framework"]["enum"] == [f.value for f in TrainingFramework]


def test_bounds_align_with_training_config_and_resource_request(tmp_path: Path) -> None:
    contract = training_controller_contract()

    resource_bad_cases: list[dict[str, Any]] = [
        {"cpu_cores": 0},
        {"gpu_count": -1},
        {"memory_mb": MIN_MEMORY_MB - 1},
        {"gpu_memory_mb": 0},
    ]
    for case in resource_bad_cases:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, case)
        with pytest.raises(TrainingConfigError):
            ResourceRequest(**case)

    config_bad_cases: list[dict[str, Any]] = [
        {"max_epochs": 0},
        {"max_steps": 0},
        {"seed": -1},
        {"entry_point": "   "},
    ]
    for case in config_bad_cases:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, case)
        kwargs: dict[str, Any] = {
            "framework": TrainingFramework.PYTORCH,
            "entry_point": "pkg.mod:fn",
            "output_dir": tmp_path,
        }
        kwargs.update(case)
        with pytest.raises(TrainingConfigError):
            TrainingConfig(**kwargs)

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"framework": "jax"})


def test_defaults_and_frameworks_round_trip_into_training_config(
    tmp_path: Path,
) -> None:
    contract = training_controller_contract()

    filled_default = validate_inputs(contract, {})
    default_req = ResourceRequest(
        cpu_cores=int(filled_default["cpu_cores"]),
        gpu_count=int(filled_default["gpu_count"]),
        memory_mb=int(filled_default["memory_mb"]),
        gpu_memory_mb=(
            int(filled_default["gpu_memory_mb"])
            if filled_default["gpu_memory_mb"] is not None
            else None
        ),
    )
    default_cfg = TrainingConfig(
        framework=TrainingFramework(str(filled_default["framework"])),
        entry_point=str(filled_default["entry_point"]),
        output_dir=tmp_path,
        dataset_id=(
            str(filled_default["dataset_id"])
            if filled_default["dataset_id"] is not None
            else None
        ),
        resources=default_req,
        max_epochs=(
            int(filled_default["max_epochs"])
            if filled_default["max_epochs"] is not None
            else None
        ),
        max_steps=(
            int(filled_default["max_steps"])
            if filled_default["max_steps"] is not None
            else None
        ),
        seed=(
            int(filled_default["seed"]) if filled_default["seed"] is not None else None
        ),
    )
    assert default_cfg.framework == TrainingFramework.PYTORCH

    for fw in TrainingFramework:
        filled = validate_inputs(
            contract,
            {
                "framework": fw.value,
                "dataset_id": "ds-1",
                "max_epochs": 5,
                "max_steps": 100,
                "seed": 42,
                "gpu_count": 1,
                "gpu_memory_mb": 4096,
            },
        )
        req = ResourceRequest(
            cpu_cores=int(filled["cpu_cores"]),
            gpu_count=int(filled["gpu_count"]),
            memory_mb=int(filled["memory_mb"]),
            gpu_memory_mb=int(filled["gpu_memory_mb"]),
        )
        cfg = TrainingConfig(
            framework=TrainingFramework(str(filled["framework"])),
            entry_point=str(filled["entry_point"]),
            output_dir=tmp_path,
            dataset_id=str(filled["dataset_id"]),
            resources=req,
            max_epochs=int(filled["max_epochs"]),
            max_steps=int(filled["max_steps"]),
            seed=int(filled["seed"]),
        )
        assert cfg.framework == fw
        assert cfg.resources.requires_gpu is True
