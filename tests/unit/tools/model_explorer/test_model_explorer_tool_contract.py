"""Unit tests for the headless ``model_explorer`` tool contract (#17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.model_explorer.model_library import ModelLibrary
from src.tools.model_explorer.segment_manager import SegmentManager
from src.tools.model_explorer.tool_contract import (
    MODEL_ID_OPTIONS,
    TARGET_ENGINE_OPTIONS,
    TOOL_ID,
    TOOL_TITLE,
    model_explorer_contract,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_tool_contract_imports_without_pyqt6_or_api() -> None:
    """Loading the contract in a fresh process must not import PyQt6 or src.api."""
    probe = (
        "import sys; "
        "from pathlib import Path; "
        f"root = Path({str(REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "from src.tools.model_explorer import tool_contract as tc; "
        "mod_path = Path(tc.__file__).resolve(); "
        "assert mod_path.is_relative_to(root), f'{mod_path} outside {root}'; "
        "tc.model_explorer_contract(); "
        "qt = [m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.')]; "
        "assert not qt, f'PyQt6 loaded: {qt}'; "
        "api = [m for m in sys.modules if m == 'src.api' or m.startswith('src.api.')]; "
        "assert not api, f'src.api loaded: {api}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_contract_registers_against_launcher_manifest_and_schema() -> None:
    """Contract must match v1 schema, manifest tile id, and registry rules."""
    contract = model_explorer_contract()
    assert contract.tool_id == TOOL_ID == "model_explorer"
    assert contract.title == TOOL_TITLE == "Model Explorer"
    assert contract.schema_version == 1
    validate_against_manifest(contract)

    assert any(r.viewer == "kinematics_3d" for r in contract.results)
    assert any(r.viewer == "download" for r in contract.results)

    group_ids = [g.id for g in contract.ui_hints.groups]
    assert group_ids == ["source", "export"]
    fields = ordered_fields(contract)
    assert set(fields) == set(contract.input_schema["properties"])

    registry = ToolContractRegistry([contract])
    assert registry.get("model_explorer") == contract

    jsonschema = pytest.importorskip("jsonschema")
    schema_path = REPO_ROOT / "schemas" / "tool-contract-v1.json"
    v1_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), v1_schema)


def test_contract_enum_parity_with_model_library() -> None:
    """Model id enum must stay locked to ``ModelLibrary.HUMAN_MODELS``."""
    contract = model_explorer_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    model_id_prop = props["model_id"]
    engine_prop = props["target_engine"]
    assert isinstance(model_id_prop, dict)
    assert isinstance(engine_prop, dict)
    assert tuple(ModelLibrary.HUMAN_MODELS.keys()) == MODEL_ID_OPTIONS
    assert tuple(model_id_prop["enum"]) == MODEL_ID_OPTIONS
    assert TARGET_ENGINE_OPTIONS == ("mujoco", "drake", "pinocchio")
    assert tuple(engine_prop["enum"]) == TARGET_ENGINE_OPTIONS

    assert "engine_export" in [result.kind for result in contract.results]
    mgr = SegmentManager()
    for engine in engine_prop["enum"]:
        assert mgr.export_for_engine(engine)["engine"] == engine
    for unsupported in ("opensim", "simscape"):
        with pytest.raises(ValueError, match="Engine must be one of"):
            mgr.export_for_engine(unsupported)


def test_contract_validates_defaults_and_rejects_bad_inputs() -> None:
    """Defaults must validate cleanly and invalid inputs must fail closed."""
    pytest.importorskip("jsonschema")
    contract = model_explorer_contract()
    defaults = validate_inputs(contract, {})
    # Equality, so an input the tool cannot honour is not offered again.
    assert defaults == {
        "model_id": "mujoco_humanoid",
        "model_path": "",
        "target_engine": "mujoco",
    }

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"model_id": "nonexistent_human"})
    for mid in MODEL_ID_OPTIONS:
        assert validate_inputs(contract, {"model_id": mid})["model_id"] == mid
    for eng in ("mujoco", "drake", "pinocchio"):
        assert validate_inputs(contract, {"target_engine": eng})["target_engine"] == eng

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"target_engine": "opensim"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"target_engine": "simscape"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"target_engine": "godot"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"unknown_param": 123})


def test_contract_rejects_bool_non_string_and_non_finite_inputs() -> None:
    """Bool, numbers, null and non-finite values must not pass as string inputs."""
    pytest.importorskip("jsonschema")
    contract = model_explorer_contract()
    bad_inputs = (
        {"model_id": True},
        {"model_id": 123},
        {"model_id": None},
        {"model_path": None},
        {"model_path": float("nan")},
        {"model_path": float("inf")},
        {"model_path": 42},
        {"target_engine": True},
        {"target_engine": 1},
    )
    for bad in bad_inputs:
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)
