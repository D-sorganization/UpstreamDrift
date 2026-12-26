"""Unit tests for the headless ``pose_studio`` tool contract (#17252)."""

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
from src.tools.pose_studio.core import JOINT_REGION_LAYOUT, SUPPORTED_ENGINES
from src.tools.pose_studio.pose_files import ENGINE_FORMATS
from src.tools.pose_studio.tool_contract import (
    JOINT_REGION_OPTIONS,
    TOOL_ID,
    TOOL_TITLE,
    pose_studio_contract,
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
        "from src.tools.pose_studio import tool_contract as tc; "
        "mod_path = Path(tc.__file__).resolve(); "
        "assert mod_path.is_relative_to(root), f'{mod_path} outside {root}'; "
        "tc.pose_studio_contract(); "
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
    contract = pose_studio_contract()
    assert contract.tool_id == TOOL_ID == "pose_studio"
    assert contract.title == TOOL_TITLE == "Pose Studio"
    assert contract.schema_version == 1
    validate_against_manifest(contract)

    assert any(r.viewer == "kinematics_3d" for r in contract.results)
    assert any(r.viewer == "download" for r in contract.results)

    group_ids = [g.id for g in contract.ui_hints.groups]
    assert group_ids == ["source", "editor", "export"]
    fields = ordered_fields(contract)
    assert set(fields) == set(contract.input_schema["properties"])

    registry = ToolContractRegistry([contract])
    assert registry.get("pose_studio") == contract

    jsonschema = pytest.importorskip("jsonschema")
    schema_path = REPO_ROOT / "schemas" / "tool-contract-v1.json"
    v1_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), v1_schema)


def test_contract_enum_parity_with_pose_studio_core() -> None:
    """Engine and joint-region enums must match ``pose_studio.core`` and ``pose_files``."""
    contract = pose_studio_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    engine_prop = props["engine"]
    export_prop = props["export_engine"]
    region_prop = props["active_region"]
    assert isinstance(engine_prop, dict)
    assert isinstance(export_prop, dict)
    assert isinstance(region_prop, dict)
    assert tuple(engine_prop["enum"]) == SUPPORTED_ENGINES
    assert tuple(export_prop["enum"]) == SUPPORTED_ENGINES
    assert set(ENGINE_FORMATS) == set(SUPPORTED_ENGINES)
    assert ("all", *JOINT_REGION_LAYOUT.keys()) == JOINT_REGION_OPTIONS
    assert tuple(region_prop["enum"]) == JOINT_REGION_OPTIONS


def test_contract_validates_defaults_and_rejects_bad_inputs() -> None:
    """Defaults must validate cleanly and invalid inputs must fail closed."""
    pytest.importorskip("jsonschema")
    contract = pose_studio_contract()
    defaults = validate_inputs(contract, {})
    assert defaults["engine"] == "mujoco"
    assert defaults["pose_path"] == ""
    assert defaults["active_region"] == "all"
    assert "mirror_left_right" not in contract.input_schema["properties"]
    assert defaults["angle_units"] == "deg"
    assert defaults["export_engine"] == "mujoco"
    assert defaults["output_stem"] == "pose"

    for eng in SUPPORTED_ENGINES:
        assert validate_inputs(contract, {"engine": eng})["engine"] == eng
        assert validate_inputs(contract, {"export_engine": eng})["export_engine"] == eng
    for region in JOINT_REGION_OPTIONS:
        assert (
            validate_inputs(contract, {"active_region": region})["active_region"]
            == region
        )
    for unit in ("deg", "rad"):
        assert validate_inputs(contract, {"angle_units": unit})["angle_units"] == unit

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"mirror_left_right": True})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"engine": "unity"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"export_engine": "blender"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"active_region": "ankles"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"angle_units": "gon"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"unknown_param": 42})
