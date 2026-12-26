"""Unit tests for the headless ``pose_studio`` tool contract (#17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.shared.python.motion_matching.diagnostics.reference_pose import (
    REFERENCE_GOLFER_FIELDS,
)
from src.shared.python.pose_interchange.canonical import canonical_zero_pose
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.pose_studio.core import JOINT_REGION_LAYOUT, SUPPORTED_ENGINES
from src.tools.pose_studio.pose_files import ENGINE_FORMATS, load_pose, save_pose
from src.tools.pose_studio.tool_contract import (
    EXPORT_ENGINES,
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
    regions = [region.lower() for region in JOINT_REGION_LAYOUT]
    assert group_ids == ["source", *regions, "export"]
    fields = ordered_fields(contract)
    assert set(fields) == set(contract.input_schema["properties"])

    registry = ToolContractRegistry([contract])
    assert registry.get("pose_studio") == contract

    jsonschema = pytest.importorskip("jsonschema")
    schema_path = REPO_ROOT / "schemas" / "tool-contract-v1.json"
    v1_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), v1_schema)


def test_contract_edits_every_canonical_joint_in_its_region() -> None:
    """The desktop accordion's joints are the page's, in degrees and by region."""
    contract = pose_studio_contract()
    hints = contract.ui_hints.fields
    grouped = {
        region: tuple(name for name in names if hints[name].group == region.lower())
        for region, names in JOINT_REGION_LAYOUT.items()
    }
    assert grouped == dict(JOINT_REGION_LAYOUT)
    assert {hints[name].unit for name in REFERENCE_GOLFER_FIELDS} == {"deg"}
    assert set(contract.input_schema["properties"]) == {
        "engine",
        "pose_path",
        "export_engine",
        *REFERENCE_GOLFER_FIELDS,
    }


def test_contract_exports_only_what_a_json_result_can_carry(tmp_path: Path) -> None:
    """Every export engine's file is text that loads again; Pinocchio's is not."""
    props = pose_studio_contract().input_schema["properties"]
    assert tuple(props["engine"]["enum"]) == SUPPORTED_ENGINES
    assert tuple(props["export_engine"]["enum"]) == EXPORT_ENGINES
    assert set(ENGINE_FORMATS) - set(EXPORT_ENGINES) == {"pinocchio"}
    for engine in EXPORT_ENGINES:
        text = save_pose(canonical_zero_pose(), engine, tmp_path / engine).read_text(
            encoding="utf-8"
        )
        # The page saves a text result as .txt, whatever the engine's own suffix.
        copy = tmp_path / f"{engine}.txt"
        copy.write_text(json.loads(json.dumps(text)), encoding="utf-8")
        load_pose(engine, copy)


def test_contract_validates_defaults_and_rejects_bad_inputs() -> None:
    """Defaults must validate cleanly and invalid inputs must fail closed."""
    pytest.importorskip("jsonschema")
    contract = pose_studio_contract()
    defaults = validate_inputs(contract, {})
    assert defaults == {
        "engine": "mujoco",
        "pose_path": "",
        **dict.fromkeys(REFERENCE_GOLFER_FIELDS),
        "export_engine": "mujoco",
    }
    # Zero is an angle, not an empty field.
    assert validate_inputs(contract, {"LEStartPosition": 0})["LEStartPosition"] == 0

    for bad in (
        {"mirror_left_right": True},
        {"engine": "unity"},
        {"export_engine": "pinocchio"},
        {"LEStartPosition": "bent"},
        {"output_stem": "pose"},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad)
