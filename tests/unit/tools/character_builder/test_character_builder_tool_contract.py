"""Unit tests for the headless ``character_builder`` tool contract (#17252)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.shared.python.humanoid_character_builder.presets.loader import (
    list_character_presets,
)
from src.shared.python.humanoid_character_builder.spec_params import (
    PARAMETER_RANGES,
    SpecCharacterParameters,
)
from src.shared.python.motion_matching.club_models import CLUBS
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.character_builder.tool_contract import (
    TOOL_ID,
    TOOL_TITLE,
    CharacterBuilderToolInputs,
    character_builder_contract,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_tool_contract_imports_without_pyqt6_cv2_or_api() -> None:
    """Loading the contract in a fresh process must not import PyQt6, cv2, or src.api."""
    probe = "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            "class _Blocker:",
            "    def find_spec(self, fullname, path, target=None):",
            "        if fullname in ('PyQt6', 'cv2') or fullname.startswith(('PyQt6.', 'cv2.')):",
            "            raise ModuleNotFoundError(f'blocked {fullname}')",
            "        return None",
            "sys.meta_path.insert(0, _Blocker())",
            f"root = Path({str(REPO_ROOT)!r}).resolve()",
            "sys.path.insert(0, str(root))",
            "from src.tools.character_builder import tool_contract as tc",
            "mod_path = Path(tc.__file__).resolve()",
            "assert mod_path.is_relative_to(root), f'{mod_path} outside {root}'",
            "tc.character_builder_contract()",
            "bad = sorted(m for m in sys.modules if m in ('PyQt6', 'cv2', 'src.api') or m.startswith(('PyQt6.', 'cv2.', 'src.api.')))",
            "assert not bad, f'Forbidden modules loaded: {bad}'",
        ]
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
    """Contract must match v1 schema, manifest tile id, group order, and viewers."""
    contract = character_builder_contract()
    assert contract.tool_id == TOOL_ID == "character_builder"
    assert contract.title == TOOL_TITLE == "Character Builder"
    assert contract.schema_version == 1
    validate_against_manifest(contract)

    assert [g.id for g in contract.ui_hints.groups] == [
        "preset",
        "anthropometry",
        "club",
    ]
    fields = ordered_fields(contract)
    assert len(fields) == len(set(fields))
    assert set(fields) == set(contract.input_schema["properties"])
    assert tuple((r.kind, r.viewer) for r in contract.results) == (
        ("character_preview", "kinematics_3d"),
        ("character_spec", "download"),
    )

    registry = ToolContractRegistry([contract])
    assert registry.get("character_builder") == contract

    jsonschema = pytest.importorskip("jsonschema")
    schema_path = REPO_ROOT / "schemas" / "tool-contract-v1.json"
    v1_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), v1_schema)


def test_contract_parity_with_spec_params_and_clubs() -> None:
    """Numeric bounds, defaults, club enum, and preset enum stay locked to source."""
    contract = character_builder_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    defaults = SpecCharacterParameters()

    for name, (low, high) in PARAMETER_RANGES.items():
        prop = props[name]
        assert isinstance(prop, dict)
        assert prop["minimum"] == low, name
        assert prop["maximum"] == high, name
        assert prop["default"] == getattr(defaults, name), name

    club_prop = props["club"]
    preset_prop = props["preset_id"]
    assert isinstance(club_prop, dict)
    assert isinstance(preset_prop, dict)
    assert club_prop["enum"] == sorted(CLUBS)
    assert club_prop["default"] == defaults.club
    str_branches = [b for b in preset_prop["anyOf"] if b.get("type") == "string"]
    assert len(str_branches) == 1
    assert str_branches[0]["enum"] == list_character_presets()


def test_contract_validates_defaults_and_rejects_bad_inputs() -> None:
    """Direct model and JSON Schema validation both fail closed."""
    pytest.importorskip("jsonschema")
    contract = character_builder_contract()
    resolved = validate_inputs(contract, {})
    assert resolved["preset_id"] is None
    assert resolved["stature_m"] == 1.75
    assert resolved["mass_kg"] == 75.0
    assert resolved["club"] == "driver"
    assert resolved["grip_roll_deg"] == 0.0

    with pytest.raises(ValidationError, match="extra_forbidden"):
        CharacterBuilderToolInputs(unexpected=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="finite_number"):
        CharacterBuilderToolInputs(stature_m=math.nan)
    with pytest.raises(ValidationError, match="finite_number"):
        CharacterBuilderToolInputs(mass_kg=math.inf)

    for bad_input in (
        {"stature_m": 0.5},
        {"mass_kg": 250.0},
        {"trunk_scale": 2.0},
        {"grip_roll_deg": 200.0},
        {"club": "putter"},
        {"preset_id": "nonexistent_preset"},
        {"unknown_param": True},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad_input)
