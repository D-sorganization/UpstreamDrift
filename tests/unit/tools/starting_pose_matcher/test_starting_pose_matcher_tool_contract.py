"""Unit tests for the headless Starting-Pose Matcher tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.starting_pose_matcher import core, session_schema

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Starting-Pose Matcher tool contract module."""
    from src.tools.starting_pose_matcher import tool_contract

    return tool_contract


def test_starting_pose_matcher_contract_imports_without_pyqt6() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.starting_pose_matcher.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.starting_pose_matcher_contract(); "
        "assert contract.tool_id == 'starting_pose_matcher'; "
        "qt_mods = sorted(m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.')); "
        "assert not qt_mods, qt_mods"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_starting_pose_matcher_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.starting_pose_matcher_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "starting_pose_matcher"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("starting_pose_matcher") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "pose_preview_3d",
        "alignment_summary",
        "session_json",
    )


def test_starting_pose_matcher_contract_defaults_and_fail_closed_validation() -> None:
    """Defaults validate cleanly and invalid options or unknown fields fail closed."""
    mod = _load_contract_module()
    contract = mod.starting_pose_matcher_contract()

    resolved = validate_inputs(contract, {})
    assert resolved["phase"] == core.DEFAULT_PHASE
    assert resolved["event_preset"] == core.DEFAULT_EVENT_PRESET
    assert resolved["body_skeleton_style"] == session_schema.DEFAULT_BODY_SKELETON_STYLE
    assert resolved["playback_speed"] == 1.0
    assert resolved["trail_frames"] == session_schema.DEFAULT_TRAIL_FRAMES
    assert resolved["loop"] is True
    assert resolved["use_body_target"] is True
    assert resolved["use_club_target"] is True
    assert set(resolved) == set(ordered_fields(contract))

    for bad_input, match in (
        ({"phase": "chip_phase"}, "phase"),
        ({"event_preset": "custom_unknown"}, "event_preset"),
        ({"body_skeleton_style": "wireframe"}, "body_skeleton_style"),
        ({"playback_speed": 0.0}, "playback_speed"),
        ({"trail_frames": -1}, "trail_frames"),
        ({"surprise_field": "nope"}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)


def test_starting_pose_matcher_contract_enum_parity() -> None:
    """Schema enums stay in lockstep with core and session_schema constants."""
    mod = _load_contract_module()
    contract = mod.starting_pose_matcher_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["phase"]["enum"] == list(core.PHASE_KEYS)
    assert props["event_preset"]["enum"] == sorted(core.EVENT_LABEL_PRESETS)
    assert props["body_skeleton_style"]["enum"] == list(
        session_schema.BODY_SKELETON_STYLES
    )
    for field_name in ("phase", "event_preset", "body_skeleton_style"):
        for value in props[field_name]["enum"]:
            assert validate_inputs(contract, {field_name: value})[field_name] == value
