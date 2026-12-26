"""Unit tests for the headless Motion-Match Preview tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.motion_matching.load_club_target import (
    ALLOWED_SHEETS,
    load_club_target,
)
from src.shared.python.motion_matching.target import AlignOptions
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.starting_pose_matcher import core, session_schema
from src.tools.starting_pose_matcher.tool_contract import (
    TOOL_ID,
    motion_target_preview_contract,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"
CONTRACT = motion_target_preview_contract()
CLUB = {"club_file": "swing.xlsx", "club_sheet": "TW_ProV1"}
BODY = {"body_file": "body.c3d"}


def _refused(inputs: dict) -> list[str]:
    with pytest.raises(InvalidToolInputsError) as refused:
        validate_inputs(CONTRACT, inputs)
    return [error.field for error in refused.value.errors]


def test_contract_imports_without_pyqt6() -> None:
    """Building the contract in a fresh interpreter never imports PyQt6."""
    probe = (
        "import sys; sys.path.insert(0, '.'); "
        "import src.tools.starting_pose_matcher.tool_contract as mod; "
        "mod.motion_target_preview_contract(); "
        "assert not [m for m in sys.modules if m.split('.')[0] == 'PyQt6']"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_contract_is_registered_under_a_live_tile() -> None:
    """The id is the tile itself, not its deprecated, hidden alias."""
    validate_against_manifest(CONTRACT)
    assert ToolContractRegistry([CONTRACT]).get(TOOL_ID) == CONTRACT
    migration = _REPO_ROOT / "src" / "config" / "capability_migration.json"

    def entries(node: object) -> list[dict]:
        if isinstance(node, list):
            return [found for item in node for found in entries(item)]
        if not isinstance(node, dict):
            return []
        own = [node] if node.get("id") == TOOL_ID and "lifecycle" in node else []
        return own + [found for item in node.values() for found in entries(item)]

    (tile,) = entries(json.loads(migration.read_text(encoding="utf-8")))
    assert tile["lifecycle"] != "deprecated_alias"

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(CONTRACT.model_dump(mode="json"))


@pytest.mark.parametrize("inputs", [CLUB, BODY, CLUB | BODY | {"include_ball": True}])
def test_accepted_inputs_build_the_tools_own_settings(inputs: dict) -> None:
    """Defaults fill in, and the tool's own classes take the result."""
    resolved = validate_inputs(CONTRACT, inputs)
    assert AlignOptions(
        sample_rate_hz=resolved["sample_rate_hz"],
        simulation_time_s=resolved["simulation_time_s"],
        time_alignment=resolved["time_alignment"],
    ) == AlignOptions(1000.0, 0.3, "impact")
    playback = session_schema.PlaybackState(
        speed=resolved["playback_speed"],
        loop=resolved["loop"],
        trail_frames=resolved["trail_frames"],
    )
    assert playback == session_schema.PlaybackState()
    assert resolved["phase"] == core.DEFAULT_PHASE
    assert set(resolved) <= set(ordered_fields(CONTRACT))


def test_the_excel_rule_is_the_loaders_rule(tmp_path: Path) -> None:
    """A workbook without a sheet is refused by the loader and the contract."""
    for suffix in ("xlsx", "XLSM"):
        with pytest.raises(ValueError, match="sheet"):
            load_club_target(tmp_path / f"swing.{suffix}")
        assert _refused({"club_file": f"swing.{suffix}"}) == ["club_sheet"]


def test_choices_come_from_the_tool() -> None:
    """Every choice list and speed is the tool's own."""
    props = CONTRACT.input_schema["properties"]
    assert props["phase"]["enum"] == list(core.PHASE_KEYS)
    assert props["event_preset"]["enum"] == sorted(core.EVENT_LABEL_PRESETS)
    assert props["club_sheet"]["enum"] == sorted(ALLOWED_SHEETS)
    assert props["playback_speed"]["enum"] == list(session_schema.ALLOWED_SPEEDS)
    styles = list(session_schema.BODY_SKELETON_STYLES)
    assert props["body_skeleton_style"]["enum"] == styles


@pytest.mark.parametrize(
    ("inputs", "fields"),
    [
        ({}, ["club_file"]),
        (BODY | {"include_ball": True}, ["club_file"]),
        (BODY | {"phase": "manual"}, ["manual_start", "manual_end"]),
        (BODY | {"phase": "chip_phase"}, ["phase"]),
        (BODY | {"body_file": " "}, ["body_file"]),
        (BODY | {"body_file": None}, ["body_file"]),
        (BODY | {"time_alignment": "top"}, ["time_alignment"]),
        (BODY | {"sample_rate_hz": 10}, ["sample_rate_hz"]),
        (BODY | {"playback_speed": 3.0}, ["playback_speed"]),
        (BODY | {"trail_frames": 601}, ["trail_frames"]),
        (BODY | {"surprise_field": "nope"}, ["surprise_field"]),
    ],
)
def test_bad_inputs_are_refused_by_name(inputs: dict, fields: list[str]) -> None:
    """Each bad or missing input fails closed on its own field."""
    assert _refused(inputs) == fields
