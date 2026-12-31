"""Tests for the versioned tool contract (Issue #17271 / Epic #17252)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.shared.python.tool_contract import (
    ToolContract,
    known_tile_ids,
    ordered_fields,
    render_tool_contract_schema,
    validate_against_manifest,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"
_TOOL_ID = "shot_pattern_analysis"

_FACE_HELP = "Standard deviation of the face angle at impact."
_JSON = "application/json"

# The keys are deliberately not in render order; "notes" has no hint.
_EXAMPLE: dict[str, Any] = {
    "schema_version": 1,
    "tool_id": _TOOL_ID,
    "title": "Shot Pattern Analysis",
    "input_schema": {
        "type": "object",
        "properties": {
            "seed": {"type": "integer"},
            "notes": {"type": "string"},
            "label": {"type": "string"},
            "face_sd": {"type": "number", "minimum": 0},
            "shape": {"enum": ["straight", "draw", "fade"]},
            "shots": {"type": "integer", "minimum": 1},
        },
        "required": ["shots", "shape"],
    },
    "ui_hints": {
        "groups": [
            {"id": "pattern", "title": "Pattern"},
            {"id": "advanced", "title": "Advanced"},
        ],
        "fields": {
            "label": {"control": "text", "order": 0},
            "seed": {"control": "number", "group": "advanced", "order": 0},
            "face_sd": {"control": "slider", "unit": "deg", "help": _FACE_HELP}
            | {"group": "pattern", "order": 5},
            "shots": {"control": "number", "group": "pattern", "order": 1},
            "shape": {"control": "select", "group": "pattern", "order": 0},
        },
    },
    "results": [
        {"kind": "dispersion", "media_type": _JSON, "title": "Dispersion"}
        | {"viewer": "dispersion_chart"},
        {"kind": "csv", "media_type": "text/csv", "title": "Shot Table"}
        | {"viewer": "download"},
    ],
}


def _with(path: tuple[str | int, ...], value: Any) -> dict[str, Any]:
    """Return the example with the value at ``path`` replaced."""
    data = copy.deepcopy(_EXAMPLE)
    target: Any = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return data


def test_example_round_trips_through_json_and_is_frozen() -> None:
    contract = ToolContract.model_validate(_EXAMPLE)
    dumped = json.loads(json.dumps(contract.model_dump(mode="json")))
    assert ToolContract.model_validate(dumped) == contract
    with pytest.raises(ValidationError, match="frozen"):
        contract.title = "Other"  # type: ignore[misc]


_FIELDS = ("ui_hints", "fields")
_GROUPS = ("ui_hints", "groups")


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ((*_FIELDS, "ghost"), {"control": "text", "order": 9}, f"{_TOOL_ID}.*ghost"),
        ((*_FIELDS, "seed", "group"), "nowhere", "seed.*nowhere"),
        ((*_FIELDS, "seed", "control"), "dial", r"seed\.control"),
        ((*_FIELDS, "seed", "order"), -1, r"seed\.order"),
        ((*_FIELDS, "shots", "order"), 0, "shots.*shape.*pattern.*order 0"),
        ((*_FIELDS, "notes"), {"control": "text", "order": 0}, "label.*notes"),
        ((*_GROUPS, 1, "id"), "pattern", "duplicate group.*pattern"),
        ((*_GROUPS, 1, "id"), " ", r"groups\.1\.id"),
        ((*_GROUPS, 1, "title"), "", r"groups\.1\.title"),
        (("results", 1, "kind"), "dispersion", f"{_TOOL_ID}.*dispersion"),
        (("results", 1, "kind"), "", r"results\.1\.kind"),
        (("results", 1, "viewer"), "hologram", r"results\.1\.viewer"),
        (("results", 1, "title"), " ", r"results\.1\.title"),
        (("tool_id",), " ", "tool_id"),
        (("title",), "", "title"),
        (("schema_version",), 2, "schema_version"),
        (("surprise",), 1, "surprise"),
        (("input_schema",), {"type": "array"}, f"{_TOOL_ID}.*object"),
        (("input_schema",), {"type": "object"}, f"{_TOOL_ID}.*properties"),
        (("input_schema", "properties"), ["shots"], f"{_TOOL_ID}.*properties"),
        (("input_schema", "required"), ["absent"], f"{_TOOL_ID}.*absent"),
        (("input_schema", "required"), "shots", f"{_TOOL_ID}.*required"),
    ],
)
def test_invalid_contract_is_rejected_by_name(
    path: tuple[str | int, ...], value: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        ToolContract.model_validate(_with(path, value))


def test_ordered_fields_is_group_then_order_with_ungrouped_and_unhinted_last() -> None:
    expected = ("shape", "shots", "face_sd", "seed", "label", "notes")
    assert ordered_fields(ToolContract.model_validate(_EXAMPLE)) == expected
    hints = dict(reversed(_EXAMPLE["ui_hints"]["fields"].items()))
    shuffled = ToolContract.model_validate(_with(_FIELDS, hints))
    assert ordered_fields(shuffled) == expected


def test_tool_id_must_be_a_launcher_manifest_tile() -> None:
    path = _REPO_ROOT / "src" / "config" / "launcher_manifest.json"
    tiles = json.loads(path.read_text(encoding="utf-8"))["tiles"]
    assert known_tile_ids() == {tile["id"] for tile in tiles}
    contract = ToolContract.model_validate(_EXAMPLE)
    validate_against_manifest(contract)
    with pytest.raises(ValueError, match=_TOOL_ID):
        validate_against_manifest(contract, {"some_other_tile"})


def test_checked_in_schema_is_the_generated_text() -> None:
    assert _SCHEMA_PATH.read_text(encoding="utf-8") == render_tool_contract_schema()


def test_schema_accepts_the_example_and_rejects_a_non_object_input() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(render_tool_contract_schema())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    assert validator.is_valid(_EXAMPLE)
    assert not validator.is_valid(_with(("input_schema", "type"), "array"))


@pytest.mark.parametrize(
    "use",
    [
        "from src.shared.python.tool_contract import known_tile_ids as ids; ids()",
        (
            "from src.shared.python.tool_contract import ToolRunner as run;"
            "run('stub', (), lambda inputs, contract: {})"
        ),
        "from src.api.routes import tool_contracts as t; assert t.list_tool_contracts()",
    ],
)
def test_package_and_route_work_with_pyqt6_blocked(use: str) -> None:
    command = [sys.executable, "-c", f"import sys; sys.modules['PyQt6'] = None; {use}"]
    result = subprocess.run(
        command, cwd=_REPO_ROOT, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr
