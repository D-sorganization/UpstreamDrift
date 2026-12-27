"""Headless tool contract tests for terrain_engine (Epic #17252)."""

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

from src.api.routes.terrain import CreateEnvironmentRequest  # noqa: E402
from src.shared.python.physics.terrain import Terrain  # noqa: E402
from src.shared.python.physics.terrain_presets import (  # noqa: E402
    build_environment_preset,
    get_environment_preset_names,
)
from src.shared.python.tool_contract import (  # noqa: E402
    InvalidToolInputsError,
    validate_inputs,
)
from src.tools.terrain_engine.tool_contract import (  # noqa: E402
    SCHEMA_VERSION,
    terrain_engine_contract,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_terrain_engine_contract_matches_schema_and_blocks_qt_cv2() -> None:
    contract = terrain_engine_contract()
    assert contract.tool_id == "terrain_engine"
    assert contract.schema_version == SCHEMA_VERSION == 1
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; "
        "sys.modules['PyQt6'] = None; "
        "sys.modules['cv2'] = None; "
        "sys.modules['fastapi'] = None; "
        "sys.modules['matplotlib'] = None; "
        "from src.tools.terrain_engine.tool_contract import terrain_engine_contract; "
        "assert terrain_engine_contract().tool_id == 'terrain_engine'"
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


def test_select_hints_have_schema_options() -> None:
    contract = terrain_engine_contract()
    props = contract.input_schema["properties"]
    for name, hint in contract.ui_hints.fields.items():
        if hint.control == "select":
            enum_values = props[name].get("enum")
            assert isinstance(enum_values, list) and len(enum_values) > 0, name


def test_bounds_align_with_request_model_and_preset_builder() -> None:
    contract = terrain_engine_contract()
    for bad in (0.0, -5.0):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"width": bad})
        with pytest.raises(ValueError):
            build_environment_preset("fairway", width=bad)
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"length": bad})
        with pytest.raises(ValueError):
            build_environment_preset("fairway", length=bad)

    edge_payloads = [
        {"width": 0.5, "length": 0.5},
        {"slope_angle_deg": -60.0},
        {"slope_angle_deg": 60.0},
        {"slope_direction_deg": -10.0},
        {"slope_direction_deg": 360.0},
        {"slope_direction_deg": 450.0},
    ]
    for payload in edge_payloads:
        filled = validate_inputs(contract, payload)
        req = CreateEnvironmentRequest.model_validate(filled)
        terrain = build_environment_preset(
            preset=req.preset,
            width=req.width,
            length=req.length,
            slope=req.slope_angle_deg,
            direction=req.slope_direction_deg,
        )
        assert isinstance(terrain, Terrain)


def test_defaults_and_every_preset_round_trip_into_request_and_builder() -> None:
    contract = terrain_engine_contract()
    presets = list(get_environment_preset_names())
    assert contract.input_schema["properties"]["preset"]["enum"] == presets

    filled_default = validate_inputs(contract, {})
    req_default = CreateEnvironmentRequest.model_validate(filled_default)
    terrain_default = build_environment_preset(
        preset=req_default.preset,
        width=req_default.width,
        length=req_default.length,
        slope=req_default.slope_angle_deg,
        direction=req_default.slope_direction_deg,
    )
    assert isinstance(terrain_default, Terrain)

    for preset in presets:
        filled = validate_inputs(
            contract,
            {
                "preset": preset,
                "width": 25.0,
                "length": 40.0,
                "slope_angle_deg": 2.5,
                "slope_direction_deg": 90.0,
            },
        )
        req = CreateEnvironmentRequest.model_validate(filled)
        terrain = build_environment_preset(
            preset=req.preset,
            width=req.width,
            length=req.length,
            slope=req.slope_angle_deg,
            direction=req.slope_direction_deg,
        )
        assert isinstance(terrain, Terrain)


def test_invalid_preset_and_unknown_field_fail_validation() -> None:
    contract = terrain_engine_contract()
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"preset": "volcano"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"unexpected": 1})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"width": -5.0})


@pytest.mark.parametrize(
    "unusable",
    [
        {"width": 2000.0},
        {"length": 2000.0},
        {"slope_angle_deg": 90.0},
        {"slope_angle_deg": -100.0},
    ],
)
def test_inputs_that_exhaust_memory_or_fold_over_are_refused(
    unusable: dict[str, float],
) -> None:
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(terrain_engine_contract(), unusable)


def _middle_slope(preset: str, slope: float) -> float:
    elevation = build_environment_preset(preset, slope=slope).elevation
    return elevation.get_slope_angle(elevation.width / 2, elevation.length / 2)


def test_slope_help_says_what_the_presets_do() -> None:
    """0 is not a flat request, and two presets ignore the slope."""
    text = terrain_engine_contract().ui_hints.fields["slope_angle_deg"].help
    assert text is not None
    for preset in get_environment_preset_names():
        if _middle_slope(preset, 5.0) == pytest.approx(0.0):
            assert preset.replace("_", " ") in text
        else:
            assert _middle_slope(preset, 0.0) > 0.0
    assert "0 keeps the preset's own slope" in text
