"""Headless versioned tool-contract tests for golf_environment (#17252)."""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    validate_inputs,
)
from src.tools.golf_environment.shots import (
    HoleShot,
    TargetFlight,
    load_shots_settings,
    shots_on_hole,
)
from src.tools.golf_environment.tool_contract import (
    SCHEMA_VERSION,
    golf_environment_contract,
)
from src.tools.native_viewer_export.display_units import (
    DISTANCE_UNITS,
    SPEED_UNITS,
    DisplayUnits,
)

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def test_golf_environment_contract_schema_and_headless_import() -> None:
    contract = golf_environment_contract()
    assert contract.tool_id == "golf_environment"
    assert contract.schema_version == SCHEMA_VERSION == 1
    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    script = (
        "import sys; "
        "sys.modules['PyQt6'] = None; "
        "sys.modules['cv2'] = None; "
        "sys.modules['fastapi'] = None; "
        "sys.modules['matplotlib'] = None; "
        "from src.tools.golf_environment.tool_contract import "
        "golf_environment_contract; "
        "c = golf_environment_contract(); "
        "assert c.tool_id == 'golf_environment'"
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


def test_select_enums_match_settings_and_display_units() -> None:
    contract = golf_environment_contract()
    settings = load_shots_settings()
    props = contract.input_schema["properties"]

    for name, hint in contract.ui_hints.fields.items():
        if hint.control == "select":
            enum_vals = props[name].get("enum")
            assert isinstance(enum_vals, list) and len(enum_vals) > 0, name

    assert props["hole_preset"]["enum"] == sorted(settings["hole"]["presets"])
    assert props["hole_preset"]["default"] == settings["hole"]["default"]
    assert props["distance_unit"]["enum"] == list(DISTANCE_UNITS)
    assert props["speed_unit"]["enum"] == list(SPEED_UNITS)


def test_bounds_and_enums_align_with_domain_models() -> None:
    contract = golf_environment_contract()

    for bad_length in (0.0, -5.0):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, {"hole_length_m": bad_length})

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"distance_decimals": -1})
    with pytest.raises(ValueError):
        DisplayUnits(distance_decimals=-1)

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"hole_preset": "par99"})

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"distance_unit": "furlongs"})
    with pytest.raises(ValueError):
        DisplayUnits(distance_unit="furlongs")

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {"speed_unit": "knots"})
    with pytest.raises(ValueError):
        DisplayUnits(speed_unit="knots")


def test_defaults_and_enum_matrix_round_trip_through_shots_on_hole() -> None:
    contract = golf_environment_contract()
    settings = load_shots_settings()
    presets = settings["hole"]["presets"]
    palette = settings["shot_colours_rgba"]
    flight = TargetFlight(
        trajectory_m=[[0.0, 0.0, 0.0], [150.0, 2.0, 0.0]],
        carry_m=150.0,
        lateral_m=-2.0,
    )

    filled_default = validate_inputs(contract, {})
    assert filled_default["hole_preset"] == settings["hole"]["default"]
    default_len = float(presets[str(filled_default["hole_preset"])]["length_m"])
    default_hole = SimpleNamespace(
        tee_position=(0.0, 0.0, 0.0),
        pin_position=(default_len, 0.0, 0.0),
    )
    default_shots = shots_on_hole(
        [flight], default_hole, ["Shot 1"], [tuple(palette[0])]
    )
    assert len(default_shots) == 1 and isinstance(default_shots[0], HoleShot)

    for hole_preset, dist_unit, speed_unit in itertools.product(
        sorted(presets), DISTANCE_UNITS, SPEED_UNITS
    ):
        filled = validate_inputs(
            contract,
            {
                "hole_preset": hole_preset,
                "hole_length_m": 200.0,
                "distance_unit": dist_unit,
                "speed_unit": speed_unit,
                "distance_decimals": 1,
                "club_roll_deg": -4.0,
                "ball_shift_m": 0.02,
            },
        )
        units = DisplayUnits(
            distance_unit=str(filled["distance_unit"]),
            speed_unit=str(filled["speed_unit"]),
            distance_decimals=int(filled["distance_decimals"]),
        )
        assert units.distance_unit == dist_unit
        hole = SimpleNamespace(
            tee_position=(0.0, 0.0, 0.0),
            pin_position=(float(filled["hole_length_m"]), 0.0, 0.0),
        )
        mapped = shots_on_hole([flight], hole, ["Shot 1"], [tuple(palette[0])])
        assert len(mapped) == 1 and isinstance(mapped[0], HoleShot)
        assert mapped[0].carry_m == pytest.approx(150.0)
