"""Unit tests for the headless golf_simulator tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from src.shared.python.golf_simulator.contracts import (
    ContactStatus,
    NumericalStatus,
    ScientificStatus,
    ShotEnvelope,
    SourceKind,
)
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    validate_against_manifest,
    validate_inputs,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _enum_values(contract: ToolContract, key: str) -> list[str]:
    properties = contract.input_schema["properties"]
    assert isinstance(properties, dict)
    prop = properties[key]
    assert isinstance(prop, dict)
    values = prop["enum"]
    assert isinstance(values, list)
    result: list[str] = []
    for value in values:
        assert isinstance(value, str)
        result.append(value)
    return result


def _defaults(contract: ToolContract) -> dict[str, Any]:
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    return {
        name: prop["default"]
        for name, prop in props.items()
        if isinstance(prop, dict) and "default" in prop
    }


def test_golf_simulator_tool_contract_imports_without_qt_or_cv2() -> None:
    expected = (
        REPO_ROOT / "src" / "tools" / "golf_simulator" / "tool_contract.py"
    ).resolve()
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        f"root = Path({str(REPO_ROOT)!r}).resolve()\n"
        f"expected = Path({str(expected)!r}).resolve()\n"
        "sys.path.insert(0, str(root))\n"
        "sys.modules['PyQt6'] = None\n"
        "sys.modules['PyQt6.QtWidgets'] = None\n"
        "sys.modules['cv2'] = None\n"
        "from src.tools.golf_simulator import tool_contract as tc\n"
        "actual = Path(tc.__file__).resolve()\n"
        "if actual != expected:\n"
        "    raise SystemExit(f'{actual} != {expected}')\n"
        "c = tc.golf_simulator_contract()\n"
        "if c.tool_id != 'golf_simulator':\n"
        "    raise SystemExit(c.tool_id)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_golf_simulator_contract_matches_manifest_registry_and_schema() -> None:
    from src.tools.golf_simulator.tool_contract import golf_simulator_contract

    contract = golf_simulator_contract()
    assert contract.tool_id == "golf_simulator"
    validate_against_manifest(contract)

    registry = ToolContractRegistry()
    registry.register(contract)
    assert registry.get("golf_simulator").tool_id == "golf_simulator"

    envelope_schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), envelope_schema)

    assert set(_enum_values(contract, "source_kind")) == {
        SourceKind.MANUAL.value,
        SourceKind.IMPORTED.value,
    }
    assert set(_enum_values(contract, "contact_status")) == {
        e.value for e in ContactStatus
    }
    assert set(_enum_values(contract, "numerical_status")) == {
        e.value for e in NumericalStatus
    }
    assert set(_enum_values(contract, "scientific_status")) == {
        e.value for e in ScientificStatus
    }


def test_golf_simulator_defaults_and_all_enums_round_trip_shot_envelope() -> None:
    from src.tools.golf_simulator.tool_contract import (
        build_shot_envelope,
        golf_simulator_contract,
    )

    contract = golf_simulator_contract()
    defaults = _defaults(contract)
    env = build_shot_envelope(validate_inputs(contract, defaults))
    assert isinstance(env, ShotEnvelope)
    assert env.schema_version == 1

    for key in (
        "source_kind",
        "contact_status",
        "numerical_status",
        "scientific_status",
    ):
        for val in _enum_values(contract, key):
            built = build_shot_envelope(
                validate_inputs(contract, {**defaults, key: val})
            )
            assert isinstance(built, ShotEnvelope)


@pytest.mark.parametrize(
    "override",
    [
        {"shot_id": "   "},
        {"session_id": "\t"},
        {"source_kind": "model_contact"},
        {"contact_status": "bogus"},
        {"numerical_status": "bogus"},
        {"scientific_status": "bogus"},
        {"ball_speed_mps": 0.0},
        {"ball_speed_mps": float("nan")},
        {"launch_angle_deg": 95.0},
        {"backspin_rpm": float("inf")},
        {"unknown_key": 1},
    ],
)
def test_golf_simulator_contract_fails_closed_on_invalid_inputs(
    override: dict[str, Any],
) -> None:
    from src.tools.golf_simulator.tool_contract import golf_simulator_contract

    contract = golf_simulator_contract()
    payload = {**_defaults(contract), **override}
    with pytest.raises((InvalidToolInputsError, ValueError)):
        validate_inputs(contract, payload)
