"""Unit tests for the headless swing_optimizer tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from src.shared.python.optimization._swing_models import (
    OptimizationConstraint,
    OptimizationObjective,
)
from src.shared.python.optimization.swing_optimizer import SwingOptimizer
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    validate_against_manifest,
    validate_inputs,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
SCHEMA_PATH = REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _defaults(contract: Any) -> dict[str, Any]:
    return {
        name: prop["default"]
        for name, prop in contract.input_schema["properties"].items()
        if "default" in prop
    }


def test_swing_optimizer_tool_contract_imports_without_qt_or_cv2() -> None:
    expected = (
        REPO_ROOT / "src" / "tools" / "swing_optimizer" / "tool_contract.py"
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
        "from src.tools.swing_optimizer import tool_contract as tc\n"
        "actual = Path(tc.__file__).resolve()\n"
        "if actual != expected:\n"
        "    raise SystemExit(f'{actual} != {expected}')\n"
        "c = tc.swing_optimizer_contract()\n"
        "if c.tool_id != 'swing_optimizer':\n"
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


def test_swing_optimizer_contract_matches_manifest_registry_and_schema() -> None:
    from src.tools.swing_optimizer.tool_contract import swing_optimizer_contract

    contract = swing_optimizer_contract()
    assert contract.tool_id == "swing_optimizer"
    validate_against_manifest(contract)

    registry = ToolContractRegistry()
    registry.register(contract)
    assert registry.get("swing_optimizer").tool_id == "swing_optimizer"

    envelope_schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), envelope_schema)

    props = contract.input_schema["properties"]
    for multi in ("objectives", "constraints"):
        assert contract.ui_hints.fields[multi].control == "select"
        assert props[multi]["type"] == "array"
        assert props[multi]["items"]["type"] == "string"
        assert "enum" in props[multi]["items"]


def test_swing_optimizer_defaults_and_all_enums_round_trip_domain_models() -> None:
    from src.tools.swing_optimizer.tool_contract import (
        build_optimizer_models,
        swing_optimizer_contract,
    )

    contract = swing_optimizer_contract()
    defaults = _defaults(contract)
    validated = validate_inputs(contract, defaults)
    golfer, club, config = build_optimizer_models(validated)
    optimizer = SwingOptimizer(golfer, club, config)
    assert optimizer.config.n_nodes == config.n_nodes

    props = contract.input_schema["properties"]
    # Every declared objective enum value round-trips
    obj_enum = props["objectives"]["items"]["enum"]
    assert set(obj_enum) == {o.value for o in OptimizationObjective}
    for obj in obj_enum:
        payload = {**defaults, "objectives": [obj]}
        g, c, cfg = build_optimizer_models(validate_inputs(contract, payload))
        assert OptimizationObjective(obj) in cfg.objectives
        SwingOptimizer(g, c, cfg)

    # Every declared constraint enum value round-trips
    con_enum = props["constraints"]["items"]["enum"]
    assert set(con_enum) == {c.value for c in OptimizationConstraint}
    for con in con_enum:
        payload = {**defaults, "constraints": [con]}
        g, c, cfg = build_optimizer_models(validate_inputs(contract, payload))
        assert OptimizationConstraint(con) in cfg.constraints
        SwingOptimizer(g, c, cfg)

    # Every shaft_flex, kick_point, and solver enum value round-trips
    for key in ("shaft_flex", "kick_point", "solver"):
        values = props[key]["enum"]
        assert len(values) >= 3
        for value in values:
            payload = {**defaults, key: value}
            g, c, cfg = build_optimizer_models(validate_inputs(contract, payload))
            SwingOptimizer(g, c, cfg)


@pytest.mark.parametrize(
    "override",
    [
        {"objectives": []},
        {"objectives": ["not_an_objective"]},
        {"constraints": ["not_a_constraint"]},
        {"shaft_flex": "titanium_noodle"},
        {"kick_point": "ultra_low"},
        {"solver": "bogus_solver"},
        {"n_nodes": 1},
        {"swing_duration": 0.0},
        {"backswing_fraction": 0.99},
        {"height": float("nan")},
        {"mass": float("inf")},
        {"unknown_key": 123},
    ],
)
def test_swing_optimizer_contract_fails_closed_on_invalid_inputs(
    override: dict[str, Any],
) -> None:
    from src.tools.swing_optimizer.tool_contract import swing_optimizer_contract

    contract = swing_optimizer_contract()
    payload = {**_defaults(contract), **override}
    with pytest.raises((InvalidToolInputsError, ValueError)):
        validate_inputs(contract, payload)
