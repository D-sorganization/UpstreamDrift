"""Unit tests for the headless Simulation Backends tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from src.shared.python.simulation_backends import (
    GolfModelParams,
    LowerSegmentParams,
    UpperSegmentParams,
    available_backends,
)
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Simulation Backends tool contract module."""
    from src.tools.simulation_backends_launcher import tool_contract

    return tool_contract


def test_simulation_backends_contract_imports_without_pyqt6_or_cv2() -> None:
    """Importing tool_contract and building the contract never imports PyQt6 or cv2."""
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        "class _Block:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname in ('PyQt6', 'cv2') or fullname.startswith(('PyQt6.', 'cv2.')):\n"
        "            raise ImportError(f'blocked {fullname}')\n"
        "sys.meta_path.insert(0, _Block())\n"
        f"root = Path({str(_REPO_ROOT)!r}).resolve()\n"
        "sys.path.insert(0, str(root))\n"
        "import src.tools.simulation_backends_launcher.tool_contract as mod\n"
        "expected = (root / 'src' / 'tools' / 'simulation_backends_launcher' / 'tool_contract.py').resolve()\n"
        "actual = Path(mod.__file__).resolve()\n"
        "if actual != expected:\n"
        "    raise SystemExit(f'wrong checkout: {actual} != {expected}')\n"
        "contract = mod.simulation_backends_contract()\n"
        "if contract.tool_id != 'simulation_backends':\n"
        "    raise SystemExit(f'unexpected tool_id: {contract.tool_id}')\n"
        "blocked = sorted(m for m in sys.modules if m in ('PyQt6', 'cv2') or m.startswith(('PyQt6.', 'cv2.')))\n"
        "if blocked:\n"
        "    raise SystemExit(f'blocked imports loaded: {blocked}')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_simulation_backends_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.simulation_backends_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "simulation_backends"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("simulation_backends") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "rollout_traces",
        "cross_validation_report",
        "trace_hdf5",
    )


def test_simulation_backends_defaults_and_enums_round_trip() -> None:
    """Defaults match GolfModelParams.default() and backend enum matches available_backends()."""
    mod = _load_contract_module()
    contract = mod.simulation_backends_contract()
    expected_backends = tuple(sorted(available_backends()))

    resolved = validate_inputs(contract, {})
    assert set(resolved) == set(ordered_fields(contract))

    params = GolfModelParams(
        upper=UpperSegmentParams(
            length_m=resolved["arm_length_m"],  # type: ignore[arg-type]
            mass_kg=resolved["arm_mass_kg"],  # type: ignore[arg-type]
            center_of_mass_ratio=resolved["arm_com_ratio"],  # type: ignore[arg-type]
        ),
        lower=LowerSegmentParams(
            length_m=resolved["shaft_length_m"],  # type: ignore[arg-type]
            shaft_mass_kg=resolved["shaft_mass_kg"],  # type: ignore[arg-type]
            clubhead_mass_kg=resolved["clubhead_mass_kg"],  # type: ignore[arg-type]
            shaft_com_ratio=resolved["shaft_com_ratio"],  # type: ignore[arg-type]
        ),
        plane_inclination_deg=resolved["plane_inclination_deg"],  # type: ignore[arg-type]
        damping_shoulder=resolved["damping_shoulder"],  # type: ignore[arg-type]
        damping_wrist=resolved["damping_wrist"],  # type: ignore[arg-type]
        gravity_m_s2=resolved["gravity_m_s2"],  # type: ignore[arg-type]
        gravity_enabled=bool(resolved["gravity_enabled"]),
        constrained_to_plane=bool(resolved["constrained_to_plane"]),
    )
    baseline = GolfModelParams.default()
    assert params.upper.length_m == baseline.upper.length_m
    assert params.lower.clubhead_mass_kg == baseline.lower.clubhead_mass_kg
    assert params.plane_inclination_deg == baseline.plane_inclination_deg

    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    assert tuple(props["backend"]["enum"]) == expected_backends
    for backend in props["backend"]["enum"]:
        assert validate_inputs(contract, {"backend": backend})["backend"] == backend


def test_rollout_defaults_and_limits_match_the_desktop_window() -> None:
    """An untouched page asks for the rollout the window and its help page describe."""
    contract = _load_contract_module().simulation_backends_contract()
    resolved = validate_inputs(contract, {})
    assert (resolved["horizon_steps"], resolved["timestep_s"]) == (300, 0.005)

    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    steps, timestep = props["horizon_steps"], props["timestep_s"]
    assert (steps["minimum"], steps["maximum"]) == (10, 5000)
    assert (timestep["minimum"], timestep["maximum"]) == (0.0001, 0.1)


def test_simulation_backends_rejects_invalid_inputs() -> None:
    """Unknown fields, bad backends, non-positive values, and non-finite floats fail closed."""
    mod = _load_contract_module()
    contract = mod.simulation_backends_contract()

    for bad_input, match in (
        ({"surprise_field": True}, "surprise_field"),
        ({"backend": "godot"}, "backend"),
        ({"timestep_s": 0.0}, "timestep_s"),
        ({"timestep_s": 0.00009}, "timestep_s"),
        ({"horizon_steps": 9}, "horizon_steps"),
        ({"arm_length_m": -0.1}, "arm_length_m"),
        ({"arm_mass_kg": 0.0}, "arm_mass_kg"),
        ({"clubhead_mass_kg": 0.0}, "clubhead_mass_kg"),
        ({"plane_inclination_deg": 120.0}, "plane_inclination_deg"),
        ({"gravity_m_s2": float("nan")}, "gravity_m_s2"),
        ({"gravity_m_s2": float("inf")}, "gravity_m_s2"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)
