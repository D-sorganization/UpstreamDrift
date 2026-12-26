"""Unit tests for the headless Grip Wrench Plots tool contract (Refs #17252)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from src.shared.python.loop_nullspace.sensitivity_options import (
    SensitivitySpec,
    disturbance_from_dict,
    option_catalogue,
)
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.grip_wrench_plots.variability_request import (
    DisturbanceChoice,
    VariabilityChoices,
    parse_channels,
    sensitivity_options,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Grip Wrench Plots tool contract module."""
    from src.tools.grip_wrench_plots import tool_contract

    return tool_contract


def _to_sensitivity_spec(resolved: dict[str, object]) -> SensitivitySpec:
    cat = option_catalogue()
    choices = VariabilityChoices(
        disturbances=(
            DisturbanceChoice(
                name=str(resolved["disturbance_name"]),
                stage=str(resolved["stage"]),
                spectrum=str(resolved["spectrum"]),
                persistent=bool(resolved["persistent"]),
                channels=parse_channels(str(resolved["channels"])),
                units=str(resolved["units"]),
                bandwidth_hz=(
                    None
                    if resolved["bandwidth_hz"] is None
                    else float(resolved["bandwidth_hz"])  # type: ignore[arg-type]
                ),
            ),
        ),
        mechanisms=(str(resolved["mechanism"]),),
        strategies=None,
        outcome_priority=(str(resolved["outcome"]),),
    )
    payload = sensitivity_options(choices, cat)
    return SensitivitySpec(
        disturbances=tuple(
            disturbance_from_dict(d) for d in payload["disturbance_spec"]
        ),
        mechanisms=payload["mechanisms"],
        outcome_priority=payload["outcome_priority"],
    )


def test_grip_wrench_plots_contract_imports_without_pyqt6() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.grip_wrench_plots.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.grip_wrench_plots_contract(); "
        "assert contract.tool_id == 'grip_wrench_plots'; "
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


def test_grip_wrench_plots_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.grip_wrench_plots_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "grip_wrench_plots"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("grip_wrench_plots") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "sensitivity_report",
        "wrench_traces",
        "sensitivity_record",
    )


def test_grip_wrench_plots_contract_inlines_the_shared_strict_schema_builder() -> None:
    """The contract builds its schema inline, not through a private helper.

    A private ``_input_schema()`` helper duplicates the ``_input_schema()`` /
    ``ToolContract(...)`` block that every sibling contract declares, so the
    repository DRY duplication gate flags the second one to land (fingerprint
    ``06eeb263af38``). The shared builder keeps the schema strict.
    """
    mod = _load_contract_module()
    assert not hasattr(mod, "_input_schema")

    source = Path(str(mod.__file__)).read_text(encoding="utf-8")
    assert "input_schema=build_strict_input_schema(" in source
    inline_args = source.split("input_schema=build_strict_input_schema(", 1)[1]
    assert inline_args.lstrip().startswith("GripWrenchPlotsToolInputs")


def test_grip_wrench_plots_defaults_and_variants_build_sensitivity_spec() -> None:
    """Validated defaults, OU with bandwidth, and persistent build SensitivitySpec."""
    mod = _load_contract_module()
    contract = mod.grip_wrench_plots_contract()
    cat = option_catalogue()

    resolved = validate_inputs(contract, {})
    assert resolved["mechanism"] == "H-GEOMETRIC-PRELOAD"
    assert resolved["spectrum"] == "white"
    assert resolved["stage"] == cat["stages"][0]["id"]
    assert resolved["outcome"] == cat["outcomes"][0]["id"]
    assert set(resolved) == set(ordered_fields(contract))

    spec = _to_sensitivity_spec(resolved)
    assert spec.primary_outcome == "face_angle"

    ou_spec = _to_sensitivity_spec(
        validate_inputs(
            contract, {"spectrum": "ornstein_uhlenbeck", "bandwidth_hz": 5.0}
        )
    )
    assert ou_spec.disturbances[0].bandwidth_hz == 5.0

    persistent_spec = _to_sensitivity_spec(
        validate_inputs(contract, {"persistent": True})
    )
    assert persistent_spec.disturbances[0].persistent is True


def test_grip_wrench_plots_rejects_unrunnable_inputs() -> None:
    """Omitted mechanisms/spectra, bad channels, and invalid bandwidth fail closed."""
    mod = _load_contract_module()
    contract = mod.grip_wrench_plots_contract()

    for bad_input, match in (
        ({"stage": "unknown_stage"}, "stage"),
        ({"spectrum": "pink"}, "spectrum"),
        ({"spectrum": "brown"}, "spectrum"),
        ({"mechanism": "H-NOISE-SIGNAL-DEPENDENT"}, "mechanism"),
        ({"mechanism": "H-UNKNOWN"}, "mechanism"),
        ({"outcome": "ball_speed"}, "outcome"),
        ({"bandwidth_hz": 0.0}, "bandwidth_hz"),
        ({"surprise_field": True}, "surprise_field"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)

    with pytest.raises(ValidationError):
        mod.GripWrenchPlotsToolInputs(channels="nonsense")
    with pytest.raises(ValidationError, match="bandwidth_hz"):
        mod.GripWrenchPlotsToolInputs(spectrum="ornstein_uhlenbeck")
    with pytest.raises(ValidationError, match="bandwidth_hz"):
        mod.GripWrenchPlotsToolInputs(spectrum="white", bandwidth_hz=2.0)
    with pytest.raises(ValidationError, match="bandwidth_hz"):
        mod.GripWrenchPlotsToolInputs(persistent=True, bandwidth_hz=2.0)


def test_grip_wrench_plots_contract_enum_parity() -> None:
    """Schema enums match runnable entries in option_catalogue()."""
    mod = _load_contract_module()
    contract = mod.grip_wrench_plots_contract()
    cat = option_catalogue()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["stage"]["enum"] == [str(e["id"]) for e in cat["stages"]]
    assert props["spectrum"]["enum"] == ["white", "ornstein_uhlenbeck"]
    assert props["mechanism"]["enum"] == [
        str(e["id"])
        for e in cat["mechanisms"]
        if str(e["id"]) != "H-NOISE-SIGNAL-DEPENDENT"
    ]
    assert props["outcome"]["enum"] == [str(e["id"]) for e in cat["outcomes"]]
