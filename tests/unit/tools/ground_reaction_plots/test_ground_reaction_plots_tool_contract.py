"""Unit tests for the headless Ground Reaction Plots tool contract (Refs #17252)."""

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
    validate_against_manifest,
    validate_inputs,
)
from src.tools.ground_reaction_plots.plate_import_form import (
    FORM_FIELDS,
    context_from_form,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Ground Reaction Plots tool contract module."""
    from src.tools.ground_reaction_plots import tool_contract

    return tool_contract


def test_ground_reaction_plots_contract_imports_without_pyqt6() -> None:
    """Importing tool_contract and building the contract never imports PyQt6."""
    probe = (
        "import sys; from pathlib import Path; "
        f"root = Path({str(_REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "import src.tools.ground_reaction_plots.tool_contract as mod; "
        "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__; "
        "contract = mod.ground_reaction_plots_contract(); "
        "assert contract.tool_id == 'ground_reaction_plots'; "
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


def test_ground_reaction_plots_contract_matches_manifest_and_schema() -> None:
    """Contract registers cleanly in ToolContractRegistry and satisfies v1 JSON Schema."""
    mod = _load_contract_module()
    contract = mod.ground_reaction_plots_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "ground_reaction_plots"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("ground_reaction_plots") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert tuple(r.kind for r in contract.results) == (
        "grf_summary",
        "force_traces",
        "plate_record",
    )


MODEL = {"ground_reaction_file": "model.json"}
TRIAL = {
    **MODEL,
    "plate_file": "swing.json",
    "uncertainty_source": "calibration record",
    "force_floor_n": 5.0,
    "force_fraction": 0.01,
    "cop_m": 0.004,
    "sensing_depth_m": 0.02,
    "sensing_depth_sigma_m": 0.001,
    "capacity_n": 9000.0,
    "skew_s": 0.0,
    "origin_m": [0.0, 0.0, 0.0],
    "offset_s": 0.1,
    "sigma_offset_s": 0.002,
    "alignment_note": "lined up by hand",
}


def _form_texts(inputs: dict) -> dict[str, str]:
    """Write validated inputs the way the desktop form holds them."""
    keys = {field.key for field in FORM_FIELDS} & set(inputs)
    return {
        key: ", ".join(map(str, inputs[key]))
        if isinstance(inputs[key], list)
        else str(inputs[key])
        for key in keys
    }


def _contract() -> ToolContract:
    return _load_contract_module().ground_reaction_plots_contract()


@pytest.mark.parametrize(
    "extra",
    [{}, {"alignment_kind": "cross_correlation", "derived_from_model": "model-7"}],
)
def test_accepted_trial_inputs_are_ones_the_desktop_form_reads(extra: dict) -> None:
    """Inputs the contract accepts build the tool's own import context."""
    context = context_from_form(
        _form_texts(validate_inputs(_contract(), TRIAL | extra))
    )
    assert context.declared.capacity_n == 9000.0
    assert context.alignment.offset_s == 0.1
    assert context.alignment.derived_from_model == extra.get("derived_from_model")


def test_every_form_row_is_an_input_with_the_forms_own_choices() -> None:
    """No row is missing, renamed or given another default than the form's."""
    props = _contract().input_schema["properties"]
    assert set(props) == {
        "ground_reaction_file",
        "plate_file",
        *(field.key for field in FORM_FIELDS),
    }
    for field in FORM_FIELDS:
        if field.choices:
            assert props[field.key]["enum"] == list(field.choices)
            assert props[field.key]["default"] == field.initial


def test_model_alone_is_enough_but_a_trial_needs_its_declarations() -> None:
    """A trial with nothing declared is refused, naming every missing row."""
    assert validate_inputs(_contract(), MODEL)["handedness"] == "RH"
    with pytest.raises(InvalidToolInputsError) as refused:
        validate_inputs(_contract(), MODEL | {"plate_file": "swing.json"})
    needed = {f.key for f in FORM_FIELDS if f.required and not f.initial}
    assert {error.field for error in refused.value.errors} == needed


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"ground_reaction_file": " "}, "ground_reaction_file"),
        ({"handedness": "BOTH"}, "handedness"),
        ({"alignment_kind": "guessed"}, "alignment_kind"),
        ({"alignment_kind": "cross_correlation"}, "derived_from_model"),
        ({"derived_from_model": "model-7"}, "derived_from_model"),
        ({"cop_skew": "correlated"}, "cop_skew"),
        ({"force_floor_n": 0.0}, "force_floor_n"),
        ({"skew_s": -1.0}, "skew_s"),
        ({"origin_m": [0.0, 0.0]}, "origin_m"),
        ({"surprise_field": True}, "surprise_field"),
    ],
)
def test_values_the_tool_refuses_are_refused_by_name(change: dict, field: str) -> None:
    """Each bad value fails closed on its own field."""
    with pytest.raises(InvalidToolInputsError) as refused:
        validate_inputs(_contract(), TRIAL | change)
    assert [error.field for error in refused.value.errors] == [field]


def test_no_result_uses_a_viewer_that_cannot_show_it() -> None:
    """``kinematics_3d`` draws joints and frames, not force vectors."""
    assert "kinematics_3d" not in {r.viewer for r in _contract().results}
