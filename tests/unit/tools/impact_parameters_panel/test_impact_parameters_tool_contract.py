"""Unit tests for the headless ``impact_parameters`` tool contract (#17252)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.shared.python.impact_parameters.panel_model import UNITS
from src.shared.python.impact_parameters.target_frame import (
    HANDEDNESS,
    UD_DEFAULT_FRAME_ID,
    UD_DEFAULT_TARGET_DIR,
    UD_DEFAULT_UP,
    TargetFrame,
)
from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.impact_parameters_panel.tool_contract import (
    TOOL_ID,
    TOOL_TITLE,
    impact_parameters_contract,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_tool_contract_imports_without_pyqt6_or_api() -> None:
    """Loading the contract in a fresh process must not import PyQt6 or src.api."""
    probe = (
        "import sys; "
        "from pathlib import Path; "
        f"root = Path({str(REPO_ROOT)!r}).resolve(); "
        "sys.path.insert(0, str(root)); "
        "from src.tools.impact_parameters_panel import tool_contract as tc; "
        "mod_path = Path(tc.__file__).resolve(); "
        "assert mod_path.is_relative_to(root), f'{mod_path} outside {root}'; "
        "tc.impact_parameters_contract(); "
        "qt = [m for m in sys.modules if m == 'PyQt6' or m.startswith('PyQt6.')]; "
        "assert not qt, f'PyQt6 loaded: {qt}'; "
        "api = [m for m in sys.modules if m == 'src.api' or m.startswith('src.api.')]; "
        "assert not api, f'src.api loaded: {api}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_contract_registers_against_launcher_manifest_and_schema() -> None:
    """Contract must match v1 schema, manifest tile id, and registry rules."""
    contract = impact_parameters_contract()
    assert contract.tool_id == TOOL_ID == "impact_parameters"
    assert contract.title == TOOL_TITLE == "Impact Parameters"
    assert contract.schema_version == 1
    validate_against_manifest(contract)

    assert any(r.viewer == "report_preview" for r in contract.results)
    assert any(r.viewer == "download" for r in contract.results)

    group_ids = [g.id for g in contract.ui_hints.groups]
    assert group_ids == ["source", "frame", "display"]
    fields = ordered_fields(contract)
    assert set(fields) == set(contract.input_schema["properties"])

    registry = ToolContractRegistry([contract])
    assert registry.get("impact_parameters") == contract

    jsonschema = pytest.importorskip("jsonschema")
    schema_path = REPO_ROOT / "schemas" / "tool-contract-v1.json"
    import json

    v1_schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(contract.model_dump(mode="json"), v1_schema)


def test_contract_enum_parity_with_shared_model() -> None:
    """Contract enums must stay locked to target_frame.HANDEDNESS and panel_model.UNITS."""
    contract = impact_parameters_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)
    handedness_prop = props["handedness"]
    units_prop = props["units"]
    assert isinstance(handedness_prop, dict)
    assert isinstance(units_prop, dict)
    assert tuple(handedness_prop["enum"]) == HANDEDNESS
    assert tuple(units_prop["enum"]) == UNITS


def test_contract_validates_defaults_and_rejects_bad_inputs() -> None:
    """Defaults must match ADR-0041 target frame and invalid inputs must fail closed."""
    pytest.importorskip("jsonschema")
    contract = impact_parameters_contract()
    source = {"source_path": "swing.c3d"}
    defaults = validate_inputs(contract, source)
    assert defaults["source_path"] == "swing.c3d"
    for missing in ({}, {"source_path": ""}):
        with pytest.raises(InvalidToolInputsError, match="source_path"):
            validate_inputs(contract, missing)
    assert defaults["impact_time_s"] is None
    assert defaults["handedness"] == "right"
    assert "heading_deg" not in contract.input_schema["properties"]
    assert list(defaults["target_dir"]) == list(UD_DEFAULT_TARGET_DIR)
    assert list(defaults["up"]) == list(UD_DEFAULT_UP)
    assert list(defaults["ball_m"]) == [0.0, 0.0, 0.0]
    assert defaults["ground_height_m"] == 0.0
    assert defaults["frame_id"] == UD_DEFAULT_FRAME_ID
    assert defaults["units"] == "mph"
    # The card always carries both, so neither is a choice.
    for fixed in ("include_d_plane", "include_unavailable_reasons"):
        assert fixed not in defaults

    frame = TargetFrame(
        target_dir=tuple(defaults["target_dir"]),  # type: ignore[arg-type]
        up=tuple(defaults["up"]),  # type: ignore[arg-type]
        ball_m=tuple(defaults["ball_m"]),  # type: ignore[arg-type]
        handedness=str(defaults["handedness"]),
        ground_height_m=float(defaults["ground_height_m"]),  # type: ignore[arg-type]
        frame_id=str(defaults["frame_id"]),
    )
    assert frame.handedness == "right"
    for h in HANDEDNESS:
        val = validate_inputs(contract, {**source, "handedness": h})
        assert TargetFrame(handedness=str(val["handedness"])).handedness == h
    for u in UNITS:
        assert validate_inputs(contract, {**source, "units": u})["units"] == u

    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {**source, "handedness": "ambidextrous"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {**source, "units": "kph"})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {**source, "heading_deg": 15.0})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {**source, "impact_time_s": -0.5})
    with pytest.raises(InvalidToolInputsError):
        validate_inputs(contract, {**source, "unknown_param": 123})
