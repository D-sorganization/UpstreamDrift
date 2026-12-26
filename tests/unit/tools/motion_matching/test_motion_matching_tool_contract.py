"""Unit tests for the headless Motion Matching tool contract (Refs #17252)."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from src.shared.python.tool_contract import (
    InvalidToolInputsError,
    ToolContract,
    ToolContractRegistry,
    ordered_fields,
    validate_against_manifest,
    validate_inputs,
)
from src.tools.motion_matching import request_model

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "tool-contract-v1.json"


def _load_contract_module():
    """Import the Motion Matching tool contract module."""
    from src.tools.motion_matching import tool_contract

    return tool_contract


def test_motion_matching_contract_imports_without_pyqt6_cv2_or_api() -> None:
    """Importing tool_contract works with PyQt6 and cv2 blocked, loading no src.api."""
    probe = "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            "class _Blocker:",
            "    def find_spec(self, fullname, path, target=None):",
            "        if fullname in ('PyQt6', 'cv2') or fullname.startswith(('PyQt6.', 'cv2.')):",
            "            raise ModuleNotFoundError(f'blocked {fullname}')",
            "        return None",
            "sys.meta_path.insert(0, _Blocker())",
            f"root = Path({str(_REPO_ROOT)!r}).resolve()",
            "sys.path.insert(0, str(root))",
            "import src.tools.motion_matching.tool_contract as mod",
            "assert Path(mod.__file__).resolve().is_relative_to(root), mod.__file__",
            "contract = mod.motion_matching_contract()",
            "assert contract.tool_id == 'motion_matching'",
            "bad = sorted(m for m in sys.modules if m in ('PyQt6', 'cv2', 'src.api') or m.startswith(('PyQt6.', 'cv2.', 'src.api.')))",
            "assert not bad, bad",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_motion_matching_contract_matches_manifest_schema_and_groups() -> None:
    """Contract registers cleanly, matches v1 schema, group order, and viewers."""
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()

    assert isinstance(contract, ToolContract)
    assert contract.tool_id == mod.TOOL_ID == "motion_matching"
    assert contract.schema_version == 1

    validate_against_manifest(contract)
    registry = ToolContractRegistry([contract])
    assert registry.get("motion_matching") == contract

    schema = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(contract.model_dump(mode="json"))

    assert [g.id for g in contract.ui_hints.groups] == [
        "run",
        "subject",
        "constraints",
        "neural",
    ]
    fields = ordered_fields(contract)
    assert len(fields) == len(set(fields))
    assert set(fields) == set(contract.input_schema["properties"])

    assert tuple((r.kind, r.viewer) for r in contract.results) == (
        ("receipt", "download"),
        ("kinematics_3d", "kinematics_3d"),
        ("model_document", "download"),
    )


def test_motion_matching_contract_defaults_and_match_request_parity() -> None:
    """Fields and defaults stay locked to ``MatchRequest`` minus documented omissions."""
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()
    model_fields = mod.MotionMatchingToolInputs.model_fields
    req_fields = {
        f.name: f
        for f in dataclasses.fields(request_model.MatchRequest)
        if f.name not in mod.OMITTED_MATCH_REQUEST_FIELDS
    }
    assert set(model_fields) == set(req_fields)
    for name, req_field in req_fields.items():
        if req_field.default is not dataclasses.MISSING:
            assert model_fields[name].default == req_field.default, name
    assert set(mod.OMITTED_MATCH_REQUEST_FIELDS) == {
        "output_root",
        "native_path",
        "osim_path",
        "candidate_path",
        "checkpoint_path",
        "neural_model",
        "cutoff_hz",
    }

    resolved = validate_inputs(contract, {})
    assert resolved["capture"] == "driver"
    assert resolved["club"] == "driver"
    assert resolved["backend"] == "mujoco"
    assert resolved["ik_backend"] == "lm"
    assert resolved["tracking"] == "kkt"
    assert resolved["step_mode"] == "physical"
    assert resolved["solver"] == "quadprog"
    assert set(resolved) == set(ordered_fields(contract))

    for bad_input, match in (
        ({"capture": "chip"}, "capture"),
        ({"club": "putter"}, "club"),
        ({"backend": "unreal"}, "backend"),
        ({"ik_backend": "ccd"}, "ik_backend"),
        ({"tracking": "magic"}, "tracking"),
        ({"step_mode": "warp"}, "step_mode"),
        ({"solver": "guess"}, "solver"),
        ({"stature_m": 0.0}, "stature_m"),
        ({"shooting_gain": 1.5}, "shooting_gain"),
        ({"surprise_field": True}, "surprise_field"),
        ({"cutoff_hz": 10.0}, "cutoff_hz"),
    ):
        with pytest.raises(InvalidToolInputsError, match=match):
            validate_inputs(contract, bad_input)


def test_motion_matching_inputs_enforce_strict_types_finiteness_and_cross_rules() -> (
    None
):
    """Direct model instantiation enforces extra=forbid, finiteness, enums, and cross rules."""
    mod = _load_contract_module()
    Inputs = mod.MotionMatchingToolInputs

    with pytest.raises(ValidationError, match="extra_forbidden"):
        Inputs(unknown_arg=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="finite_number"):
        Inputs(stature_m=math.nan)
    with pytest.raises(ValidationError, match="finite_number"):
        Inputs(mass_kg=math.inf)
    with pytest.raises(ValidationError):
        Inputs(backend="unreal")
    with pytest.raises(ValidationError):
        Inputs(capture="chip")
    with pytest.raises(ValidationError, match="mj-inverse"):
        Inputs(backend="drake", tracking="mj-inverse")
    with pytest.raises(ValidationError, match="Native IK"):
        Inputs(backend="pink", ik_backend="mujoco-minimize")
    with pytest.raises(ValidationError, match="free_wrists and bound_wrists"):
        Inputs(free_wrists=True, bound_wrists=True)


def test_motion_matching_contract_enum_parity_with_request_model() -> None:
    """Schema enums stay in lockstep with ``request_model`` constants."""
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()
    props = contract.input_schema["properties"]
    assert isinstance(props, dict)

    assert props["capture"]["enum"] == list(request_model.CAPTURES)
    assert props["club"]["enum"] == list(request_model.CLUBS)
    assert props["backend"]["enum"] == list(request_model.BACKENDS)
    assert props["ik_backend"]["enum"] == list(request_model.IK_BACKENDS)
    assert props["tracking"]["enum"] == list(request_model.TRACKING_BACKENDS)
    assert props["step_mode"]["enum"] == list(request_model.STEP_MODES)
    assert props["solver"]["enum"] == list(request_model.SOLVERS)
    assert props["neural_mode"]["enum"] == list(request_model.NEURAL_MODES)


def test_motion_matching_contract_cross_field_rules_match_request_via_validate_inputs() -> (
    None
):
    """Cross-field rules are enforced by validate_inputs and the serialized JSON Schema."""
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()
    serialized_schema = contract.model_dump(mode="json")["input_schema"]
    validator = Draft202012Validator(serialized_schema)

    for bad_combo in (
        {"backend": "drake", "tracking": "mj-inverse"},
        {"backend": "pink", "ik_backend": "mujoco-minimize"},
        {"free_wrists": True, "bound_wrists": True},
    ):
        with pytest.raises(InvalidToolInputsError):
            validate_inputs(contract, bad_combo)
        assert not validator.is_valid(bad_combo), bad_combo

    for backend, ik_backend, tracking, free_wrists, bound_wrists in itertools.product(
        request_model.BACKENDS,
        request_model.IK_BACKENDS,
        request_model.TRACKING_BACKENDS,
        (False, True),
        (False, True),
    ):
        payload = {
            "backend": backend,
            "ik_backend": ik_backend,
            "tracking": tracking,
            "free_wrists": free_wrists,
            "bound_wrists": bound_wrists,
        }
        try:
            request_model.MatchRequest(capture="driver", club="driver", **payload)
            req_ok = True
        except ValueError:
            req_ok = False

        if req_ok:
            resolved = validate_inputs(contract, payload)
            request_model.MatchRequest(**resolved)
        else:
            with pytest.raises(InvalidToolInputsError):
                validate_inputs(contract, payload)
