"""Unit tests for the headless Motion Matching tool contract (Refs #17252)."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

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
    properties = contract.input_schema["properties"]
    assert isinstance(properties, dict)
    assert set(fields) == set(properties)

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
        payload: dict[str, Any] = {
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
            resolved: dict[str, Any] = dict(validate_inputs(contract, payload))
            request_model.MatchRequest(**resolved)
        else:
            with pytest.raises(InvalidToolInputsError):
                validate_inputs(contract, payload)


_SUBJECT_BOUND_FIELDS = (
    "stature_m",
    "mass_kg",
    "trunk_scale",
    "arm_scale",
    "shoulder_scale",
)

# Edge values shared by every subject field: its positive guard is `> 0` in both
# `Field(gt=0.0)` and `MatchRequest.__post_init__`.
_SUBJECT_EDGES = ((-1.0, False), (0.0, False), (1e-09, True), (1.71, True))

# (field, edge value, whether both bound definitions must accept it).
_BOUND_EDGES = tuple(
    (field, value, accepted)
    for field in _SUBJECT_BOUND_FIELDS
    for value, accepted in _SUBJECT_EDGES
) + (
    ("shooting_gain", -1e-09, False),
    ("shooting_gain", 0.0, True),
    ("shooting_gain", 1.0, True),
    ("shooting_gain", 1.000000001, False),
    ("shooting_gain", 2.0, False),
    ("shooting_fit", -1, False),
    ("shooting_fit", 0, True),
    ("shooting_fit", 3, True),
)


@pytest.mark.parametrize(
    ("field", "value", "accepted"),
    [
        pytest.param(
            field,
            value,
            accepted,
            id=f"{field}={value!r}:{'accepted' if accepted else 'refused'}",
        )
        for field, value, accepted in _BOUND_EDGES
    ],
)
def test_motion_matching_bound_edges_answer_alike_in_contract_and_request(
    field: str, value: float, accepted: bool
) -> None:
    """Each numeric bound answers identically in both definitions.

    The bounds are written twice — ``Field(gt=/ge=/le=)`` on
    ``MotionMatchingToolInputs`` and the guards in ``MatchRequest.__post_init__``
    — so each edge is asserted against ``validate_inputs`` and against a direct
    ``MatchRequest``. Moving either definition alone reddens one case.
    """
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()
    payload: dict[str, Any] = {field: value}

    if accepted:
        resolved: dict[str, Any] = dict(validate_inputs(contract, payload))
        assert resolved[field] == value
        request_model.MatchRequest(**resolved)
        request_model.MatchRequest(capture="driver", club="driver", **payload)
        return

    with pytest.raises(InvalidToolInputsError, match=field):
        validate_inputs(contract, payload)
    with pytest.raises(ValueError):
        request_model.MatchRequest(capture="driver", club="driver", **payload)


def test_motion_matching_contract_pins_deliberate_bound_differences() -> None:
    """``output_name`` length and ``neural_mode`` spellings differ by design.

    The contract bounds the client-facing run name and accepts only the canonical
    mode spellings, while ``MatchRequest`` keeps no name bound and normalises the
    alias spellings in ``_NEURAL_MODE_ALIASES``. Pinning both halves keeps either
    definition from drifting silently into the other.
    """
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()

    for value, accepted in (("", False), ("x" * 128, True), ("x" * 129, False)):
        if accepted:
            assert validate_inputs(contract, {"output_name": value})["output_name"] == (
                value
            )
        else:
            with pytest.raises(InvalidToolInputsError, match="output_name"):
                validate_inputs(contract, {"output_name": value})
        request = request_model.MatchRequest(
            capture="driver", club="driver", output_name=value
        )
        assert request.output_name == value

    for alias, canonical in (
        ("classical only", "classical"),
        ("classical_only", "classical"),
        ("neural preview", "preview"),
        ("neural_preview", "preview"),
        ("neural verified", "verified"),
        ("neural_verified", "verified"),
        ("CLASSICAL", "classical"),
    ):
        with pytest.raises(InvalidToolInputsError, match="neural_mode"):
            validate_inputs(contract, {"neural_mode": alias})
        # The schema enum comes from ``request_model.NEURAL_MODES`` while the
        # model pins ``NeuralModeName``; the alias must fail both.
        with pytest.raises(ValidationError):
            mod.MotionMatchingToolInputs(neural_mode=alias)
        request = request_model.MatchRequest(
            capture="driver", club="driver", neural_mode=alias
        )
        assert request.neural_mode == canonical

    for canonical in request_model.NEURAL_MODES:
        canonical_payload: dict[str, Any] = {"neural_mode": canonical}
        assert validate_inputs(contract, canonical_payload)["neural_mode"] == canonical
        request = request_model.MatchRequest(
            capture="driver", club="driver", **canonical_payload
        )
        assert request.neural_mode == canonical


@pytest.mark.parametrize(
    "field,value",
    [
        (field, value)
        for field in (*_SUBJECT_BOUND_FIELDS, "shooting_gain")
        for value in (
            -sys.float_info.max,
            -1e-9,
            0.0,
            1e-9,
            1.0 - 1e-9,
            1.0,
            1.0 + 1e-9,
            sys.float_info.max,
        )
    ]
    + [("shooting_fit", value) for value in (-1, 0, 1, 2**63, 2.5, "3")],
)
def test_numeric_validation_agrees_with_match_request(field: str, value: Any) -> None:
    """Both contract paths agree with the request, including absent upper bounds.

    Finite extremes expose any finite upper limit added to just one definition.
    Integral floats and booleans are deliberately excluded here: MatchRequest's
    isinstance(int) check and the strict contract already differ on those types.
    """
    mod = _load_contract_module()
    contract = mod.motion_matching_contract()
    payload = {"capture": "driver", "club": "driver", field: value}
    answers: dict[str, bool] = {}
    for name, validate in (
        ("MatchRequest", lambda: request_model.MatchRequest(**payload)),
        ("validate_inputs", lambda: validate_inputs(contract, payload)),
        (
            "MotionMatchingToolInputs",
            lambda: mod.MotionMatchingToolInputs.model_validate(payload),
        ),
    ):
        try:
            validate()
        except (ValueError, InvalidToolInputsError):
            answers[name] = False
        else:
            answers[name] = True
    assert len(set(answers.values())) == 1, f"{field}={value!r}: {answers}"


@pytest.mark.parametrize("value", ["3", b"3", 3.0, True, False])
def test_shooting_fit_refuses_non_strict_integer_inputs(value: Any) -> None:
    """The direct Pydantic entry point must reject coercible integer inputs."""
    mod = _load_contract_module()
    with pytest.raises(ValidationError) as exc_info:
        mod.MotionMatchingToolInputs.model_validate({"shooting_fit": value})
    assert [(error["loc"], error["type"]) for error in exc_info.value.errors()] == [
        (("shooting_fit",), "int_type")
    ]


@pytest.mark.parametrize(
    "value,accepted",
    [
        (None, True),
        (-1.0, False),
        (0.0, False),
        (1e-9, True),
        (179.999999, True),
        (180.0, False),
        (sys.float_info.max, False),
    ],
)
def test_request_only_cutoff_bounds(value: float | None, accepted: bool) -> None:
    """Pin both Nyquist edges of the deliberately omitted request-only field."""
    if accepted:
        request = request_model.MatchRequest(
            capture="driver", club="driver", cutoff_hz=value
        )
        assert request.cutoff_hz == value
    else:
        with pytest.raises(ValueError, match="cutoff_hz"):
            request_model.MatchRequest(capture="driver", club="driver", cutoff_hz=value)
