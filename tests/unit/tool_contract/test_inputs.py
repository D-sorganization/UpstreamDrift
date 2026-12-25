"""Tests for validating contract-shaped inputs (Issue #17328 / Epic #17252)."""

from __future__ import annotations

import copy
import hashlib
import subprocess
import sys
from typing import Any

import pytest

pytest.importorskip("jsonschema")

from src.shared.python.tool_contract import (  # noqa: E402
    InputError,
    InvalidToolInputsError,
    ToolContract,
    input_digest,
    validate_inputs,
)
from src.tools.swing_report_package.tool_contract import (  # noqa: E402
    swing_report_contract,
)
from tests.unit.tool_contract.test_tool_contract import (  # noqa: E402
    _EXAMPLE,
    _REPO_ROOT,
    _TOOL_ID,
)

pytestmark = pytest.mark.unit

_TAGS = {"type": "array", "items": {"enum": ["wet", "dry"]}, "default": ["dry"]}
_WIND = {"type": "object", "properties": {"speed": {"type": "number"}}}
_REPORT = {"bundle": "swing.npz", "out": "package", "checked": ["case_total"]}


def _contract(**properties: Any) -> ToolContract:
    """Return the example contract with ``properties`` added or replaced."""
    data = copy.deepcopy(_EXAMPLE)
    extra = {"tags": copy.deepcopy(_TAGS), "wind": _WIND}
    data["input_schema"]["properties"] |= extra | properties
    return ToolContract.model_validate(data)


def _errors(contract: ToolContract, values: Any) -> tuple[InputError, ...]:
    """Return every error of ``values``, which must be refused."""
    with pytest.raises(InvalidToolInputsError) as caught:
        validate_inputs(contract, values)
    return caught.value.errors


def _fields(contract: ToolContract, values: Any) -> list[str]:
    """Return the field of every error of ``values``, in order."""
    return [error.field for error in _errors(contract, values)]


def test_defaults_are_filled_in_render_order() -> None:
    values = {"tags": ["wet"], "seed": 3, "shots": 5, "shape": "draw"}
    contract = _contract(label={"type": "string", "default": "A"})
    result = validate_inputs(contract, values)
    assert result == values | {"label": "A"}
    assert list(result) == ["shape", "shots", "seed", "label", "tags"]


def test_swing_report_defaults_are_filled_in_render_order() -> None:
    result = validate_inputs(swing_report_contract(), _REPORT)
    filled = {"package": "default", "swing": "swing", "club": "Driver"}
    assert result == _REPORT | filled
    assert list(result) == ["bundle", "out", "package", "checked", "swing", "club"]


def test_a_default_that_breaks_its_own_schema_is_an_error() -> None:
    contract = _contract(seed={"type": "integer", "default": "x"})
    assert _fields(contract, {"shots": 1, "shape": "draw"}) == ["seed"]


def test_neither_the_values_nor_the_contract_are_changed_or_aliased() -> None:
    contract = _contract()
    before = contract.model_dump(mode="json")
    values: dict[str, Any] = {"shots": 1, "shape": "draw", "wind": {"speed": 2.0}}
    first: Any = validate_inputs(contract, values)
    first["tags"].append("wet")
    first["wind"]["speed"] = 9.0
    assert values == {"shots": 1, "shape": "draw", "wind": {"speed": 2.0}}
    assert contract.model_dump(mode="json") == before
    assert validate_inputs(contract, values)["tags"] == ["dry"]


def test_an_unknown_input_is_refused_whatever_additional_properties_says() -> None:
    values = {"shots": 1, "shape": "draw", "ghost": 1}
    for allowed in (True, False):
        contract = _contract()
        contract.input_schema["additionalProperties"] = allowed
        (error,) = _errors(contract, values)
        assert error.field == "ghost"
        assert "not an input of this tool" in error.message


def test_every_example_error_is_reported_at_once_in_order() -> None:
    values = {"zeta": 1, "ghost": 1, "tags": ["wet", "icy"], "seed": "x"}
    values |= {"shape": "hook", "wind": {"speed": "fast"}, "label": 5}
    contract = _contract()
    contract.input_schema["maxProperties"] = 3
    expected = ["shape", "shots", "seed", "label", "tags", "wind", "ghost", "zeta", ""]
    assert _fields(contract, values) == expected
    messages = {error.field: error.message for error in _errors(contract, values)}
    assert "required" in messages["shots"]
    assert "'icy'" in messages["tags"]
    assert "'fast'" in messages["wind"]


def test_every_swing_report_error_is_reported_at_once_in_order() -> None:
    values = {"club": 7, "checked": ["ghost_item"], "package": "ghost", "extra": 0}
    expected = ["bundle", "out", "package", "checked", "club", "extra"]
    assert _fields(swing_report_contract(), values) == expected


def test_errors_of_one_field_are_sorted_and_truncated() -> None:
    contract = _contract(label={"type": "string", "pattern": "^a", "maxLength": 2})
    values = {"shots": 1, "shape": "draw", "label": "z" * 900}
    errors = _errors(contract, values)
    assert [error.field for error in errors] == ["label", "label"]
    assert [len(error.message) for error in errors] == [300, 300]
    broken = {"minimum": 5, "multipleOf": 2, "const": 6, "enum": [8], "type": "null"}
    contract = _contract(seed=broken)
    messages = [e.message for e in _errors(contract, values | {"label": "", "seed": 3})]
    assert len(messages) == len(broken)
    assert messages == sorted(messages)


@pytest.mark.parametrize("number", [float("nan"), float("inf")])
def test_a_number_json_cannot_hold_is_an_error_on_its_field(number: float) -> None:
    contract = _contract(shots={"type": "number", "multipleOf": 0.5})
    values = {"shots": number, "shape": "draw", "wind": {"speed": number}}
    assert _fields(contract, values) == ["shots", "wind"]


@pytest.mark.parametrize("values", [None, ["shots"], "shots", {1: "shots"}])
def test_values_must_be_a_mapping_with_string_keys(values: Any) -> None:
    with pytest.raises(TypeError, match="mapping|keys"):
        validate_inputs(_contract(), values)


def test_the_error_names_the_tool_and_fields_and_is_never_empty() -> None:
    with pytest.raises(InvalidToolInputsError, match=f"{_TOOL_ID}.*shape.*shots"):
        validate_inputs(_contract(), {})
    with pytest.raises(ValueError, match="at least one"):
        InvalidToolInputsError(_TOOL_ID, ())


def test_digest_is_the_sha256_of_the_canonical_json() -> None:
    text = '{"inputs":{"label":"\\u00e9","shots":2},"schema_version":1,'
    text += f'"tool_id":"{_TOOL_ID}"}}'
    expected = hashlib.sha256(text.encode("ascii")).hexdigest()
    contract = _contract()
    assert input_digest(contract, {"shots": 2, "label": "é"}) == expected
    assert input_digest(contract, {"label": "é", "shots": 2}) == expected


def test_digest_changes_with_the_inputs_the_tool_and_the_version() -> None:
    contract, inputs = _contract(), {"shots": 2, "label": "a"}
    digests = {
        input_digest(contract, inputs),
        input_digest(contract, inputs | {"shots": 3}),
        input_digest(contract, inputs | {"label": "b"}),
        input_digest(contract.model_copy(update={"tool_id": "other"}), inputs),
        input_digest(contract.model_copy(update={"schema_version": 2}), inputs),
    }
    assert len(digests) == 5


def test_digest_refuses_a_number_json_cannot_hold() -> None:
    with pytest.raises(ValueError, match="JSON"):
        input_digest(_contract(), {"face_sd": float("nan")})


def test_module_imports_without_jsonschema_and_loads_no_ui_or_server() -> None:
    code = (
        "import sys; sys.modules['jsonschema'] = None; "
        "import src.shared.python.tool_contract.inputs; "
        "assert 'PyQt6' not in sys.modules and 'fastapi' not in sys.modules"
    )
    command = [sys.executable, "-c", code]
    result = subprocess.run(
        command, cwd=_REPO_ROOT, capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr
