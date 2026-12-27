"""Unit tests for shared DRY tool-contract builder helpers (#17252)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.shared.python.tool_contract import (
    ControlKind,
    InvalidToolInputsError,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
    ordered_fields,
    validate_inputs,
)

pytestmark = pytest.mark.unit


class _SampleInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    mode: str = "fast"
    count: int = Field(default=3, ge=1)
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)


def test_build_ui_hints_assigns_per_group_order_and_omits_none_unit() -> None:
    """Per-group ordering starts at 0 and ``unit=None`` is omitted."""
    groups = (("first", "First Group"), ("second", "Second Group"))
    fields: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
        ("mode", "select", "first", None, "Pick mode."),
        ("count", "number", "first", "shots", "Shot count."),
        ("origin", "vector3", "second", "m", "World origin."),
    )
    hints = build_ui_hints(groups, fields)
    assert [g.id for g in hints.groups] == ["first", "second"]
    assert hints.fields["mode"].order == 0
    assert hints.fields["mode"].unit is None
    assert hints.fields["count"].order == 1
    assert hints.fields["count"].unit == "shots"
    assert hints.fields["origin"].order == 0
    assert hints.fields["origin"].group == "second"


def test_build_ui_hints_fails_closed_on_unknown_group() -> None:
    """Unknown group references must raise ``ValidationError``."""
    with pytest.raises(ValidationError, match="unknown group"):
        build_ui_hints(
            (("known", "Known"),),
            (("mode", "select", "missing", None, "Bad group."),),
        )


def test_build_result_hints_constructs_typed_tuple() -> None:
    """Result specs convert cleanly to validated ``ResultHint`` tuples."""
    specs: tuple[tuple[str, str, ResultViewer, str], ...] = (
        ("chart", "application/json", "dispersion_chart", "Dispersion"),
        ("raw", "application/json", "download", "Raw JSON"),
    )
    results = build_result_hints(specs)
    assert len(results) == 2
    assert results[0].viewer == "dispersion_chart"
    assert results[1].kind == "raw"


def test_build_strict_input_schema_sets_defaults_titles_and_enums() -> None:
    """Schema sets ``additionalProperties=False``, list defaults, and enums."""
    schema = build_strict_input_schema(
        _SampleInputs,
        defaults=_SampleInputs(),
        enums={"mode": ("fast", "accurate")},
    )
    assert schema["additionalProperties"] is False
    props = schema["properties"]
    assert props["mode"]["title"] == "Mode"
    assert props["mode"]["default"] == "fast"
    assert props["mode"]["enum"] == ["fast", "accurate"]
    assert props["origin"]["default"] == [0.0, 0.0, 0.0]

    hints = build_ui_hints(
        (("g", "G"),),
        (
            ("mode", "select", "g", None, "Mode."),
            ("count", "number", "g", None, "Count."),
            ("origin", "vector3", "g", "m", "Origin."),
        ),
    )
    from src.shared.python.tool_contract import ToolContract

    contract = ToolContract(
        schema_version=1,
        tool_id="shot_pattern_analysis",
        title="Sample",
        input_schema=schema,
        ui_hints=hints,
        results=build_result_hints((("out", "application/json", "download", "Out"),)),
    )
    assert ordered_fields(contract) == ("mode", "count", "origin")


def test_build_strict_input_schema_fails_closed_on_unknown_enum_field() -> None:
    """Enum targeting a property absent from the schema must raise ``ValueError``."""
    with pytest.raises(ValueError, match="nonexistent"):
        build_strict_input_schema(_SampleInputs, enums={"nonexistent": ("a", "b")})


class _NullableAndNestedInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    opt: str | None = None
    pairs: tuple[tuple[float, float], ...] = ((1.0, 2.0), (3.0, 4.0))


def test_build_strict_input_schema_attaches_nullable_enum_inside_anyof() -> None:
    """Nullable string enums must live inside the string branch of ``anyOf``."""
    schema = build_strict_input_schema(
        _NullableAndNestedInputs,
        defaults=_NullableAndNestedInputs(),
        enums={"opt": ("a", "b")},
    )
    opt_prop = schema["properties"]["opt"]
    assert "enum" not in opt_prop
    string_branches = [b for b in opt_prop["anyOf"] if b.get("type") == "string"]
    assert string_branches == [{"type": "string", "enum": ["a", "b"]}]

    contract = ToolContract(
        schema_version=1,
        tool_id="shot_pattern_analysis",
        title="Nullable Enum Sample",
        input_schema=schema,
        ui_hints=build_ui_hints(
            (("g", "G"),),
            (
                ("opt", "select", "g", None, "Optional enum."),
                ("pairs", "text", "g", None, "Nested tuple default."),
            ),
        ),
        results=build_result_hints((("out", "application/json", "download", "Out"),)),
    )
    assert validate_inputs(contract, {})["opt"] is None
    assert validate_inputs(contract, {"opt": None})["opt"] is None
    assert validate_inputs(contract, {"opt": "a"})["opt"] == "a"
    with pytest.raises(InvalidToolInputsError, match="opt"):
        validate_inputs(contract, {"opt": "c"})


def test_build_strict_input_schema_converts_nested_tuple_defaults() -> None:
    """Nested tuple defaults convert recursively to JSON-serializable lists."""
    schema = build_strict_input_schema(
        _NullableAndNestedInputs,
        defaults=_NullableAndNestedInputs(),
    )
    assert schema["properties"]["pairs"]["default"] == [[1.0, 2.0], [3.0, 4.0]]
    contract = ToolContract(
        schema_version=1,
        tool_id="shot_pattern_analysis",
        title="Nested Tuple Sample",
        input_schema=schema,
        ui_hints=build_ui_hints(
            (("g", "G"),),
            (
                ("opt", "text", "g", None, "Optional."),
                ("pairs", "text", "g", None, "Nested tuple default."),
            ),
        ),
        results=build_result_hints((("out", "application/json", "download", "Out"),)),
    )
    assert validate_inputs(contract, {})["pairs"] == [[1.0, 2.0], [3.0, 4.0]]


def test_build_ui_hints_fails_closed_on_duplicate_group_ids() -> None:
    """Duplicate group IDs must raise ``ValidationError``."""
    with pytest.raises(ValidationError, match="duplicate group ids"):
        build_ui_hints(
            (("dup", "First"), ("dup", "Second")),
            (("mode", "select", "dup", None, "Dup group."),),
        )


def test_build_strict_input_schema_does_not_widen_mixed_union_enums() -> None:
    """Mixed unions (``str | int``, ``str | int | None``) must not bypass enum."""
    from jsonschema import Draft202012Validator

    class _MixedUnionInputs(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

        value: str | int = "a"
        maybe_value: str | int | None = None

    schema = build_strict_input_schema(
        _MixedUnionInputs,
        defaults=_MixedUnionInputs(),
        enums={"value": ("a", "b"), "maybe_value": ("a", "b")},
    )
    validator = Draft202012Validator(schema)
    assert validator.is_valid({"value": "a"}) is True
    assert validator.is_valid({"value": 42}) is False
    assert validator.is_valid({"maybe_value": 42}) is False
    assert validator.is_valid({"value": "z"}) is False
