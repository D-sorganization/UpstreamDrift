"""Unit tests for shared DRY tool-contract builder helpers (#17252)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
    ordered_fields,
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
        results=build_result_hints(
            (("out", "application/json", "download", "Out"),)
        ),
    )
    assert ordered_fields(contract) == ("mode", "count", "origin")


def test_build_strict_input_schema_fails_closed_on_unknown_enum_field() -> None:
    """Enum targeting a property absent from the schema must raise ``ValueError``."""
    with pytest.raises(ValueError, match="nonexistent"):
        build_strict_input_schema(_SampleInputs, enums={"nonexistent": ("a", "b")})
