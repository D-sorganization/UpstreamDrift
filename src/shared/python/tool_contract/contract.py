"""Strict models of the tool contract (Issue #17271 / Epic #17252).

A contract holds a tool's inputs as JSON Schema, hints for rendering them, and
the viewer for each result. Every inconsistency raises ``ValueError``
(Pydantic's ``ValidationError``) naming the offending tool or field.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StringConstraints,
    TypeAdapter,
    model_validator,
)

NonBlank = Annotated[str, StringConstraints(pattern=r"\S")]
ControlKind = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


def _duplicates(values: Iterable[str]) -> list[str]:
    return sorted(value for value, n in Counter(values).items() if n > 1)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GroupHint(_Strict):
    """A titled section of the tool page."""

    id: NonBlank
    title: NonBlank


class FieldHint(_Strict):
    """How to render one input; ``order`` is unique within its group."""

    control: ControlKind
    unit: NonBlank | None = None
    group: NonBlank | None = None
    order: int = Field(ge=0, strict=True)
    help: NonBlank | None = None


class UiHints(_Strict):
    """Groups in page order, and field hints keyed by input property name."""

    groups: tuple[GroupHint, ...] = ()
    fields: dict[str, FieldHint] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistent_groups(self) -> UiHints:
        group_ids = [group.id for group in self.groups]
        if repeated := _duplicates(group_ids):
            raise ValueError(f"duplicate group ids {repeated}")
        taken: dict[tuple[str | None, int], str] = {}
        for name, hint in self.fields.items():
            if hint.group is not None and hint.group not in group_ids:
                raise ValueError(f"field {name!r} names unknown group {hint.group!r}")
            other = taken.setdefault((hint.group, hint.order), name)
            if other != name:
                raise ValueError(
                    f"fields {other!r} and {name!r} in group {hint.group!r} "
                    f"both have order {hint.order}"
                )
        return self


class ResultHint(_Strict):
    """One result the tool produces and the shared viewer that shows it."""

    kind: NonBlank
    media_type: NonBlank
    viewer: ResultViewer
    title: NonBlank


_INPUT_SCHEMA_SHAPE: dict[str, JsonValue] = {
    "properties": {"type": {"const": "object"}, "properties": {"type": "object"}},
    "required": ["type", "properties"],
}


class ToolContract(_Strict):
    """Versioned description of one tool: inputs, UI hints and results."""

    schema_version: Literal[1]
    tool_id: NonBlank = Field(description="Launcher-manifest tile id")
    title: NonBlank
    input_schema: dict[str, JsonValue] = Field(json_schema_extra=_INPUT_SCHEMA_SHAPE)
    ui_hints: UiHints
    results: tuple[ResultHint, ...]

    @model_validator(mode="after")
    def _consistent_tool(self) -> ToolContract:
        tool = f"tool {self.tool_id!r}"
        if self.input_schema.get("type") != "object":
            raise ValueError(f"{tool}: input_schema type must be 'object'")
        properties = self.input_schema.get("properties")
        if not isinstance(properties, dict):
            raise ValueError(f"{tool}: input_schema 'properties' must be a mapping")
        required = self.input_schema.get("required", [])
        if not isinstance(required, list):
            raise ValueError(f"{tool}: input_schema 'required' must be a list")
        if absent := [name for name in required if name not in list(properties)]:
            raise ValueError(f"{tool}: required fields {absent} not in properties")
        if unknown := sorted(set(self.ui_hints.fields) - set(properties)):
            raise ValueError(f"{tool}: hints for unknown input fields {unknown}")
        if repeated := _duplicates(result.kind for result in self.results):
            raise ValueError(f"{tool}: duplicate result kinds {repeated}")
        return self


def ordered_fields(contract: ToolContract) -> tuple[str, ...]:
    """Return every input name in render order.

    Fields follow group order, then ``order``; ungrouped fields come after all
    groups. Inputs without a hint come last, by name, so none is ever hidden.
    """
    hints = contract.ui_hints
    rank: dict[str | None, int] = {g.id: i for i, g in enumerate(hints.groups)}
    rank[None] = len(rank)
    hinted = sorted(
        hints.fields.items(), key=lambda item: (rank[item[1].group], item[1].order)
    )
    names = [name for name, _ in hinted]
    properties: Any = contract.input_schema["properties"]
    return (*names, *sorted(set(properties) - set(names)))


def known_tile_ids() -> frozenset[str]:
    """Return the tile ids in ``launcher_manifest.json``, without registry tiles."""
    # Deferred: the models must stay importable without the launcher's loader.
    from src.config.launcher_manifest_loader import LauncherManifest

    return frozenset(LauncherManifest.load(include_provider_tiles=False).tile_ids)


def validate_against_manifest(
    contract: ToolContract, tile_ids: Collection[str] | None = None
) -> None:
    """Raise ``ValueError`` unless the tool is in ``tile_ids`` (default: manifest)."""
    known = known_tile_ids() if tile_ids is None else frozenset(tile_ids)
    if contract.tool_id not in known:
        raise ValueError(f"tool_id {contract.tool_id!r} is not a launcher tile id")


def _render(value: Any, indent: str = "") -> str:
    """Render sorted JSON, keeping containers of up to 110 columns on one line."""
    flat = json.dumps(value, sort_keys=True)
    if not isinstance(value, (dict, list)) or len(indent) + len(flat) <= 110:
        return flat
    inner = indent + "  "
    if isinstance(value, dict):
        rows = [f"{json.dumps(k)}: {_render(value[k], inner)}" for k in sorted(value)]
    else:
        rows = [_render(item, inner) for item in value]
    body = ",\n".join(inner + row for row in rows)
    return f"{flat[0]}\n{body}\n{indent}{flat[-1]}"


def build_ui_hints(
    groups: Sequence[tuple[str, str]],
    fields: Sequence[tuple[str, ControlKind, str, str | None, str]],
) -> UiHints:
    """Build validated ``UiHints`` with per-group 0-based field ordering.

    Raises:
        ValidationError: if groups are duplicate, fields reference an unknown
            group, or any field tuple fails ``FieldHint`` constraints.
    """
    group_hints = tuple(GroupHint(id=gid, title=title) for gid, title in groups)
    field_hints: dict[str, FieldHint] = {}
    orders: dict[str, int] = {}
    for name, control, group, unit, text in fields:
        order = orders.get(group, 0)
        orders[group] = order + 1
        field_hints[name] = FieldHint(
            control=control,
            group=group,
            order=order,
            unit=unit,
            help=text,
        )
    return UiHints(groups=group_hints, fields=field_hints)


def build_result_hints(
    results: Sequence[tuple[str, str, ResultViewer, str]],
) -> tuple[ResultHint, ...]:
    """Build a tuple of validated ``ResultHint`` models in display order."""
    return tuple(
        ResultHint(kind=kind, media_type=media_type, viewer=viewer, title=title)
        for kind, media_type, viewer, title in results
    )


def _to_json_default(value: Any) -> Any:
    """Recursively convert tuples into lists for JSON Schema compatibility."""
    if isinstance(value, tuple):
        return [_to_json_default(item) for item in value]
    if isinstance(value, list):
        return [_to_json_default(item) for item in value]
    if isinstance(value, dict):
        return {k: _to_json_default(v) for k, v in value.items()}
    return value


def _attach_enum(prop: dict[str, Any], values: Sequence[str]) -> None:
    """Attach ``enum`` inside the string branch only for strict ``str | None``.

    Mixed unions (e.g. ``str | int`` or ``str | int | None``) keep a top-level
    ``enum`` so non-string branches cannot bypass the restriction.
    """
    any_of = prop.get("anyOf")
    if (
        isinstance(any_of, list)
        and len(any_of) == 2
        and all(isinstance(branch, dict) for branch in any_of)
        and {branch.get("type") for branch in any_of} == {"string", "null"}
    ):
        for branch in any_of:
            if branch.get("type") == "string":
                branch["enum"] = list(values)
                return
    prop["enum"] = list(values)


def build_strict_input_schema(
    model_type: type[Any],
    *,
    defaults: Any | None = None,
    enums: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build a strict JSON Schema (``additionalProperties=False``) for a tool model.

    When ``defaults`` is given, populates each property's ``default`` (recursively
    converting tuples to lists for JSON Schema compatibility). Nullable string
    fields receive ``enum`` inside the string branch of ``anyOf``. Raises
    ``ValueError`` if any ``enums`` key is absent from ``properties``.
    """
    schema = TypeAdapter(model_type).json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    for name, prop in properties.items():
        prop["title"] = name.replace("_", " ").title()
        if defaults is not None:
            prop["default"] = _to_json_default(getattr(defaults, name))
    if enums:
        unknown = sorted(set(enums) - set(properties))
        if unknown:
            raise ValueError(
                f"enum target field(s) not in schema properties: {unknown}"
            )
        for name, values in enums.items():
            _attach_enum(properties[name], values)
    return schema


def render_tool_contract_schema() -> str:
    """Return the exact text of ``schemas/tool-contract-v1.json``."""
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://upstreamdrift.dev/schemas/tool-contract-v1.json",
        **ToolContract.model_json_schema(),
    }
    return _render(schema) + "\n"
