"""Every headless tool page must be able to submit its own controls (#17523).

``ui_hints`` drive the form whose values the contract's input schema checks. This
module checks the match repo-wide, so a new tool cannot ship controls its own
schema would refuse:

* every contract module on disk exposes exactly one contract builder, so no
  contract escapes this check;
* every contract belongs to a launcher tile and no two share a tool id;
* every control kind can carry the value its property schema declares
  (a ``text`` control over a mapping field makes the input unsubmittable);
* every select has options, and what an untouched list select sends is accepted;
* a representative value of every control is accepted by that property schema;
* every contract the tool-contract route serves equals the one its builder
  returns.

Nothing here calls the route a tool runs on. A contract whose route ignores an
input, or returns an empty result, still passes and needs its own test.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("jsonschema")
pytest.importorskip("fastapi")

from jsonschema import Draft202012Validator  # noqa: E402

from src.shared.python.tool_contract import (  # noqa: E402
    ControlKind,
    ToolContract,
    ToolContractRegistry,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: JSON Schema ``type`` values each control kind can submit. ``select`` also
#: covers a multi-choice list, whose ``array`` items carry the ``enum``.
_CONTROL_TYPES: Mapping[ControlKind, frozenset[str]] = {
    "number": frozenset({"number", "integer"}),
    "slider": frozenset({"number", "integer"}),
    "select": frozenset({"string", "array", "integer", "number"}),
    "toggle": frozenset({"boolean"}),
    "text": frozenset({"string"}),
    "file": frozenset({"string"}),
    "vector3": frozenset({"array"}),
}
#: The control the page draws for an input without a hint, by its type.
_DEFAULT_CONTROLS: Mapping[str, ControlKind] = {
    "boolean": "toggle",
    "integer": "number",
    "number": "number",
}
#: Names tried on an input with a ``pattern``. Add one for a new kind of file.
_FILE_NAMES = ("a.c3d", "a.csv", "a.json", "a.mot", "a.mp4", "a.npz", "a.xlsx")


def _contract_modules() -> tuple[str, ...]:
    """Return the dotted name of every module that can hold a tool contract."""
    paths = [
        *_REPO_ROOT.glob("src/tools/*/tool_contract.py"),
        *_REPO_ROOT.glob("src/api/routes/*_tool_contract.py"),
    ]
    return tuple(
        sorted(
            path.relative_to(_REPO_ROOT).with_suffix("").as_posix().replace("/", ".")
            for path in paths
        )
    )


def _builders(module: Any) -> tuple[Callable[[], ToolContract], ...]:
    """Return the zero-argument ``*_contract`` factories the module defines."""
    return tuple(
        obj
        for name, obj in inspect.getmembers(module, inspect.isfunction)
        if name.endswith("_contract")
        and obj.__module__ == module.__name__
        and not inspect.signature(obj).parameters
    )


def _contracts() -> dict[str, ToolContract]:
    """Return every contract on disk, keyed by tool id."""
    found: dict[str, ToolContract] = {}
    for module_name in _contract_modules():
        module = importlib.import_module(module_name)
        for builder in _builders(module):
            contract = builder()
            assert contract.tool_id not in found, f"duplicate {contract.tool_id!r}"
            found[contract.tool_id] = contract
    return found


_CONTRACTS = _contracts()
_TOOL_IDS = sorted(_CONTRACTS)


def _inline(node: Any, defs: Mapping[str, Any]) -> Any:
    """Return ``node`` with every local ``$ref`` replaced by what it names."""
    if isinstance(node, list):
        return [_inline(item, defs) for item in node]
    if not isinstance(node, dict):
        return node
    own = {key: value for key, value in node.items() if key != "$ref"}
    if "$ref" in node:
        own = {**defs[node["$ref"].removeprefix("#/$defs/")], **own}
    return {key: _inline(value, defs) for key, value in own.items()}


def _flatten(prop: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return ``prop`` with its first non-null ``anyOf`` branch merged in."""
    branches = prop.get("anyOf")
    if not isinstance(branches, list):
        return prop
    for branch in branches:
        if isinstance(branch, dict) and branch.get("type") != "null":
            shared = {key: value for key, value in prop.items() if key != "anyOf"}
            return _flatten({**shared, **branch})
    return prop


def _types(prop: Mapping[str, Any]) -> frozenset[str]:
    """Return every JSON Schema ``type`` the value of ``prop`` may take."""
    flat = _flatten(prop)
    kind = flat.get("type")
    if isinstance(kind, str):
        return frozenset({kind})
    if isinstance(kind, list):
        return frozenset(str(item) for item in kind)
    return frozenset({"enum"} if "enum" in flat else set())


def _candidates(flat: Mapping[str, Any]) -> list[Any]:
    """Return values a control of this property may send, most likely first."""
    if "const" in flat:
        return [flat["const"]]
    if enum := flat.get("enum"):
        return list(enum)
    kinds = _types(flat)
    if "array" in kinds:
        items = _candidates(_flatten(flat.get("items") or {"type": "number"}))
        size = max(1, int(flat.get("minItems", 1)))
        return [items[:size], *([value] * size for value in items)]
    if "boolean" in kinds:
        return [True, False]
    if kinds & {"number", "integer"}:
        low = flat.get("exclusiveMinimum")
        high = flat.get("exclusiveMaximum")
        numbers = [1, 0.5, 0]
        if "minimum" in flat:
            numbers.insert(0, flat["minimum"])
        if low is not None and high is not None:
            numbers.insert(0, (low + high) / 2)
        elif low is not None:
            numbers.insert(1, low + 1)
        if "maximum" in flat:
            numbers.append(flat["maximum"])
        return numbers
    text = "x" * int(flat.get("minLength", 1))
    return [text, "a", "", *(_FILE_NAMES if "pattern" in flat else ())]


def _sample(prop: Mapping[str, Any]) -> tuple[Any, list[str]]:
    """Return the first value ``prop`` accepts, else the first value's errors.

    ``null`` is never sampled: a control sends its widget value, so a nullable
    property must still accept a real one.
    """
    validator = _validator(prop)
    flat = _flatten(prop)
    candidates = _candidates(flat)
    if flat.get("default") is not None:
        candidates = [flat["default"], *candidates]
    refused: list[str] = []
    for value in candidates:
        errors = [error.message for error in validator.iter_errors(value)]
        if not errors:
            return value, []
        refused = refused or errors
    return candidates[0], refused


def _validator(prop: Mapping[str, Any]) -> Draft202012Validator:
    """Return a validator over the one property schema the route publishes."""
    schema = {**prop, "$schema": "https://json-schema.org/draft/2020-12/schema"}
    return Draft202012Validator(schema)


def test_contract_discovery_finds_every_module_and_does_not_drift() -> None:
    """Every contract module on disk contributes exactly one contract."""
    modules = _contract_modules()
    assert modules, "no tool contract module was discovered"
    for module_name in modules:
        builders = _builders(importlib.import_module(module_name))
        assert len(builders) == 1, f"{module_name} exposes {len(builders)} builders"
    assert len(_CONTRACTS) == len(modules)


def test_every_contract_is_a_launcher_tile_and_unique() -> None:
    """The registry refuses a non-tile or a second contract for one tool."""
    registry = ToolContractRegistry(_CONTRACTS.values())
    assert {contract.tool_id for contract in registry.contracts()} == set(_TOOL_IDS)


def _has_options(flat: Mapping[str, Any]) -> bool:
    """Return whether a select of this property has anything to choose."""
    items = flat.get("items")
    choice = _flatten(items) if isinstance(items, dict) else flat
    return bool(choice.get("enum")) or "const" in choice


def _fault(control: ControlKind | None, prop: Mapping[str, Any]) -> str | None:
    """Return why the page cannot submit ``prop`` through ``control``, if so."""
    flat = _flatten(prop)
    kinds = _types(prop)
    if control is None:
        fallback = _DEFAULT_CONTROLS.get(str(flat.get("type")), "text")
        control = "select" if _has_options(flat) else fallback
    if not kinds & (_CONTROL_TYPES[control] | {"enum"}):
        return f"a {control} control cannot send {sorted(kinds)}"
    if control == "select" and not _has_options(flat):
        return "a select without options"
    if control == "select" and "array" in kinds:
        # The page always sends a list select, as its default or as [].
        untouched = flat.get("default") or []
        if errors := list(_validator(prop).iter_errors(untouched)):
            return f"untouched, it sends {untouched}: {errors[0].message}"
    value, refused = _sample(prop)
    return f"{value!r} is refused: {refused}" if refused else None


@pytest.mark.parametrize("tool_id", _TOOL_IDS)
def test_every_control_can_submit_its_value(tool_id: str) -> None:
    """What each control sends passes the schema of its input."""
    contract = _CONTRACTS[tool_id]
    schema: dict[str, Any] = contract.input_schema
    properties = _inline(schema["properties"], schema.get("$defs", {}))
    hints = contract.ui_hints.fields
    faults = {
        name: fault
        for name, prop in properties.items()
        if (fault := _fault(hints[name].control if name in hints else None, prop))
    }
    assert faults == {}, f"{tool_id}: controls its own schema would refuse"


_CHOICE = {"type": "string", "enum": ["a", "b"]}


@pytest.mark.parametrize(
    ("control", "prop"),
    [
        ("text", {"anyOf": [{"type": "object"}, {"type": "null"}]}),
        ("text", {"type": "array", "items": _CHOICE}),
        ("select", {"type": "array", "items": {"type": "string"}, "default": ["a"]}),
        ("select", {"type": "array", "items": _CHOICE, "minItems": 1}),
        ("select", {"type": "string"}),
        ("file", {"type": "string", "pattern": r"\.unknown$"}),
        (None, {"type": "object"}),
    ],
)
def test_an_input_the_page_cannot_submit_is_caught(
    control: ControlKind | None, prop: dict[str, Any]
) -> None:
    assert _fault(control, prop)


@pytest.mark.parametrize(
    ("control", "prop"),
    [
        ("select", {"type": "number", "enum": [0.25, 1.0]}),
        ("select", {"$ref": "#/$defs/Choice"}),
        ("select", {"type": "array", "items": _CHOICE}),
        ("file", {"type": "string", "pattern": r"\.[cC]3[dD]$"}),
        ("vector3", {"type": "array", "items": {"type": "number"}, "minItems": 3}),
        (None, {"type": "boolean"}),
    ],
)
def test_an_input_the_page_can_submit_is_accepted(
    control: ControlKind | None, prop: dict[str, Any]
) -> None:
    assert _fault(control, _inline(prop, {"Choice": _CHOICE})) is None


def test_every_served_contract_equals_its_builder() -> None:
    """The route serves exactly the contract its module builds."""
    from src.api.routes import tool_contracts as route

    served = [row.tool_id for row in route.list_tool_contracts()]
    assert served, "the tool contract route serves nothing"
    drifted = [
        tool_id
        for tool_id in served
        if route.get_tool_contract(tool_id) != _CONTRACTS[tool_id]
    ]
    assert drifted == [], "served contracts drifted from their builders"
