"""Every headless tool contract must match its real backend route (#17523).

A contract is built from the request model of the route it drives, and its
``ui_hints`` drive the form that posts to that route. This module checks the
match repo-wide, so a new tool cannot ship a contract whose controls the route
would refuse:

* every contract module on disk exposes exactly one contract builder, so no
  contract escapes this check;
* every contract belongs to a launcher tile and no two share a tool id;
* every hinted control kind can carry the value its property schema declares
  (a ``text`` control over a mapping field makes the input unsubmittable);
* a representative value of every control is accepted by that property schema,
  which is the exact schema the route validates the posted body against;
* every contract the tool-contract route serves is byte-identical to the one
  its builder returns.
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
    "select": frozenset({"string", "array", "integer"}),
    "toggle": frozenset({"boolean"}),
    "text": frozenset({"string"}),
    "file": frozenset({"string"}),
    "vector3": frozenset({"array"}),
}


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
        items = flat.get("items") or {"type": "number"}
        return [[value] for value in _candidates(_flatten(items))]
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
    return [text, "a", ""]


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


@pytest.mark.parametrize("tool_id", _TOOL_IDS)
def test_every_control_kind_fits_its_property_type(tool_id: str) -> None:
    """A control's widget value must be the type its property declares."""
    contract = _CONTRACTS[tool_id]
    properties = contract.input_schema["properties"]
    mismatched = {
        name: (hint.control, sorted(_types(properties[name])))
        for name, hint in contract.ui_hints.fields.items()
        if not _types(properties[name]) & _CONTROL_TYPES[hint.control]
    }
    assert mismatched == {}, f"{tool_id}: control kinds its schema cannot accept"


@pytest.mark.parametrize("tool_id", _TOOL_IDS)
def test_every_control_can_submit_its_value(tool_id: str) -> None:
    """What each control sends passes the property schema the route validates."""
    contract = _CONTRACTS[tool_id]
    properties = contract.input_schema["properties"]
    refused = {}
    for name, hint in contract.ui_hints.fields.items():
        value, errors = _sample(properties[name])
        if errors:
            refused[name] = (hint.control, value, errors)
    assert refused == {}, f"{tool_id}: controls the route would refuse"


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
