"""A route-facing contract must match the route that runs the tool (#17523).

PR #17524 pinned each contract against its own ``ui_hints`` and the tool-contract
listing route. Neither looks at the route the tool runs on, so a contract can
advertise a field the request refuses, or a bound the route never enforced, and
CI stays green. A contract claims a route by building its schema from an imported
API request model, so the claim comes from that ``build_strict_input_schema``
argument rather than a hand-kept table, and every claim is checked for:

* a POST route in the module naming the model, with that model as its body;
* no field the request lacks, none it requires left unoffered, only types it takes;
* no bound or choice list looser than the request's;
* defaults that pass the request's validation, per field and as one body;
* help text whose bounds the request really enforces.

The study runner flattens its nested request explicitly. Registered tools without
a runner are exercised through their HTTP validation route in test_registered_route_parity.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
from collections.abc import Mapping
from enum import Enum
from typing import Annotated, Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("jsonschema")

from fastapi.routing import APIRoute  # noqa: E402
from jsonschema import Draft202012Validator  # noqa: E402
from pydantic import BaseModel, TypeAdapter, ValidationError, model_validator  # noqa: E402

from src.api.routes import cross_engine_tool_contract as study  # noqa: E402
from src.api.routes.cross_engine import CrossEngineStudyRequest  # noqa: E402
from src.shared.python.tool_contract import ToolContract  # noqa: E402
from tests.unit.tool_contract.test_contract_route_parity import (  # noqa: E402
    _builders,
    _contract_modules,
    _flatten,
    _inline,
    _types,
)

pytestmark = pytest.mark.unit

#: Claims that front a route on main. A new claim joins every check by itself; this
#: pin only fails when one stops naming a route without anyone saying so.
PINNED_CLAIMS = frozenset({"actuator_controls", "force_overlays", "shot_tracer"})

#: How a bracketed help-text operator constrains the number after it.
_HELP_BOUND = {
    ">=": ("lower", True),
    ">": ("lower", False),
    "<=": ("upper", True),
    "<": ("upper", False),
}
_INTERVAL = re.compile(
    r"([\[\(])\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*([\]\)])"
)
_LIMIT = re.compile(r"[\[\(]\s*(>=|>|<=|<)\s*(-?\d+(?:\.\d+)?)\s*[\]\)]")
#: Keys whose absence, floor below or ceiling above makes a contract too loose.
_FLOORS, _CEILINGS = ("minItems", "minLength"), ("maxItems", "maxLength")


def _schema_arg(node: ast.AST) -> ast.Name | None:
    """Return the model name handed to ``build_strict_input_schema``, if any."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        return None
    if node.func.id != "build_strict_input_schema" or not node.args:
        return None
    return node.args[0] if isinstance(node.args[0], ast.Name) else None


def _source_model(module: Any) -> type[BaseModel] | None:
    """Return the request model the module hands ``build_strict_input_schema``.

    Only an imported model counts: one the module defines itself describes the page,
    so checking it against that module compares a model with itself. The whole module
    is searched because the call may sit in a helper rather than the builder.
    """
    try:
        tree = ast.parse(inspect.getsource(module))
    except (OSError, TypeError):
        return None
    for node in ast.walk(tree):
        arg = _schema_arg(node)
        value = getattr(module, arg.id, None) if arg else None
        if isinstance(value, type) and issubclass(value, BaseModel):
            if value.__module__ != module.__name__:
                return value
    return None


def _claims() -> dict[str, tuple[ToolContract, type[BaseModel]]]:
    """Return every contract that claims an API route, keyed by tool id."""
    # The flat study form uses study_request(), not build_strict_input_schema().
    found: dict[str, tuple[ToolContract, type[BaseModel]]] = {
        study.TOOL_ID: (study.perturbation_contract(), CrossEngineStudyRequest)
    }
    for module_name in _contract_modules():
        module = importlib.import_module(module_name)
        builders = _builders(module)
        model = _source_model(module) if len(builders) == 1 else None
        if model is None or not model.__module__.startswith("src.api."):
            continue
        contract = builders[0]()
        assert contract.tool_id not in found, f"duplicate claim {contract.tool_id!r}"
        found[contract.tool_id] = (contract, model)
    return found


_CLAIMS = _claims()
_CLAIM_IDS = sorted(_CLAIMS)


def _claim(tool_id: str) -> tuple[ToolContract, type[BaseModel]]:
    """Return the contract of ``tool_id`` and the request model it claims."""
    found = _CLAIMS.get(tool_id)
    if found is None:
        raise ValueError(f"{tool_id!r} claims no route")
    return found


def _route_module_name(tool_id: str, model: type[BaseModel]) -> str:
    """Return the module that must carry the route ``tool_id`` runs on."""
    if not tool_id.strip():
        raise ValueError("tool_id must not be blank")
    if model.__module__.startswith("src.api.routes."):
        return model.__module__
    return f"src.api.routes.{tool_id}"


def _body_model(route: APIRoute) -> Any:
    """Return the model ``route`` reads its body into, or ``None``."""
    params = getattr(route.dependant, "body_params", ()) or ()
    return params[0].field_info.annotation if params else None


def _fronting_routes(tool_id: str, model: type[BaseModel]) -> list[APIRoute]:
    """Return the POST routes of the claiming module whose body is exactly ``model``.

    Raises ``ModuleNotFoundError`` when that module is gone, ``AssertionError`` when
    it exposes no router.
    """
    name = _route_module_name(tool_id, model)
    router = getattr(importlib.import_module(name), "router", None)
    assert router is not None, f"{tool_id}: {name} exposes no router"
    return [
        route
        for route in router.routes
        if isinstance(route, APIRoute)
        and "POST" in (route.methods or ())
        and _body_model(route) is model
    ]


def _properties(schema: dict[str, Any]) -> dict[str, Any]:
    """Return ``schema``'s properties with every local ``$ref`` resolved."""
    return _inline(dict(schema.get("properties", {})), schema.get("$defs", {}))


def _required(schema: dict[str, Any]) -> frozenset[str]:
    """Return the names ``schema`` requires."""
    names = schema.get("required", [])
    return frozenset(names) if isinstance(names, list) else frozenset()


def _views(tool_id: str) -> tuple[dict, frozenset, dict, frozenset]:
    """Return the contract's then the request's properties and required names."""
    contract, model = _claim(tool_id)
    given, want = contract.input_schema, TypeAdapter(model).json_schema()
    fields, required = _properties(want), _required(want)
    if model is CrossEngineStudyRequest:
        config = fields.pop("config")
        nested = _properties(config)
        assert fields.keys().isdisjoint(nested), f"{tool_id}: ambiguous config field"
        fields.update(nested)
        required = (required - {"config"}) | _required(config)
    return _properties(given), _required(given), fields, required


def _field_faults(
    cprops: dict, creq: frozenset, mprops: dict, mreq: frozenset
) -> list[str]:
    """Return why these contract fields cannot drive the request's fields."""
    faults = [
        f"sends {n}, which the request has no field for"
        for n in sorted(set(cprops) - set(mprops))
    ]
    faults += [
        f"offers no control for {n}, which the request requires"
        for n in sorted(mreq - set(cprops))
    ]
    for name in sorted(set(cprops) & set(mprops)):
        ctypes = _types(cprops[name]) - {"enum"}
        mtypes = _types(mprops[name]) - {"enum"}
        if ctypes and mtypes and not ctypes <= mtypes:
            faults.append(
                f"{name}: sends {sorted(ctypes)}, request takes {sorted(mtypes)}"
            )
        if (name in creq) != (name in mreq):
            faults.append(
                f"{name}: required in the contract {name in creq}, request {name in mreq}"
            )
    return faults


def _bound(prop: Mapping[str, Any], side: str) -> tuple[float, bool] | None:
    """Return the ``(value, inclusive)`` bound ``prop`` carries on ``side``."""
    keys = (
        ("exclusiveMinimum", "minimum")
        if side == "lower"
        else ("exclusiveMaximum", "maximum")
    )
    for key, inclusive in ((keys[0], False), (keys[1], True)):
        value = prop.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return (float(value), inclusive)
    return None


def _looser(side: str, given: Any, allowed: Any) -> bool:
    """Return whether a bound of ``given`` admits values ``allowed`` refuses."""
    if allowed is None:
        return False
    if given is None:
        return True
    value, inclusive = given
    floor, on_floor = allowed
    outward = value < floor if side == "lower" else value > floor
    return outward or (value == floor and inclusive and not on_floor)


def _finite_choices(schema: Mapping | bool) -> list[Any] | None:
    """List candidates for a finite union, or None if a branch is unrestricted."""
    if isinstance(schema, bool):
        return None if schema else []
    if "const" in schema:
        return [schema["const"]]
    if "enum" in schema:
        return schema["enum"]
    if schema.get("type") == "null":
        return [None]
    for part in schema.get("allOf", []):
        choices = _finite_choices(part)
        if choices is not None:
            return choices  # The complete validator filters this upper bound.
    for key in ("anyOf", "oneOf"):
        if key in schema:
            values = []
            for branch in schema[key]:
                choices = _finite_choices(branch)
                if choices is None:
                    break
                values.extend(choices)
            else:
                return values
    return None


def _has_choices(schema: Mapping | bool) -> bool:
    if isinstance(schema, bool):
        return not schema
    if schema.keys() & {
        "const",
        "enum",
        "not",
        "contains",
        "prefixItems",
        "items",
        "oneOf",
    }:
        return True
    return any(
        _has_choices(part) for key in ("anyOf", "allOf") for part in schema.get(key, [])
    )


def _compatible_branch(given: Mapping, branch: Mapping | bool) -> bool:
    if isinstance(branch, bool):
        return branch
    kind = branch.get("type")
    if kind == "null":
        return False
    offered = given.get("type")
    if kind is None or offered is None:
        return True
    kinds = {kind} if isinstance(kind, str) else set(kind)
    return bool(kinds.intersection([offered] if isinstance(offered, str) else offered))


def _positions(schema: Mapping, index: int) -> Mapping | bool:
    prefix = schema.get("prefixItems", [])
    return prefix[index] if index < len(prefix) else schema.get("items", True)


def _choice_faults(
    name: str, offered: Mapping | bool, required: Mapping | bool
) -> list[str]:
    """Check a complete offered branch against a complete route alternative."""
    try:
        page, route = (json.dumps(s, sort_keys=True) for s in (offered, required))
    except (ValueError, RecursionError):
        return [f"{name}: cyclic or excessively deep schema"]
    if page == route or required is True or offered is False:
        return []
    # Type and bound checks live outside this finite-choice comparison.
    if not _has_choices(required):
        return []
    values = _finite_choices(offered)
    if values is not None:
        offers = Draft202012Validator(offered).is_valid
        accepts = Draft202012Validator(required).is_valid
        return [
            f"{name}{'[]' if isinstance(value, list) else ''}: offers {value!r}, which the request refuses"
            for value in values
            if offers(value) and not accepts(value)
        ]
    if _finite_choices(required) is not None:
        return [f"{name}: missing the request's choice restriction"]
    given = {} if offered is True else offered
    assert isinstance(given, Mapping) and isinstance(required, Mapping)
    for key in ("anyOf", "oneOf"):
        if key in given:
            return [
                fault
                for branch in given[key]
                for fault in _choice_faults(name, branch, required)
            ]
    return (
        _alternative_faults(name, given, required)
        + _exclusion_faults(name, given, required)
        + _array_faults(name, given, required)
    )


def _alternative_faults(name: str, given: Mapping, required: Mapping) -> list[str]:
    faults: list[str] = []
    for key in ("anyOf", "oneOf"):
        if key in required:
            # Never merge items from different array alternatives. A mixed
            # array must be accepted as a whole by a single route branch.
            branches = [b for b in required[key] if _compatible_branch(given, b)]
            failures = [_choice_faults(name, given, branch) for branch in branches]
            if not failures:
                faults.append(f"{name}: no compatible route alternative")
            elif all(failures):
                faults.extend(fault for group in failures for fault in group)
            elif key == "oneOf" and failures.count([]) > 1:
                faults.append(f"{name}: overlapping route alternatives")
            elif (
                key == "oneOf"
                and Draft202012Validator(given).is_valid([])
                and not Draft202012Validator(required).is_valid([])
            ):
                faults.append(f"{name}[]: request refuses the empty array")
    for part in required.get("allOf", []):
        faults.extend(_choice_faults(name, given, part))
    return faults


def _exclusion_faults(name: str, given: Mapping, required: Mapping) -> list[str]:
    faults: list[str] = []
    if "not" in required:
        # Exclusions reverse the subset relation. Every value excluded by
        # the request must also be excluded by the page.
        excluded = _finite_choices(required["not"])
        if excluded is None:
            if json.dumps(given.get("not"), sort_keys=True) != json.dumps(
                required["not"], sort_keys=True
            ):
                faults.append(f"{name}: cannot verify request exclusion")
        else:
            accepts = Draft202012Validator(given).is_valid
            denied = Draft202012Validator(required["not"]).is_valid
            faults.extend(
                f"{name}: offers excluded {v!r}"
                for v in excluded
                if denied(v) and accepts(v)
            )
    return faults


def _array_faults(name: str, given: Mapping, required: Mapping) -> list[str]:
    faults: list[str] = []
    if "contains" in required:
        if "contains" not in given:
            faults.append(f"{name}[]: missing the request's contains constraint")
        else:
            faults.extend(
                _choice_faults(f"{name}[]", given["contains"], required["contains"])
            )
            if given.get("minContains", 1) < required.get("minContains", 1):
                faults.append(f"{name}[]: weaker minContains")
            if "maxContains" in required:
                if given.get("maxContains", float("inf")) > required["maxContains"]:
                    faults.append(f"{name}[]: weaker maxContains")
                faults.extend(
                    _choice_faults(f"{name}[]", required["contains"], given["contains"])
                )
    if "items" in required or "prefixItems" in required:
        width = max(len(s.get("prefixItems", [])) for s in (given, required))
        for index in range(min(width + 1, given.get("maxItems", width + 1))):
            faults.extend(
                _choice_faults(
                    f"{name}[]", _positions(given, index), _positions(required, index)
                )
            )
    return faults


def _constraint_faults(name: str, cprop: Mapping, mprop: Mapping) -> list[str]:
    """Return where this contract property lets through what the request refuses.

    Both sides merge their first non-null branch first, since a nullable list keeps
    ``maxItems`` inside that branch rather than on top.
    """
    faults = _choice_faults(name, cprop, mprop)
    try:
        cprop, mprop = _flatten(cprop), _flatten(mprop)
    except RecursionError:
        return faults or [f"{name}: cyclic or excessively deep schema"]
    faults += [
        f"{name}: its {side} bound {_bound(cprop, side)} is looser than the request's {bound}"
        for side in ("lower", "upper")
        if (bound := _bound(mprop, side)) and _looser(side, _bound(cprop, side), bound)
    ]
    for key in _FLOORS + _CEILINGS:
        want, got = mprop.get(key), cprop.get(key)
        if not isinstance(want, int | float):
            continue
        if got is None or (got < want if key in _FLOORS else got > want):
            faults.append(f"{name}: its {key} {got} misses the request's {want}")
    return faults


def _help_faults(name: str, text: str, mprop: Mapping[str, Any]) -> list[str]:
    """Return the bounds ``text`` promises that the request does not enforce.

    Only a bracketed bound counts, so ``[m/s]`` and a parenthesis holding no number
    never read as one.
    """
    mprop = _flatten(mprop)
    spans = _INTERVAL.findall(text)
    promised = [("lower", opened == "[", float(low)) for opened, low, _, _ in spans]
    promised += [("upper", closed == "]", float(high)) for _, _, high, closed in spans]
    limits = [(*_HELP_BOUND[op], float(val)) for op, val in _LIMIT.findall(text)]
    faults = []
    for side, inclusive, value in promised + limits:
        allowed = _bound(mprop, side)
        if allowed is None:
            faults.append(
                f"{name}: help caps the {side} at {value}, the request does not"
            )
        elif allowed != (value, inclusive):
            words = ", ".join(
                f"{val} {'incl' if inc else 'excl'}usive"
                for val, inc in ((value, inclusive), allowed)
            )
            faults.append(
                f"{name}: {side} bound, help asks for {words} (request second)"
            )
    return faults


def _first_error(exc: ValidationError) -> str:
    """Return the leading line of a validation error, without its indented body."""
    keep = [line.strip() for line in str(exc).splitlines() if not line.startswith("  ")]
    return keep[0] if keep else type(exc).__name__


def _field_adapter(field: Any) -> TypeAdapter:
    """Return an adapter applying the field's constraints, not only its type.

    The bare annotation would ignore ``gt``/``le``/``max_length``, so a default out
    of range would read as fine until the whole request was built.
    """
    if field.metadata:
        return TypeAdapter(Annotated[(field.annotation, *field.metadata)])
    return TypeAdapter(field.annotation)


def _default_faults(model: type[BaseModel], cprops: dict, mreq: frozenset) -> list[str]:
    """Return the documented defaults the request's own validation refuses."""
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise TypeError("model must be a request model")
    given = {
        name: prop["default"] for name, prop in cprops.items() if "default" in prop
    }
    faults = []
    for name, value in sorted(given.items()):
        field = model.model_fields.get(name)
        if field is None:
            continue
        try:
            _field_adapter(field).validate_python(value)
        except ValidationError as exc:
            faults.append(
                f"{name}: its default {value!r} is refused ({_first_error(exc)})"
            )
    if mreq <= set(given):
        try:
            model.model_validate(given)
        except ValidationError as exc:
            faults.append(
                f"the defaults are refused as one request ({_first_error(exc)})"
            )
    return faults


def test_claims_are_found_and_none_went_silent() -> None:
    """The gate has work to do, and no pinned claim disappeared from under it."""
    assert _CLAIM_IDS, "no contract claims a backend route, so this guard tests nothing"
    lost = sorted(PINNED_CLAIMS - set(_CLAIM_IDS))
    assert lost == [], f"contracts stopped claiming a route: {lost}"


@pytest.mark.parametrize("tool_id", _CLAIM_IDS)
def test_every_claim_fronts_a_real_route(tool_id: str) -> None:
    """The request model the contract names is a live POST body."""
    _, model = _claim(tool_id)
    assert _fronting_routes(tool_id, model), (
        f"{tool_id}: {_route_module_name(tool_id, model)} has no POST body of "
        f"{model.__name__}, so nothing runs what this contract submits"
    )


@pytest.mark.parametrize("tool_id", _CLAIM_IDS)
def test_claim_fields_match_the_request_model(tool_id: str) -> None:
    faults = _field_faults(*_views(tool_id))
    assert faults == [], f"{tool_id}: {faults[0]}"


@pytest.mark.parametrize("tool_id", _CLAIM_IDS)
def test_claim_bounds_are_not_looser_than_the_request(tool_id: str) -> None:
    cprops, _, mprops, _ = _views(tool_id)
    faults = [
        fault
        for name in sorted(set(cprops) & set(mprops))
        for fault in _constraint_faults(name, cprops[name], mprops[name])
    ]
    assert faults == [], f"{tool_id}: {faults[0]}"


@pytest.mark.parametrize("tool_id", _CLAIM_IDS)
def test_claim_defaults_pass_request_validation(tool_id: str) -> None:
    contract, model = _claim(tool_id)
    _, _, _, mreq = _views(tool_id)
    props = _properties(contract.input_schema)
    if model is CrossEngineStudyRequest:
        defaults = {n: p["default"] for n, p in props.items() if "default" in p}
        body = study.study_request(defaults)
        assert model.model_validate(body).model_dump() == body, tool_id
        return
    faults = _default_faults(model, props, mreq)
    assert faults == [], f"{contract.tool_id}: {faults[0]}"


@pytest.mark.parametrize("tool_id", _CLAIM_IDS)
def test_claim_help_bounds_are_enforced_by_the_request(tool_id: str) -> None:
    contract, _ = _claim(tool_id)
    _, _, mprops, _ = _views(tool_id)
    faults = [
        fault
        for name, hint in sorted(contract.ui_hints.fields.items())
        if hint.help and name in mprops
        for fault in _help_faults(name, hint.help, mprops[name])
    ]
    assert faults == [], f"{contract.tool_id}: {faults[0]}"


def _prop(kind: str, **want: Any) -> dict:
    """Return a property schema of ``kind`` carrying ``want`` as extra keys."""
    return {"type": kind, **want}


def _nullable(inner: dict) -> dict:
    """Return the ``anyOf`` shape pydantic writes for ``field | None``."""
    return {"anyOf": [_prop("null"), inner]}


_SCALAR = _prop("string", enum=["a"])
_BOTH_AB = _prop("string", enum=["a", "b"])


@pytest.mark.parametrize(
    ("cprop", "mprop", "caught"),
    [
        (_prop("number"), _prop("number", maximum=100.0), True),
        (_prop("number", minimum=0.0), _prop("number", exclusiveMinimum=0.0), True),
        (_prop("number", maximum=5.0), _prop("number", maximum=1.0), True),
        (_prop("array", items=_prop("string")), _prop("array", minItems=1), True),
        (_prop("array", maxItems=9), _prop("array", maxItems=3), True),
        (_prop("string", enum=["a", "z"]), _BOTH_AB, True),
        (_nullable(_prop("array")), _prop("array", maxItems=2), True),
        (_prop("number", minimum=0.0), _prop("number"), False),
        (_prop("number", exclusiveMinimum=0.0), _prop("number", minimum=0.0), False),
        (_prop("array", minItems=2), _prop("array", minItems=1), False),
        (_SCALAR, _BOTH_AB, False),
        (_nullable(_prop("array", maxItems=2)), _prop("array", maxItems=9), False),
    ],
)
def test_only_a_looser_bound_is_caught(cprop: dict, mprop: dict, caught: bool) -> None:
    assert bool(_constraint_faults("f", cprop, mprop)) is caught, f"{cprop} vs {mprop}"


@pytest.mark.parametrize(
    ("offered", "required", "reject"),
    [
        (_prop("string"), _BOTH_AB, True),
        (_BOTH_AB, _prop("string", const="a"), True),
        (_prop("string", const="z"), _BOTH_AB, True),
        ({"enum": [True]}, {"enum": [1]}, True),
        (_prop("string", const="a"), _BOTH_AB, False),
        (_SCALAR, _prop("string", const="a"), False),
        (_BOTH_AB, _prop("string"), False),
    ],
)
@pytest.mark.parametrize("as_items", [False, True], ids=["scalar", "array"])
def test_route_choices_survive_nullable_wrappers(
    offered: dict, required: dict, reject: bool, as_items: bool
) -> None:
    """Losing a finite choice list must fail even when the default remains valid."""
    if as_items:
        offered = _prop("array", items=offered)
        required = _prop("array", items=required)
    faults = _constraint_faults("mode", _nullable(offered), _nullable(required))
    if reject:
        path = "mode[]" if as_items else "mode"
        assert faults and path in faults[0], faults
    else:
        assert faults == []


@pytest.mark.parametrize("as_items", [False, True], ids=["scalar", "array"])
@pytest.mark.parametrize(
    ("later", "reject"),
    [
        (_prop("string", const="b"), False),
        (_prop("string", const="z"), True),
        (_prop("string"), True),
    ],
)
def test_every_union_branch_must_respect_route_choices(
    later: dict, reject: bool, as_items: bool
) -> None:
    """A valid first literal must not hide later choices in a nullable union."""
    offered = {"anyOf": [_SCALAR, later, _prop("null")]}
    required = _nullable(_BOTH_AB)
    if as_items:
        offered = _prop("array", items=offered)
        required = _prop("array", items=required)
    faults = _constraint_faults("mode", offered, required)
    assert bool(faults) is reject, faults
    if reject:
        assert faults[0].startswith("mode[]:" if as_items else "mode:")


@pytest.mark.parametrize(
    ("later", "reject"),
    [
        (_prop("array", items=_BOTH_AB), False),
        (_prop("array", items=_prop("string", const="z")), True),
        (_prop("array"), True),
        ({"type": ["array", "null"]}, True),
        ({}, True),
    ],
)
def test_array_alternatives_keep_their_item_choices(later: dict, reject: bool) -> None:
    """Check the item choices in every array branch on both sides."""
    first = _prop("array", items=_SCALAR)
    alternatives = _nullable({"anyOf": [first, later]})
    groups = _nullable(_prop("array", items=_BOTH_AB))
    faults = _constraint_faults("groups", alternatives, groups)
    assert bool(faults) is reject, faults
    if reject:
        assert faults[0].startswith("groups[]:")
    else:
        assert not _constraint_faults("groups", groups, alternatives)


@pytest.mark.parametrize(
    ("offered", "reject"),
    [
        ({"const": ["a", "z"]}, True),
        ({"enum": [["a"], ["z"]]}, True),
        (_prop("array", const=["a", "b"]), False),
        (_prop("array", enum=[[], ["b"]]), False),
        (_prop("array", enum=[["a"], ["z"]], items=_SCALAR), False),
    ],
)
def test_literal_arrays_respect_item_choices(offered: dict, reject: bool) -> None:
    """A list of fixed arrays offers only the items in its valid alternatives."""
    route = _nullable(_prop("array", items=_BOTH_AB))
    faults = _constraint_faults("groups", _nullable(offered), route)
    assert bool(faults) is reject, faults
    if reject:
        assert faults[0].startswith("groups[]:") and "'z'" in faults[0]


def test_unrestricted_route_branch_allows_an_unrestricted_page() -> None:
    route = {"anyOf": [_SCALAR, _prop("string")]}
    assert not _constraint_faults("mode", _prop("string"), route)


def test_forbidding_all_items_does_not_widen_choices() -> None:
    empty = _prop("array", items=False)
    assert not _constraint_faults("groups", empty, _prop("array", items=_SCALAR))


def test_a_nullable_choice_cannot_drive_a_nonnullable_route() -> None:
    assert _constraint_faults("mode", _nullable(_SCALAR), _BOTH_AB)
    assert not _constraint_faults("mode", _SCALAR, _nullable(_BOTH_AB))


@pytest.mark.parametrize("offered", [_prop("array"), _prop("array", items=True)])
def test_unrestricted_items_do_not_hide_a_choice_list(offered: dict) -> None:
    faults = _constraint_faults("groups", offered, _prop("array", items=_SCALAR))
    assert faults and "groups[]" in faults[0]


@pytest.mark.parametrize(
    ("cprops", "creq", "mprops", "mreq", "needle"),
    [
        ({"gone": _SCALAR}, frozenset(), {"kept": _SCALAR}, frozenset(), "gone"),
        ({}, frozenset(), {"need": _SCALAR}, frozenset({"need"}), "need"),
        ({"n": _SCALAR}, frozenset(), {"n": _prop("number")}, frozenset(), "n"),
        ({"n": _SCALAR}, frozenset({"n"}), {"n": _SCALAR}, frozenset(), "n"),
        ({"n": _SCALAR}, frozenset(), {"n": _SCALAR}, frozenset(), ""),
    ],
)
def test_a_field_the_request_cannot_take_is_caught(
    cprops: dict, creq: frozenset, mprops: dict, mreq: frozenset, needle: str
) -> None:
    faults = _field_faults(cprops, creq, mprops, mreq)
    if needle:
        assert faults and needle in faults[0], f"{cprops} vs {mprops} read as fine"
    else:
        assert faults == [], f"{cprops} vs {mprops} read as broken"


@pytest.mark.parametrize(
    ("text", "mprop", "expected"),
    [
        ("Scale (0, 1.0]", _prop("number", exclusiveMinimum=0.0, maximum=1.0), ""),
        ("Index of the actuator (>= 0).", _prop("integer", minimum=0), ""),
        ("Arrow length (> 0).", _prop("number", exclusiveMinimum=0.0), ""),
        ("Ball speed [m/s]", _prop("number", exclusiveMinimum=0.0), ""),
        ("Needed by body_weight (the body weight).", _prop("number"), ""),
        ("Index of the actuator (>= 0).", _prop("integer"), "does not"),
        ("Index of the actuator (>= 0).", _prop("integer", minimum=1), "1.0"),
        ("Arrow length (> 0).", _prop("number", minimum=0.0), "exclusive"),
    ],
)
def test_help_bounds_are_read(text: str, mprop: dict, expected: str) -> None:
    faults = _help_faults("f", text, mprop)
    if expected:
        assert faults and expected in faults[0], f"{text!r} vs {mprop} read as fine"
    else:
        assert faults == [], f"{text!r} read as a promise the route breaks"


def test_a_refused_default_is_named_not_skipped() -> None:
    """A default is checked against its field's constraints, then as one body."""

    class Choice(Enum):
        A = "a"

    class Window(BaseModel):
        which: Choice = Choice.A
        seconds: float = 10.0
        step: float = 0.01

        @model_validator(mode="after")
        def _step_below_window(self) -> Window:
            if self.step >= self.seconds:
                raise ValueError("step must be below the window")
            return self

    wrong = _default_faults(Window, {"which": {"default": "z"}}, frozenset())
    assert wrong and "which" in wrong[0], wrong
    apart = {"seconds": {"default": 10.0}, "step": {"default": 0.01}}
    assert _default_faults(Window, apart, frozenset()) == []
    together = {"seconds": {"default": 1.0}, "step": {"default": 2.0}}
    caught = _default_faults(Window, together, frozenset())
    assert caught and "one request" in caught[0], caught


def test_the_gate_refuses_inputs_it_cannot_check() -> None:
    """Each helper fails closed rather than reading an unusable claim as clean."""
    with pytest.raises(ValueError, match="blank"):
        _route_module_name("  ", ToolContract)
    with pytest.raises(TypeError, match="request model"):
        _default_faults(dict, {}, frozenset())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="claims no route"):
        _claim("no_such_tool")


def test_report_every_refused_choice() -> None:
    faults = _choice_faults("mode", {"enum": ["z", "a", "y"]}, _SCALAR)
    assert len(faults) == 2 and "'z'" in faults[0] and "'y'" in faults[1]


@pytest.mark.parametrize("union", ["anyOf", "oneOf"])
def test_each_array_must_fit_one_route_branch(union: str) -> None:
    a, b = (_prop("array", items={"const": v}) for v in "ab")
    route = {union: [a, b]}
    for page in (_prop("array", items=_BOTH_AB), {"const": ["a", "b"]}):
        assert _choice_faults("groups", page, route)[0].startswith("groups[]:")
    assert not _choice_faults("groups", {"enum": [["a"], ["b"]]}, route)


@pytest.mark.parametrize(
    ("page", "route", "reject"),
    [
        (_BOTH_AB, {"oneOf": [_SCALAR, {"const": "z"}]}, True),
        (_BOTH_AB, {"allOf": [_BOTH_AB, {"not": _SCALAR}]}, True),
        ({"allOf": [_BOTH_AB, {"not": _SCALAR}]}, {"const": "b"}, False),
        (_BOTH_AB, {"not": _SCALAR}, True),
        (_prop("array", items=_BOTH_AB), {"prefixItems": [_SCALAR]}, True),
        (_prop("array", prefixItems=[_BOTH_AB], items=False), {"items": _SCALAR}, True),
        (_prop("array", items=_BOTH_AB), {"contains": _SCALAR}, True),
        ({"const": ["b"]}, {"contains": _SCALAR}, True),
        ({"const": ["b", "a"]}, {"contains": _SCALAR}, False),
        (_prop("array", items=_BOTH_AB), {"allOf": [{"items": _SCALAR}]}, True),
        (_prop("array", items=_SCALAR), {"items": {"not": _SCALAR}}, True),
    ],
)
def test_composed_choices(page: dict, route: dict, reject: bool) -> None:
    assert bool(_constraint_faults("mode", page, route)) is reject


@pytest.mark.parametrize("keyword", ["items", "anyOf"])
def test_cyclic_choice_schema_is_reported(keyword: str) -> None:
    cycle: dict[str, Any] = {}
    cycle[keyword] = cycle if keyword == "items" else [cycle]
    assert "cyclic" in _constraint_faults("mode", cycle, cycle)[0]


@pytest.mark.parametrize(
    ("page", "route"),
    [
        (
            _prop("array", items=_BOTH_AB),
            {"anyOf": [_prop("string"), _prop("array", items=_SCALAR)]},
        ),
        (_prop("string", **{"not": {"const": "b"}}), {"not": _SCALAR}),
        (_prop("array", contains=_SCALAR), {"contains": _SCALAR, "minContains": 2}),
        (
            _prop("array", items=_SCALAR),
            {"oneOf": [_prop("array", items=_SCALAR), _prop("array", items=_BOTH_AB)]},
        ),
        (_prop("array", items=_BOTH_AB), _prop("array", items={"allOf": [_SCALAR]})),
    ],
)
def test_incompatible_branches_cannot_erase_restrictions(
    page: dict, route: dict
) -> None:
    assert _constraint_faults("groups", page, route)
