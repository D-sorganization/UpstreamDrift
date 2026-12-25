"""Validation of contract-shaped input values (Issue #17328 / Epic #17252).

Headless: nothing here runs a tool or touches a file. ``jsonschema`` is a
development dependency, so it is imported only when values are validated.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Collection, Iterable, Iterator, Mapping
from typing import Any

from pydantic import JsonValue

from .contract import NonBlank, ToolContract, _Strict, ordered_fields

_MESSAGE_LIMIT = 300


class InputError(_Strict):
    """One refused input; ``field`` is ``""`` for the inputs as a whole."""

    field: str
    message: NonBlank


class InvalidToolInputsError(ValueError):
    """The inputs of a tool break its contract; ``errors`` holds every reason."""

    def __init__(self, tool_id: str, errors: Iterable[InputError]) -> None:
        self.errors: tuple[InputError, ...] = tuple(errors)
        if not self.errors:
            raise ValueError("InvalidToolInputsError needs at least one error")
        names = dict.fromkeys(e.field or "(all inputs)" for e in self.errors)
        super().__init__(f"tool {tool_id!r}: invalid inputs: {', '.join(names)}")


def _is_json(value: JsonValue) -> bool:
    """Return whether every number in ``value`` is finite, as JSON requires."""
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def _schema_errors(
    schema: Mapping[str, Any], values: dict[str, JsonValue], given: Collection[str]
) -> Iterator[tuple[str, str]]:
    """Yield the field and message of every violation of ``schema``.

    An input in ``given`` is never reported as missing.
    """
    # Deferred: the production image may not have jsonschema.
    from jsonschema import Draft202012Validator

    for error in Draft202012Validator(schema).iter_errors(values):
        if error.absolute_path:
            yield str(error.absolute_path[0]), error.message
        elif error.validator == "required":
            for name in error.validator_value:
                if name not in given:
                    yield name, f"{name!r} is a required input"
        else:
            yield "", error.message


def validate_inputs(
    contract: ToolContract, values: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Return ``values`` with defaults filled in, in render order.

    Postconditions: the result satisfies the contract's input schema, holds no
    other input, and shares no data with ``values`` or ``contract``, neither
    of which is changed.

    Raises:
        TypeError: ``values`` is not a mapping with string keys.
        InvalidToolInputsError: listing every error by field in render order,
            then unknown inputs by name, then errors of the inputs as a whole.
        ImportError: ``jsonschema`` is not installed.
    """
    if not isinstance(values, Mapping):
        raise TypeError(f"values must be a mapping, not {type(values).__name__}")
    if odd := [key for key in values if not isinstance(key, str)]:
        raise TypeError(f"values must have string keys, not {odd}")
    names = ordered_fields(contract)
    properties: Any = contract.input_schema["properties"]
    defaults = {
        name: prop["default"]
        for name, prop in properties.items()
        if isinstance(prop, dict) and "default" in prop
    }
    merged = {**defaults, **values}
    result = {name: copy.deepcopy(merged[name]) for name in names if name in merged}
    finite = {name: value for name, value in result.items() if _is_json(value)}
    # A set: a schema can refuse one value for the same reason twice.
    found = {(name, "not an input of this tool") for name in set(values) - set(names)}
    found |= {(name, "numbers must be finite") for name in set(result) - set(finite)}
    found |= set(_schema_errors(contract.input_schema, finite, result))
    if found:
        rank = {name: place for place, name in enumerate(names)}
        ordered = sorted(
            found, key=lambda e: (e[0] == "", rank.get(e[0], len(rank)), *e)
        )
        raise InvalidToolInputsError(
            contract.tool_id,
            [InputError(field=f, message=m[:_MESSAGE_LIMIT]) for f, m in ordered],
        )
    return result


def input_digest(contract: ToolContract, inputs: Mapping[str, JsonValue]) -> str:
    """Return the hex SHA-256 that identifies ``inputs`` of this contract.

    ``inputs`` are the ones ``validate_inputs`` returned; key order does not
    matter.

    Raises:
        ValueError: a number is not finite, so JSON cannot hold it.
    """
    payload = {
        "tool_id": contract.tool_id,
        "schema_version": contract.schema_version,
        "inputs": dict(inputs),
    }
    text = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("ascii")).hexdigest()
