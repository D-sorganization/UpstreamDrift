"""Load the committed JSON schemas and apply them fail-closed.

References between schemas resolve to the committed files only, never to the
network.
"""

from __future__ import annotations

import copy
import json
import re
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from src.shared.python.data_io.path_utils import get_repo_root
from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import (
    json_pointer,
    non_finite_pointer,
)

if TYPE_CHECKING:
    from referencing import Registry

__all__ = ["SCHEMA_BASE_URI", "load_schema", "schemas_dir", "validate_document"]

SCHEMA_BASE_URI: Final = "https://upstreamdrift.dev/schemas/"
#: Schemas that may refer to each other.
_FAMILY_GLOB: Final = "prediction-*.json"
_SCHEMA_NAME: Final = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")


def schemas_dir() -> Path:
    """Return the repository directory that holds the committed schemas."""
    return get_repo_root() / "schemas"


@cache
def _read_schema(name: str) -> dict[str, Any]:
    # The pattern has no separators, so a name cannot leave the directory.
    if not _SCHEMA_NAME.fullmatch(name):
        raise ContractError(f"invalid schema name {name!r}")
    path = schemas_dir() / f"{name}.json"
    try:
        schema: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ContractError(f"unknown schema {name!r}: no {path}") from exc
    except json.JSONDecodeError as exc:
        raise ContractError(f"schema {name!r} is not valid JSON: {exc}") from exc
    return schema


def load_schema(name: str) -> dict[str, Any]:
    """Return a copy of ``schemas/<name>.json``.

    Args:
        name: File stem, for example ``prediction-receipt-v1``.

    Raises:
        ContractError: If the name is malformed or no such schema exists.
    """
    return copy.deepcopy(_read_schema(name))


@cache
def _registry() -> Registry[Any]:
    from referencing import Registry, Resource

    names = sorted(path.stem for path in schemas_dir().glob(_FAMILY_GLOB))
    return Registry().with_resources(
        (f"{SCHEMA_BASE_URI}{name}.json", Resource.from_contents(_read_schema(name)))
        for name in names
    )


def validate_document(name: str, document: object) -> None:
    """Validate a JSON document against ``schemas/<name>.json``.

    Args:
        name: Schema file stem, as for :func:`load_schema`.
        document: Parsed JSON document.

    Raises:
        ContractError: With the JSON pointer of the first violation. The root of
            the document is the empty pointer. Non-finite numbers are refused
            before the schema is applied, because JSON cannot carry them.
    """
    schema = _read_schema(name)
    pointer = non_finite_pointer(document)
    if pointer is not None:
        raise ContractError(f"{name}: non-finite number at {pointer!r}")
    # Imported on use: jsonschema is an optional dependency of the package.
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(schema, registry=_registry())
    violations = sorted(
        (json_pointer(error.absolute_path), error.message)
        for error in validator.iter_errors(document)
    )
    if violations:
        pointer, message = violations[0]
        raise ContractError(f"{name}: invalid at {pointer!r}: {message}")
