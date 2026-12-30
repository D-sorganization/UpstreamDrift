"""Records rebuilt from their own documents before anything is decided (MPL-12).

A frozen record can still be altered by code in the same process: an attribute on
the instance can hide its ``digest`` method, a cached value can be edited, and a
subclass can say that it equals everything. What a scorecard rests on is therefore
never used as it was handed over. :func:`rebuilt` accepts only the library's own
type, writes the record as JSON text and reads that text back, so that every number,
digest and comparison afterwards belongs to what the document says.

This stops altered objects, not altered code. Whoever can run code in the process
can also replace this function, so a tier is only as good as the process that
computed it. A claim is checked by computing it again from the study files with
``ud-sim predict study verify``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import fields
from typing import Any, TypeVar

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.vocabulary import ContractRecord

__all__ = ["json_copy", "rebuilt", "require_exact"]

RecordT = TypeVar("RecordT", bound=ContractRecord)


def require_exact(value: object, expected: type, name: str) -> None:
    """Refuse everything but an instance of ``expected`` itself.

    Raises:
        ContractError: For another type, a subclass included.
    """
    if type(value) is not expected:
        raise ContractError(
            f"{name} must be exactly a {expected.__name__} of this library, got "
            f"{type(value).__name__}"
        )


def json_copy(value: object, name: str) -> Any:
    """Return ``value`` after writing it as JSON text and reading that back.

    Raises:
        ContractError: If it is not plain, finite JSON.
    """
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ContractError(f"{name} is not a plain document: {exc}") from exc


def rebuilt(record: RecordT, record_type: type[RecordT]) -> RecordT:
    """Return ``record`` as the library reads it from the record's own document.

    Args:
        record: Record to rebuild.
        record_type: The only type it may have.

    Raises:
        ContractError: If the record or one inside it has another type, or the
            document is refused.
    """
    name = record_type.__name__
    require_exact(record, record_type, name)
    # Called on the class: an attribute of the instance cannot replace it.
    copy = record_type.from_dict(json_copy(record_type.to_dict(record), name))
    _require_same_types(record, copy, name)
    return copy


def _require_same_types(given: object, copy: object, name: str) -> None:
    """Refuse a nested record of another type than the library builds."""
    if isinstance(copy, ContractRecord):
        require_exact(given, type(copy), name)
        for item in fields(copy):
            value = getattr(copy, item.name)
            if isinstance(value, ContractRecord | Mapping | tuple):
                _require_same_types(
                    getattr(given, item.name), value, f"{name}.{item.name}"
                )
    elif isinstance(copy, tuple) and isinstance(given, tuple | list):
        for index, (old, new) in enumerate(zip(given, copy, strict=False)):
            _require_same_types(old, new, f"{name}[{index}]")
    elif isinstance(copy, Mapping) and isinstance(given, Mapping):
        for key in copy.keys() & given.keys():
            _require_same_types(given[key], copy[key], f"{name}[{key!r}]")
