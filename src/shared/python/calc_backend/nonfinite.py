"""Fail-closed postcondition for non-finite calculator outputs (Tools #6023).

A finite request can still overflow inside a calculation engine. JSON then
renders ``inf``/``nan`` as ``null`` (or refuses to serialize them), so answering
HTTP 200 would report success without numbers. The routers call
:func:`require_finite_outputs` on the assembled response so the endpoint fails
closed with HTTP 422 naming every offending field instead.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from numbers import Real
from typing import Any

from fastapi import HTTPException


def iter_non_finite(value: Any, path: str = "") -> Iterator[str]:
    """Yield the dotted path of every non-finite number nested in ``value``.

    Mappings contribute ``path.key`` segments and sequences ``path[index]``,
    so a caller sees exactly which nested output overflowed.
    """
    if isinstance(value, bool):
        return
    if isinstance(value, Real):
        if not math.isfinite(float(value)):
            yield path or "<root>"
    elif isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            yield from iter_non_finite(item, child)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from iter_non_finite(item, f"{path}[{index}]")


def require_finite_outputs(values: Any, *, context: str = "Calculator") -> None:
    """Postcondition: fail closed when any output number is NaN/Infinity.

    Args:
        values: Output mapping (or nested structure) about to be returned.
        context: Calculator name used in the error message.

    Raises:
        HTTPException: 422 whose detail lists every non-finite field path.
    """
    non_finite = sorted(set(iter_non_finite(values)))
    if not non_finite:
        return
    raise HTTPException(
        status_code=422,
        detail={
            "message": (
                f"{context} result exceeds the finite numeric range "
                f"(non-finite: {', '.join(non_finite)})"
            ),
            "non_finite_fields": non_finite,
        },
    )
