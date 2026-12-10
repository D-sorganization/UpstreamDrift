"""Shared base for calculator request contracts (Tools #6019 / #6206 / #6023).

One request contract feeds the REST, UI and MCP projections, so the
non-finite guard lives here once instead of in each endpoint.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from numbers import Real
from typing import Any

from pydantic import BaseModel, ConfigDict


class FiniteRequest(BaseModel):
    """Request base that rejects NaN and +/-Infinity in every float field.

    Pydantic's ``gt``/``ge`` bounds accept ``inf`` and an unbounded ``float``
    accepts ``nan``; without this, calculators answered such inputs with
    SUCCEEDED and non-finite outputs instead of failing closed.
    """

    model_config = ConfigDict(allow_inf_nan=False)


class FiniteResponse(BaseModel):
    """Response base that rejects NaN and +/-Infinity in every float field.

    Mirrors ``FiniteRequest`` for outputs: a plain ``BaseModel`` permits
    inf/NaN, which serialize as ``null`` and silently break the contract.
    """

    model_config = ConfigDict(allow_inf_nan=False)


def _iter_non_finite(value: Any, path: str) -> Iterator[str]:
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
            yield from _iter_non_finite(item, child)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _iter_non_finite(item, f"{path}[{index}]")


class NonFiniteOutputError(ValueError):
    """A calculator output contains NaN or +/-Infinity.

    The contract layer is shared by the REST, UI and MCP projections, so it
    raises this framework-agnostic error; each transport maps it to its own
    response (the REST routers turn it into HTTP 422).

    Attributes:
        non_finite_fields: Sorted dotted paths of the offending numbers.
        context: Calculator name used in the message.
    """

    def __init__(
        self, non_finite_fields: list[str], *, context: str = "Calculator"
    ) -> None:
        self.non_finite_fields = non_finite_fields
        self.context = context
        super().__init__(
            f"{context} result exceeds the finite numeric range "
            f"(non-finite: {', '.join(non_finite_fields)})"
        )

    def as_detail(self) -> dict[str, Any]:
        """Return a JSON-ready error detail for transport adapters."""
        return {
            "message": str(self),
            "non_finite_fields": self.non_finite_fields,
        }


def require_finite_outputs(values: Any, *, context: str = "Calculator") -> None:
    """DbC postcondition: fail closed when any output number is NaN/Infinity.

    A finite request can still overflow inside a calculation engine. JSON
    renders ``inf``/``nan`` as ``null`` (or refuses to serialize them), so
    answering HTTP 200 would report success without numbers.

    Args:
        values: Output mapping (or nested structure) about to be returned.
        context: Calculator name used in the error message.

    Raises:
        NonFiniteOutputError: Carries every non-finite field path.
    """
    non_finite = sorted(set(_iter_non_finite(values, "")))
    if not non_finite:
        return
    raise NonFiniteOutputError(non_finite, context=context)
