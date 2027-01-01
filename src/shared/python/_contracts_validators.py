from __future__ import annotations

import math
from typing import Any

from src.shared.python._contracts_exceptions import _handle_violation
from src.shared.python._contracts_level import ContractLevel, _ContractState
from src.shared.python._contracts_primitives import require


def check_positive(value: float, name: str = "value") -> None:
    """Assert that a numeric value is strictly positive."""
    require(value > 0, f"{name} must be positive", value)


def check_non_negative(value: float, name: str = "value") -> None:
    """Assert that a numeric value is non-negative."""
    require(value >= 0, f"{name} must be non-negative", value)


def check_range(
    value: float,
    low: float,
    high: float,
    name: str = "value",
) -> None:
    """Assert that a numeric value falls within [low, high]."""
    require(low <= value <= high, f"{name} must be in [{low}, {high}]", value)


def check_temperature(value: float, name: str = "temperature") -> None:
    """Assert that a temperature is physically reasonable (> 0 K)."""
    require(value > 0, f"{name} must be > 0 K", value)


def check_pressure(value: float, name: str = "pressure") -> None:
    """Assert that a pressure is physically reasonable (> 0)."""
    require(value > 0, f"{name} must be > 0", value)


def set_contracts_enabled(enabled: bool) -> None:
    """Enable or disable contract checking globally.

    This is a convenience wrapper around :func:`set_contract_level` that
    maps ``True`` to ``ENFORCE`` and ``False`` to ``OFF``, preserving
    backward compatibility with satellite modules.
    """
    from src.shared.python._contracts_level import set_contract_level

    set_contract_level(ContractLevel.ENFORCE if enabled else ContractLevel.OFF)


def require_positive(value: float, name: str = "value") -> None:
    """Require that *value* is finite and strictly positive.

    Raises:
        PreconditionError: In ENFORCE mode, if *value* is non-finite or non-positive.
    """
    if _ContractState.level == ContractLevel.OFF:
        return
    if not math.isfinite(value) or value <= 0:
        _handle_violation(
            "pre-condition", f"{name} must be positive and finite (got {value})"
        )


def require_finite(array: Any, name: str = "array") -> None:
    """Require all elements of *array* to be finite (no NaN / Inf).

    Raises:
        PreconditionError: In ENFORCE mode, if any element is NaN or Inf.
    """
    import numpy as np

    if _ContractState.level == ContractLevel.OFF:
        return
    if not np.all(np.isfinite(array)):
        _handle_violation("pre-condition", f"{name} contains NaN or Inf values")


def require_unit_vector(vector: Any, name: str = "vector", tol: float = 1e-6) -> None:
    """Require *vector* to have unit length.

    Raises:
        PreconditionError: In ENFORCE mode, if the norm is non-finite or outside tolerance.
    """
    import numpy as np

    if _ContractState.level == ContractLevel.OFF:
        return
    norm = np.linalg.norm(vector)
    if not (np.isfinite(norm) and abs(norm - 1.0) <= tol):
        _handle_violation(
            "pre-condition", f"{name} must be a unit vector (norm = {norm})"
        )


def require_mapping_field(container: object, key: str, where: str) -> Any:
    """Return ``container[key]``, requiring a JSON object that carries ``key``.

    Raises explicitly rather than through :func:`require`, so the guard holds
    at every :class:`ContractLevel` and under ``python -O``.

    Raises:
        TypeError: If *container* is not a ``dict``; the message names *where*.
        ValueError: If *key* is missing; the message names *where* and *key*.
    """
    if not isinstance(container, dict):
        raise TypeError(
            f"{where} must be a JSON object, got {type(container).__name__}"
        )
    if key not in container:
        raise ValueError(f"{where}: missing required field {key!r}")
    return container[key]


def ensure_valid_result(result: Any) -> None:
    """Ensure a ``ValidationResult``-like object is valid.

    Raises:
        PostconditionError: In ENFORCE mode, if ``result.is_valid`` is falsy.
    """
    if _ContractState.level == ContractLevel.OFF:
        return
    if not result.is_valid:
        errors = "; ".join(result.get_error_messages())
        _handle_violation("post-condition", f"Validation failed: {errors}")


def is_positive(value: float) -> bool:
    """Return ``True`` if *value* is strictly positive."""
    return value > 0


def is_non_negative(value: float) -> bool:
    """Return ``True`` if *value* is non-negative."""
    return value >= 0


def is_valid_result(result: Any) -> bool:
    """Return ``True`` if ``result.is_valid`` is truthy."""
    return bool(result.is_valid)


def has_finite_elements(array: Any) -> bool:
    """Return ``True`` if all elements of *array* are finite."""
    import numpy as np

    return bool(np.all(np.isfinite(array)))
