"""Registered cross-engine parity budgets (#15794, tolerance schema v2).

``src/config/parity_tolerances.yaml`` records every cross-engine acceptance
budget together with its owning issue, and
``scripts/validate_parity_capability_matrix.py`` only detects a budget that
was loosened *inside that file*. A gate that keeps its own copy of the same
number therefore lets any caller widen the contract at the call site, where
no drift check can see it. This module is the single importable view of the
record: ask for one bound's registered maximum, or hand a caller-supplied
threshold to :func:`require_within_registered_budget` and let it refuse the
loosening, as ``optimization/admission.py`` already refuses tolerances that
deviate from their preregistered values.

Design by Contract:
    Preconditions: the document is a mapping whose ``schema_version`` is
        ``"2.0.0"`` with a non-empty ``regimes`` mapping, and every bound
        carries a finite positive numeric ``max``.
    Postconditions: :func:`registered_maximum` returns that recorded
        ``float``; :func:`require_within_registered_budget` returns a finite
        positive ``float`` no larger than the recorded budget scaled into the
        caller's unit. Both fail closed -- there is no silent default.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Final

import yaml

CONFIG_DIR = Path(__file__).parent
TOLERANCES_PATH: Final[Path] = CONFIG_DIR / "parity_tolerances.yaml"
SCHEMA_VERSION: Final[str] = "2.0.0"
_CHANGE_ROUTE: Final[str] = (
    "change it in parity_tolerances.yaml with an approved "
    "parity_capability_changelog.yaml entry"
)


class ParityToleranceError(ValueError):
    """A requested budget is unrecorded, malformed, or being loosened."""


def _parse_budgets(path: Path) -> dict[str, dict[str, float]]:
    """Return ``{budget: {bound: max}}`` read from the recorded document."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ParityToleranceError(
            f"parity budget record {path.name} is unreadable: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ParityToleranceError(f"{path.name} must be a mapping")
    if raw.get("schema_version") != SCHEMA_VERSION:
        raise ParityToleranceError(
            f"{path.name} schema_version must be {SCHEMA_VERSION!r}, "
            f"got {raw.get('schema_version')!r}"
        )
    regimes = raw.get("regimes")
    if not isinstance(regimes, dict) or not regimes:
        raise ParityToleranceError(f"{path.name} needs a non-empty regimes mapping")
    budgets: dict[str, dict[str, float]] = {}
    for regime, body in regimes.items():
        bounds = body.get("bounds") if isinstance(body, dict) else None
        if not isinstance(bounds, dict) or not bounds:
            raise ParityToleranceError(f"{path.name}: {regime} needs a bounds mapping")
        maxima: dict[str, float] = {}
        for name, spec in bounds.items():
            maximum = spec.get("max") if isinstance(spec, dict) else None
            if isinstance(maximum, bool) or not isinstance(maximum, (int, float)):
                raise ParityToleranceError(
                    f"{path.name}: {regime}.{name} max must be a number"
                )
            value = float(maximum)
            if not math.isfinite(value) or value <= 0.0:
                raise ParityToleranceError(
                    f"{path.name}: {regime}.{name} max must be finite and > 0"
                )
            maxima[str(name)] = value
        budgets[str(regime)] = maxima
    return budgets


@lru_cache(maxsize=8)
def _budgets(path: Path) -> dict[str, dict[str, float]]:
    """Parse the record once per path; gates ask this on every call."""
    return _parse_budgets(path)


def registered_maximum(
    budget: str, bound: str, *, path: Path = TOLERANCES_PATH
) -> float:
    """Return the ``max`` recorded for ``budget.bound``, or fail closed."""
    maxima = _budgets(path).get(budget)
    if maxima is None:
        raise ParityToleranceError(f"budget {budget!r} is not recorded in {path.name}")
    if bound not in maxima:
        raise ParityToleranceError(f"{budget}.{bound} is not recorded in {path.name}")
    return maxima[bound]


def require_within_registered_budget(
    value: object,
    budget: str,
    bound: str,
    *,
    unit_scale: float = 1.0,
    parameter: str | None = None,
    path: Path = TOLERANCES_PATH,
) -> float:
    """Return ``value`` while it stays inside the recorded budget.

    ``unit_scale`` moves the recorded maximum into the caller's unit, so a
    gate that holds metres is still bound by a millimetre budget (``1.0e-3``)
    and one that holds radians by a milliradian budget. Tighter values are
    always legal; a looser one is refused with its provenance, because an
    unaudited threshold is indistinguishable from a bought verdict.
    """
    maximum = registered_maximum(budget, bound, path=path) * float(unit_scale)
    name = parameter or f"{budget}.{bound}"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ParityToleranceError(f"{name} must be a finite number, got {value!r}")
    threshold = float(value)
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ParityToleranceError(f"{name} must be finite and > 0, got {threshold!r}")
    if threshold > maximum:
        raise ParityToleranceError(
            f"{name} {threshold!r} is looser than the recorded "
            f"{budget}.{bound} {maximum!r}; {_CHANGE_ROUTE} instead"
        )
    return threshold
