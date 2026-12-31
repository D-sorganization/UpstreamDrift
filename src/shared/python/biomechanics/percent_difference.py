"""Relative difference between two swings, shared by every comparison (#17825)."""

from __future__ import annotations


def percent_difference(reference: float, student: float) -> float:
    """Signed difference of ``student`` from ``reference`` in percent of ``reference``.

    A zero reference has no relative scale: equal values give ``0.0`` and any
    other student value gives ``nan`` (undefined), never ``0.0``, so a student
    who moves against a reference that does not is not reported as a match.
    """
    diff = student - reference
    if reference == 0:
        return 0.0 if diff == 0 else float("nan")
    return diff / reference * 100.0
