"""Record serialisation and forged-record verifier for the canonical phase map (#15787 WP-2).

The single ``PhaseAlignmentMap`` type lives in ``calibration_and_phase`` and
maps capture time to tour phase ``phi in [0, 1]``. This module only adds a
JSON-compatible record format and a verifier that recomputes every verdict
from the raw anchor fields and samples; a claimed ``passed`` flag is never
trusted.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any

from .calibration_and_phase import PhaseAlignmentMap

CANONICAL_EVENT_NAMES: tuple[str, ...] = ("address", "top", "impact", "finish")

# The record layer is the trust boundary: it must not let a record declare a
# slope or tolerance envelope wider than the canonical map's own defaults,
# otherwise a forged record redefines its own admission window.
CANONICAL_SLOPE_MIN: float = 0.1
CANONICAL_SLOPE_MAX: float = 5.0
MAX_REL_TOL: float = 1.0e-9
MAX_ABS_TOL: float = 1.0e-12

__all__ = [
    "CANONICAL_EVENT_NAMES",
    "CANONICAL_SLOPE_MAX",
    "CANONICAL_SLOPE_MIN",
    "MAX_ABS_TOL",
    "MAX_REL_TOL",
    "PhaseAlignmentMap",
    "PhaseAlignmentVerification",
    "phase_alignment_from_record",
    "phase_alignment_to_record",
    "verify_phase_alignment_record",
]


def _checked_float(
    name: str, value: object, *, minimum: float, maximum: float = math.inf
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def phase_alignment_to_record(alignment: PhaseAlignmentMap) -> dict[str, Any]:
    """Serialise the canonical frozen map to a JSON-compatible record."""
    if not isinstance(alignment, PhaseAlignmentMap):
        raise TypeError("alignment must be a PhaseAlignmentMap")
    return {
        "t_address_s": alignment.t_address_s,
        "t_top_s": alignment.t_top_s,
        "t_impact_s": alignment.t_impact_s,
        "t_finish_s": alignment.t_finish_s,
        "phi_top": alignment.phi_top,
        "phi_impact": alignment.phi_impact,
        "slope_min": alignment.slope_min,
        "slope_max": alignment.slope_max,
    }


def phase_alignment_from_record(record: Mapping[str, Any]) -> PhaseAlignmentMap:
    """Rebuild the canonical map from a record, re-validating all contracts."""
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    return PhaseAlignmentMap(
        _checked_float("t_address_s", record.get("t_address_s"), minimum=float("-inf")),
        _checked_float("t_top_s", record.get("t_top_s"), minimum=float("-inf")),
        _checked_float("t_impact_s", record.get("t_impact_s"), minimum=float("-inf")),
        _checked_float("t_finish_s", record.get("t_finish_s"), minimum=float("-inf")),
        phi_top=_checked_float("phi_top", record.get("phi_top", 0.4), minimum=0.0),
        phi_impact=_checked_float(
            "phi_impact", record.get("phi_impact", 0.75), minimum=0.0
        ),
        slope_min=_checked_float(
            "slope_min",
            record.get("slope_min", CANONICAL_SLOPE_MIN),
            minimum=CANONICAL_SLOPE_MIN,
            maximum=CANONICAL_SLOPE_MAX,
        ),
        slope_max=_checked_float(
            "slope_max",
            record.get("slope_max", CANONICAL_SLOPE_MAX),
            minimum=CANONICAL_SLOPE_MIN,
            maximum=CANONICAL_SLOPE_MAX,
        ),
    )


@dataclass(frozen=True)
class PhaseAlignmentVerification:
    """Recomputed verdict; ``passed`` is never copied from the record."""

    passed: bool
    reasons: tuple[str, ...]
    recomputed: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        """Reject non-bool verdicts, mutable containers, and self-contradiction."""
        if not isinstance(self.passed, bool):
            raise TypeError("passed must be a bool")
        if not isinstance(self.reasons, tuple) or not all(
            isinstance(reason, str) for reason in self.reasons
        ):
            raise TypeError("reasons must be a tuple of strings")
        if not isinstance(self.recomputed, tuple):
            raise TypeError("recomputed must be a tuple")
        if self.passed != (not self.reasons):
            raise ValueError("passed must equal (no failure reasons)")


def verify_phase_alignment_record(
    record: Mapping[str, Any],
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> PhaseAlignmentVerification:
    """Recompute a claimed alignment record; never trust its ``passed`` flag.

    Value violations (bad anchors, slope bounds, sample mismatch, a forged
    ``passed: True``) yield ``passed=False``. Wrong-type inputs raise
    ``TypeError`` per the design-by-contract precondition. Sample comparison
    scales ``abs_tol`` by ``max(1, |expected|)`` so the tolerance is relative
    to the recomputed magnitude, never a bare absolute. A record that carries
    no samples has no evidence to verify and is therefore not ``passed``.
    """
    rel_tol = _checked_float("rel_tol", rel_tol, minimum=0.0, maximum=MAX_REL_TOL)
    abs_tol = _checked_float("abs_tol", abs_tol, minimum=0.0, maximum=MAX_ABS_TOL)
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    reasons: list[str] = []
    try:
        alignment = phase_alignment_from_record(record)
    except ValueError as exc:
        reasons.append(str(exc))
        if record.get("passed") is True:
            reasons.append(
                "record claims passed but recomputation failed (forged record)"
            )
        return PhaseAlignmentVerification(False, tuple(reasons), ())
    recomputed: list[tuple[float, float]] = []
    samples = record.get("samples", ())
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        raise TypeError("record samples must be a sequence of mappings")
    if not samples:
        reasons.append("record carries no samples, so it has no verified evidence")
        return PhaseAlignmentVerification(False, tuple(reasons), ())
    for item in samples:
        if not isinstance(item, Mapping):
            raise TypeError("sample record must be a mapping")
        t_s = _checked_float("t_s", item.get("t_s"), minimum=float("-inf"))
        claimed = _checked_float("phi", item.get("phi"), minimum=0.0)
        try:
            expected, _slope = alignment.evaluate_phase(t_s)
        except ValueError as exc:
            reasons.append(str(exc))
            continue
        recomputed.append((t_s, expected))
        scaled_abs_tol = abs_tol * max(1.0, abs(expected))
        if not math.isclose(expected, claimed, rel_tol=rel_tol, abs_tol=scaled_abs_tol):
            reasons.append(
                f"sample mismatch at t_s={t_s}: claimed phi={claimed}, recomputed {expected}"
            )
    if record.get("passed") is True and reasons:
        reasons.append("record claims passed but recomputation failed (forged record)")
    return PhaseAlignmentVerification(not reasons, tuple(reasons), tuple(recomputed))
