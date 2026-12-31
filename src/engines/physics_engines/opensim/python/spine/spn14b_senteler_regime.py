"""Senteler 2016 degraded-regime classification for SPN-14b (#12770).

Senteler's published accuracy degrades in extension and under heavy
loads (issue #12770). This module names where a swing trace enters
those two regimes, but it does not supply the limits: the caller must
declare ``extension_onset_deg`` and ``heavy_load_onset_n`` extracted
from Senteler 2016 with page citations. Until then every verdict is
``unqualified`` and describes the declared thresholds only.

Units: extension in degrees (positive = extension, negative =
flexion), compression in newtons. Frames follow ADR-0055 via the
SPN-13c peaks an arm already reports; this module classifies scalars.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.shared.python.contracts import ContractViolationError, ensure, require

__all__ = [
    "REGIMES",
    "SentelerRegime",
    "SentelerRegimeContractError",
    "SentelerRegimeIntegrityError",
    "SentelerRegimeSummary",
    "SentelerRegimeThresholds",
    "SentelerSample",
    "classify_senteler_regime",
    "summarize_senteler_regimes",
    "verify_senteler_regime_summary",
]

REGIMES: tuple[str, ...] = (
    "within_declared_envelope",
    "extension_degraded",
    "heavy_load_degraded",
    "extension_and_heavy_load_degraded",
)


class SentelerRegimeContractError(ContractViolationError):
    """A threshold or sample violates its precondition."""


class SentelerRegimeIntegrityError(ValueError):
    """A recorded summary does not recompute from its samples."""


def _check(condition: bool, message: str) -> None:
    # ``require`` is inert when contracts are disabled, so the trailing
    # guard keeps the check live under ``python -O`` (runner pattern).
    try:
        require(condition, message)
    except ContractViolationError as exc:
        raise SentelerRegimeContractError("pre-condition", message) from exc
    if not condition:
        raise SentelerRegimeContractError("pre-condition", message)


def _is_numpy_bool(raw: Any) -> bool:
    # ``numpy.bool_`` is neither a Python ``bool`` nor a ``float``, so
    # ``float(raw)`` would otherwise silently accept it as 0.0/1.0.
    # Detected by type identity without importing numpy (optional dep).
    raw_type = type(raw)
    return raw_type.__name__ in ("bool", "bool_") and raw_type.__module__ == "numpy"


def _finite_float(raw: Any, name: str) -> float:
    _check(
        not isinstance(raw, (bool, str, bytes, complex)) and not _is_numpy_bool(raw),
        f"{name} must be numeric",
    )
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SentelerRegimeContractError("pre-condition", f"{name}: {exc}") from exc
    _check(math.isfinite(value), f"{name} must be finite")
    return value


@dataclass(frozen=True, slots=True)
class SentelerRegimeThresholds:
    """Declared onsets: extension at/above and compression at/above."""

    extension_onset_deg: float
    heavy_load_onset_n: float

    def __post_init__(self) -> None:
        ext = _finite_float(self.extension_onset_deg, "extension_onset_deg")
        load = _finite_float(self.heavy_load_onset_n, "heavy_load_onset_n")
        _check(0.0 < ext <= 180.0, "extension_onset_deg in (0, 180]")
        _check(load > 0.0, "heavy_load_onset_n > 0")
        object.__setattr__(self, "extension_onset_deg", ext)
        object.__setattr__(self, "heavy_load_onset_n", load)


@dataclass(frozen=True, slots=True)
class SentelerSample:
    """One level at one instant: signed extension and compression."""

    level: str
    extension_deg: float
    compression_n: float

    def __post_init__(self) -> None:
        _check(
            isinstance(self.level, str) and bool(self.level.strip()),
            "level must be a non-empty string",
        )
        ext = _finite_float(self.extension_deg, "extension_deg")
        load = _finite_float(self.compression_n, "compression_n")
        _check(-180.0 <= ext <= 180.0, "extension_deg in [-180, 180]")
        _check(load >= 0.0, "compression_n >= 0")
        object.__setattr__(self, "extension_deg", ext)
        object.__setattr__(self, "compression_n", load)


@dataclass(frozen=True, slots=True)
class SentelerRegime:
    """Classification of one (extension, compression) pair."""

    regime: str
    in_extension_regime: bool
    in_heavy_load_regime: bool


@dataclass(frozen=True, slots=True)
class SentelerRegimeSummary:
    """Recomputable counts over an ordered sample sequence."""

    counts: dict[str, int]
    degraded_fraction: float
    first_extension_index: int | None
    first_heavy_load_index: int | None
    levels_in_extension_regime: tuple[str, ...]
    levels_in_heavy_load_regime: tuple[str, ...]
    scientific_status: str = "unqualified"


def classify_senteler_regime(
    extension_deg: float,
    compression_n: float,
    thresholds: SentelerRegimeThresholds,
) -> SentelerRegime:
    """Classify one pair against declared onsets (boundary counts as degraded).

    Raises ``SentelerRegimeContractError`` for bool/NaN/inf/wrong-type or
    out-of-range inputs (extension outside [-180, 180] deg, compression < 0).
    """
    _check(
        isinstance(thresholds, SentelerRegimeThresholds),
        "thresholds must be SentelerRegimeThresholds",
    )
    sample = SentelerSample(
        "classification", _finite_float(extension_deg, "extension_deg"), 0.0
    )
    load = _finite_float(compression_n, "compression_n")
    _check(load >= 0.0, "compression_n >= 0")
    in_ext = sample.extension_deg >= thresholds.extension_onset_deg
    in_heavy = load >= thresholds.heavy_load_onset_n
    if in_ext and in_heavy:
        regime = "extension_and_heavy_load_degraded"
    elif in_ext:
        regime = REGIMES[1]
    elif in_heavy:
        regime = REGIMES[2]
    else:
        regime = REGIMES[0]
    result = SentelerRegime(regime, in_ext, in_heavy)
    ensure(result.regime in REGIMES, "regime is a known label", result)
    return result


def summarize_senteler_regimes(
    samples: Sequence[SentelerSample],
    thresholds: SentelerRegimeThresholds,
) -> SentelerRegimeSummary:
    """Count regimes over ordered samples; level lists keep first-seen order."""
    _check(
        isinstance(thresholds, SentelerRegimeThresholds),
        "thresholds must be SentelerRegimeThresholds",
    )
    _check(
        isinstance(samples, Sequence) and not isinstance(samples, (str, bytes)),
        "samples must be a Sequence",
    )
    _check(len(samples) > 0, "samples must be non-empty")
    counts = dict.fromkeys(REGIMES, 0)
    first_ext: int | None = None
    first_heavy: int | None = None
    ext_levels: list[str] = []
    heavy_levels: list[str] = []
    for index, sample in enumerate(samples):
        _check(isinstance(sample, SentelerSample), f"samples[{index}] type")
        verdict = classify_senteler_regime(
            sample.extension_deg, sample.compression_n, thresholds
        )
        counts[verdict.regime] += 1
        if verdict.in_extension_regime:
            first_ext = index if first_ext is None else first_ext
            if sample.level not in ext_levels:
                ext_levels.append(sample.level)
        if verdict.in_heavy_load_regime:
            first_heavy = index if first_heavy is None else first_heavy
            if sample.level not in heavy_levels:
                heavy_levels.append(sample.level)
    degraded = len(samples) - counts[REGIMES[0]]
    return SentelerRegimeSummary(
        counts=counts,
        degraded_fraction=degraded / len(samples),
        first_extension_index=first_ext,
        first_heavy_load_index=first_heavy,
        levels_in_extension_regime=tuple(ext_levels),
        levels_in_heavy_load_regime=tuple(heavy_levels),
    )


def verify_senteler_regime_summary(
    summary: SentelerRegimeSummary,
    samples: Sequence[SentelerSample],
    thresholds: SentelerRegimeThresholds,
) -> None:
    """Recompute the summary from raw samples; refuse a forged record.

    Raises ``SentelerRegimeIntegrityError`` when counts, fraction,
    first-entry indexes, level lists, or ``scientific_status`` do not
    recompute exactly (fraction within a relative 1e-12 tolerance).
    """
    _check(
        isinstance(summary, SentelerRegimeSummary),
        "summary must be SentelerRegimeSummary",
    )
    expected = summarize_senteler_regimes(samples, thresholds)
    # Strict types first: ``True == 1`` and ``1.0 == 1``, so plain equality
    # would let a forged record pass with bool/float counts or indexes.
    if (
        not isinstance(summary.counts, dict)
        or set(summary.counts) != set(REGIMES)
        or any(type(value) is not int for value in summary.counts.values())
        or summary.counts != expected.counts
    ):
        raise SentelerRegimeIntegrityError(
            f"counts {summary.counts} != recomputed {expected.counts}"
        )
    if (
        isinstance(summary.degraded_fraction, bool)
        or not isinstance(summary.degraded_fraction, (int, float))
        or not math.isfinite(float(summary.degraded_fraction))
        or not math.isclose(
            float(summary.degraded_fraction), expected.degraded_fraction, rel_tol=1e-12
        )
    ):
        raise SentelerRegimeIntegrityError("degraded_fraction does not recompute")
    for field in ("first_extension_index", "first_heavy_load_index"):
        value = getattr(summary, field)
        if value is not None and type(value) is not int:
            raise SentelerRegimeIntegrityError(f"{field} does not recompute")
    for field in (
        "first_extension_index",
        "first_heavy_load_index",
        "levels_in_extension_regime",
        "levels_in_heavy_load_regime",
        "scientific_status",
    ):
        if getattr(summary, field) != getattr(expected, field):
            raise SentelerRegimeIntegrityError(f"{field} does not recompute")
